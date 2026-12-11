"""
Agentic RAG Backend — Guardrails + LangGraph + Memory
=======================================================
Query flow: Guardrails Gate → LangGraph (Planner → Retriever → Responder)
The agent maintains conversation memory via MemorySaver (keyed by session_id).
The /api/compare endpoint retains the stateless linear pipeline for fair A/B testing.

Production additions (Chapter 4):
  - /health and /ready endpoints for container orchestration
  - Rate limiting via slowapi (20 req/min on /api/query, 5 req/min on /api/ingest)
  - POST /api/feedback to persist user thumbs-up/down ratings
  - POST /api/ingest clears the semantic retrieval cache after ingestion
  - /api/query returns full per-stage metrics (retrieval, rerank, generation)
  - GET /api/cache/stats to inspect semantic cache hit-rate in production
"""
import os
import json
import time
import uuid
import shutil

try:
    import tesserocr
except ImportError:
    pass
import logfire
from pathlib import Path

logfire_token = os.getenv("LOGFIRE_TOKEN", "")
if logfire_token:
    logfire.configure(token=logfire_token)
else:
    logfire.configure(send_to_logfire=False)

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.db import get_connection, ensure_schema, FEEDBACK_TABLE
from app.ingestion.processor import process_file
from app.services.retrieval.pgvector_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents
from app.services.retrieval.cache import retrieval_cache
from app.services.llm import get_client
from app.guardrails.rails import initialize_rails, guard
from app.agents.graph import rag_agent
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler
from langfuse import observe
from app.extraction import compare_formats, extract_document
from app.extraction.reports import get_run as get_benchmark_run
from app.extraction.reports import list_runs as list_benchmark_runs
from app.extraction.schema_service import ExtractionSchemaError
from app.extraction.service import ExtractionFailure

from app.models import (
    IngestResponse,
    QueryRequest,
    QueryResponseModel,
    CompareRequest,
    CompareResponse,
    CompareResult,
    DocumentInfo,
    FeedbackRequest,
)

# ── Rate Limiter Setup ────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="RAG Parser Evaluation API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

allowed_origins = os.getenv("ALLOWED_ORIGINS", "").split(",") if os.getenv("ALLOWED_ORIGINS") else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _save_extraction_pdf(file: UploadFile) -> Path:
    """Persist a bounded temporary PDF without trusting the supplied filename."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    max_bytes = int(os.getenv("EXTRACTION_MAX_PDF_BYTES", str(50 * 1024 * 1024)))
    temp_path = UPLOADS_DIR / f"extract-{uuid.uuid4().hex}.pdf"
    total = 0
    with temp_path.open("wb") as destination:
        while chunk := file.file.read(1024 * 1024):
            total += len(chunk)
            if total > max_bytes:
                destination.close()
                temp_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="PDF exceeds the configured upload limit")
            destination.write(chunk)
    with temp_path.open("rb") as saved_file:
        signature = saved_file.read(5)
    if total == 0 or signature != b"%PDF-":
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF")
    return temp_path


def _parse_extraction_schema(raw_schema: str) -> dict:
    max_schema_bytes = int(os.getenv("EXTRACTION_MAX_SCHEMA_BYTES", str(256 * 1024)))
    if len(raw_schema.encode("utf-8")) > max_schema_bytes:
        raise HTTPException(status_code=413, detail="Schema exceeds the configured size limit")
    try:
        value = json.loads(raw_schema)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid schema JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="Schema must be a JSON object")
    return value


def _validate_extraction_options(parser: str, context_format: str | None = None) -> None:
    if parser not in ("cohere", "llamaparse", "docling"):
        raise HTTPException(status_code=422, detail="parser must be cohere, llamaparse, or docling")
    if context_format is not None and context_format not in ("json", "toon"):
        raise HTTPException(status_code=422, detail="context_format must be json or toon")

# ── Startup: Initialise Guardrails + DB Schema ────────────────────────────────

@app.on_event("startup")
def startup():
    # Initialize Langfuse
    Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        host=settings.LANGFUSE_HOST
    )
    
    try:
        initialize_rails()
        logfire.info("🛡️ NeMo Guardrails loaded on startup.")
    except Exception as e:
        logfire.error(f"⚠️ Guardrails failed to initialise: {e}. Failing fast.")
        raise RuntimeError(f"Security Blocker: Guardrails failed to start: {e}")
    # Ensure feedback table exists (safe to call repeatedly)
    try:
        with get_connection() as conn:
            ensure_schema(conn)
    except Exception as e:
        logfire.warning(f"⚠️ DB schema check on startup failed: {e}")


# ── Health & Readiness Endpoints ──────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe — returns 200 if the process is running."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """
    Readiness probe — verifies all downstream dependencies are reachable.
    Returns 503 if any dependency is unavailable so orchestrators can
    route traffic away from unhealthy pods.
    """
    checks = {"postgres": False, "cohere": False, "guardrails": False}

    # Postgres ping
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        checks["postgres"] = True
    except Exception as e:
        logfire.warning(f"/ready — Postgres unreachable: {e}")

    # Cohere API ping (cheap tokenize call)
    try:
        client = get_client()
        client.tokenize(text="ping", model=settings.COHERE_EMBED_MODEL)
        checks["cohere"] = True
    except Exception as e:
        logfire.warning(f"/ready — Cohere unreachable: {e}")

    # Guardrails
    from app.guardrails.rails import _rails
    checks["guardrails"] = _rails is not None

    all_ready = all(checks.values())
    status_code = 200 if all_ready else 503
    return JSONResponse(content={"ready": all_ready, **checks}, status_code=status_code)


# ── Cache Stats Endpoint ──────────────────────────────────────────────────────

@app.get("/api/cache/stats")
def cache_stats():
    """Return semantic retrieval cache statistics (hit rate, entries, etc.)."""
    return retrieval_cache.stats


# ── Shared LLM helper (kept for /api/compare linear pipeline) ────────────────


def _generate_answer(query: str, context_chunks: list[str]) -> str:
    """Call Cohere chat with retrieved context. Identical for both parsers."""
    if not context_chunks:
        return "No relevant context found in the documents."

    context = "\n\n---\n\n".join(context_chunks)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise document analyst. Answer the user's question "
                "using ONLY the provided context. If the context doesn't contain "
                "enough information, say so. Cite specific details from the context."
            ),
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\n\n---\n\nQUESTION: {query}",
        },
    ]

    client = get_client()
    response = client.chat(
        model=settings.COHERE_CHAT_MODEL,
        messages=messages,
        temperature=0.1,
    )
    # Handle thinking models — content may include thinking items without .text
    for item in response.message.content:
        if hasattr(item, "type") and item.type == "text" and hasattr(item, "text"):
            return item.text
    return "No text response generated."


@observe()
def _run_query_pipeline(question: str, parser: str | None = None, doc_id: str | None = None, filename: str | None = None) -> dict:
    """
    Full retrieval pipeline: embed → hybrid search → rerank → generate.
    Returns answer + per-stage metrics.
    """
    metrics = {}

    # 1. Retrieve
    t0 = time.perf_counter()
    raw_results = search_enterprise_knowledge(question, limit=15, parser=parser, doc_id=doc_id, filename=filename)
    metrics["retrieval_time_s"] = round(time.perf_counter() - t0, 3)
    metrics["candidates_retrieved"] = len(raw_results)

    # 2. Rerank
    t0 = time.perf_counter()
    reranked = rerank_documents(question, raw_results, top_n=5)
    metrics["rerank_time_s"] = round(time.perf_counter() - t0, 3)
    metrics["chunks_after_rerank"] = len(reranked)

    sources = [{"source": r["source"], "score": round(r.get("score", 0), 4)} for r in reranked]

    # 3. Generate
    t0 = time.perf_counter()
    answer = _generate_answer(question, [r["content"] for r in reranked])
    metrics["generation_time_s"] = round(time.perf_counter() - t0, 3)

    metrics["total_time_s"] = round(
        metrics["retrieval_time_s"] + metrics["rerank_time_s"] + metrics["generation_time_s"], 3
    )

    return {"answer": answer, "sources": sources, "metrics": metrics}


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.post("/api/extract")
def extract_schema_data(
    file: UploadFile = File(...),
    schema: str = Form(...),
    parser: str = Form("cohere"),
    context_format: str = Form("json"),
    force_reparse: bool = Form(False),
):
    """Extract schema-valid JSON from one PDF for UI and ExtractBench clients."""
    _validate_extraction_options(parser, context_format)
    parsed_schema = _parse_extraction_schema(schema)
    temp_path = _save_extraction_pdf(file)
    try:
        return extract_document(
            str(temp_path),
            parser,
            parsed_schema,
            context_format,
            force=force_reparse,
        )
    except ExtractionSchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ExtractionFailure as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logfire.exception("Schema extraction failed", parser=parser, context_format=context_format)
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"Extraction failed: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/extract/compare-formats")
def compare_extraction_formats(
    file: UploadFile = File(...),
    schema: str = Form(...),
    parser: str = Form("cohere"),
    force_reparse: bool = Form(False),
):
    """Parse once, then compare JSON and TOON context over identical blocks."""
    _validate_extraction_options(parser)
    parsed_schema = _parse_extraction_schema(schema)
    temp_path = _save_extraction_pdf(file)
    try:
        return compare_formats(
            str(temp_path),
            parser,
            parsed_schema,
            force=force_reparse,
        )
    except ExtractionSchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ExtractionFailure as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logfire.exception("Format comparison failed", parser=parser)
        raise HTTPException(status_code=502, detail=f"Comparison failed: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/api/benchmarks/runs")
def benchmark_runs():
    """List completed ExtractBench reports from the configured output directory."""
    return {"runs": list_benchmark_runs()}


@app.get("/api/benchmarks/runs/{run_id}")
def benchmark_run(run_id: str):
    """Return one completed report by opaque ID; filesystem paths are never accepted."""
    run = get_benchmark_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Benchmark run not found")
    return run

@app.post("/api/parse", status_code=200)
def parse_endpoint(
    file: UploadFile = File(...),
    parser: str = Form("cohere"),
    force_reparse: bool = Form(False)
):
    """Raw parsing endpoint for ParseBench."""
    _validate_extraction_options(parser)
    
    file_path = UPLOADS_DIR / file.filename
    with open(file_path, "wb") as f:
        f.write(file.file.read())
        
    try:
        from app.extraction.blocks import load_or_parse_blocks
        from app.extraction.serialization import blocks_to_markdown
        
        # This will reuse the same caching logic as extraction
        blocks, latency_s, cache_hit = load_or_parse_blocks(str(file_path), parser, force=force_reparse)
        markdown_content = blocks_to_markdown(blocks)
        
        # Group content by page
        page_blocks: dict[int, list[str]] = {}
        for b in blocks:
            p = b.get("page_number", 1)
            page_blocks.setdefault(p, []).append(b.get("content", ""))
        
        pages = [
            {"page": p, "markdown": "\n\n".join(texts)}
            for p, texts in sorted(page_blocks.items())
        ]
        
        return {
            "data": markdown_content,
            "markdown": markdown_content,
            "blocks": blocks,
            "pages": pages,
            "metrics": {
                "parse_time_s": latency_s,
                "cached": cache_hit
            }
        }
    except Exception as e:
        logfire.exception("Parsing failed", parser=parser)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ingest", response_model=IngestResponse)
@limiter.limit("5/minute")
def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    parser: str = Form("cohere"),
    force: bool = Form(False),
):
    """Upload a PDF and ingest it with the specified parser (cohere, llamaparse, or docling)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename not provided")
    if parser not in ("cohere", "llamaparse", "docling"):
        raise HTTPException(status_code=400, detail="Parser must be 'cohere', 'llamaparse', or 'docling'")

    file_path = UPLOADS_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = process_file(str(file_path), file.filename, "document", parser_type=parser, force=force) or {}

        # ── Clear semantic cache: new data means old cached results may be stale ──
        retrieval_cache.clear()
        logfire.info("♻️ Semantic cache cleared after document ingestion.")

        return IngestResponse(
            status="success" if "error" not in result else "error",
            metrics={
                "parser": parser,
                "parse_latency_s": result.get("parse_latency_s"),
                "total_chunks": result.get("total_chunks"),
                **({  "error": result["error"]} if "error" in result else {}),
            },
        )
    except Exception as e:
        logfire.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.post("/api/query", response_model=QueryResponseModel)
@limiter.limit("20/minute")
def query_document(request: Request, req: QueryRequest):
    """
    Agentic query pipeline:
      1. NeMo Guardrails gate (blocks off-topic / jailbreak)
      2. LangGraph agent (Planner → Retriever → Responder) with Memory
    """
    try:
        t_start = time.perf_counter()

        # ── Step 1: Guardrails Gate ──────────────────────────────────────
        rail_fired, rail_response = guard(req.question)
        if rail_fired:
            return QueryResponseModel(
                question=req.question,
                answer=rail_response,
                sources=[],
                metrics={"guardrails": "BLOCKED", "total_time_s": round(time.perf_counter() - t_start, 3)},
                agent_status="guardrails_blocked",
            )

        # ── Step 2: LangGraph Agent with Memory ─────────────────────────
        thread_id = req.session_id or str(uuid.uuid4())
        
        # Initialize Langfuse Callback
        langfuse_handler = CallbackHandler()
        
        config = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [langfuse_handler],
            "metadata": {
                "langfuse_session_id": thread_id
            }
        }

        agent_input = {
            "messages": [{"role": "user", "content": req.question}],
            "current_query": "",
            "documents": [],
            "plan": [],
            "status": "",
            "final_answer": "",
            "parser": req.parser,
            "doc_id": req.doc_id,
            "filename": req.filename,
            "stage_metrics": {},
        }

        result = rag_agent.invoke(agent_input, config=config)

        total_time = round(time.perf_counter() - t_start, 3)

        # Merge per-stage breakdown with wall-clock total
        stage_metrics = result.get("stage_metrics") or {}
        metrics = {
            "guardrails": "PASSED",
            "agent_plan": result.get("plan", []),
            "total_time_s": total_time,
            **stage_metrics,
        }

        return QueryResponseModel(
            question=req.question,
            answer=result.get("final_answer", "No answer generated."),
            thinking=result.get("thinking"),
            sources=result.get("sources", []),
            metrics=metrics,
            agent_status=result.get("status", ""),
        )

    except Exception as e:
        logfire.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.post("/api/feedback", status_code=201)
def submit_feedback(req: FeedbackRequest):
    """
    Persist a thumbs-up (1) or thumbs-down (0) rating for a query response.
    Used for ongoing quality monitoring — per Chapter 4 recommendations.
    """
    if req.rating not in (0, 1):
        raise HTTPException(status_code=400, detail="rating must be 0 (down) or 1 (up)")
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"INSERT INTO {FEEDBACK_TABLE} (session_id, question, answer, rating) "
                    "VALUES (%s, %s, %s, %s)",
                    (req.session_id, req.question, req.answer, req.rating),
                )
        logfire.info(f"📝 Feedback recorded: rating={req.rating} q='{req.question[:60]}'")
        
        try:
            langfuse = get_client()
            langfuse.score(
                trace_id=req.session_id,
                name="user-feedback",
                value=req.rating,
                comment="Thumbs up" if req.rating == 1 else "Thumbs down"
            )
        except Exception as e:
            logfire.warning(f"Could not push score to Langfuse: {e}")
            
        return {"status": "recorded"}
    except Exception as e:
        logfire.error(f"Feedback write failed: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents():
    """List all ingested documents with parser type and chunk count."""
    try:
        with get_connection() as conn:
            ensure_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, filename, parser, status, chunk_count, parse_time_s, configuration FROM documents ORDER BY ingested_at DESC"
                )
                rows = cur.fetchall()
        return [
            DocumentInfo(id=str(r[0]), filename=r[1], parser=r[2], status=r[3], chunk_count=r[4], parse_time_s=r[5], configuration=r[6])
            for r in rows
        ]
    except Exception as e:
        logfire.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.post("/api/compare", response_model=CompareResponse)
def compare_parsers(req: CompareRequest):
    """
    Run the same questions against all three parser indexes (cohere, llamaparse, docling).
    Returns per-question, per-parser metrics for fair three-way comparison.
    Uses the stateless linear pipeline (no memory).
    """
    results = []

    for question in req.questions:
        cohere_result = _run_query_pipeline(question, parser="cohere")
        llama_result = _run_query_pipeline(question, parser="llamaparse")
        docling_result = _run_query_pipeline(question, parser="docling")

        results.append(
            CompareResult(
                question=question,
                cohere={
                    "answer": cohere_result["answer"],
                    "sources": cohere_result["sources"],
                    "metrics": cohere_result["metrics"],
                },
                llamaparse={
                    "answer": llama_result["answer"],
                    "sources": llama_result["sources"],
                    "metrics": llama_result["metrics"],
                },
                docling={
                    "answer": docling_result["answer"],
                    "sources": docling_result["sources"],
                    "metrics": docling_result["metrics"],
                },
            )
        )

    # Aggregate summary
    cohere_times = [r.cohere["metrics"]["total_time_s"] for r in results]
    llama_times = [r.llamaparse["metrics"]["total_time_s"] for r in results]
    docling_times = [r.docling["metrics"]["total_time_s"] for r in results]

    summary = {
        "questions_evaluated": len(results),
        "cohere_avg_time_s": round(sum(cohere_times) / len(cohere_times), 3) if cohere_times else 0,
        "llamaparse_avg_time_s": round(sum(llama_times) / len(llama_times), 3) if llama_times else 0,
        "docling_avg_time_s": round(sum(docling_times) / len(docling_times), 3) if docling_times else 0,
    }

    return CompareResponse(status="complete", results=results, summary=summary)
