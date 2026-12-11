import time
import logfire
from app.agents.state import AgentState
from app.services.retrieval.pgvector_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents

def retrieve_node(state: AgentState):
    """
    Performs hybrid vector+keyword search and semantic reranking for technical queries.
    Tracks per-stage latency (retrieval_time_s, rerank_time_s) and stores them
    in stage_metrics for the responder to augment with generation_time_s.
    """
    query = state["current_query"]
    metadata_filter = state.get("metadata_filter")
    parser = state.get("parser")
    doc_id = state.get("doc_id")
    filename = state.get("filename")

    # ── Stage 1: Hybrid Retrieval ─────────────────────────────────────────────
    with logfire.span("🔍 Knowledge Retrieval"):
        logfire.info(
            f"Searching for: {query} with parser={parser}, doc_id={doc_id}, "
            f"filename={filename}, metadata_filter={metadata_filter}"
        )
        t0 = time.perf_counter()
        raw_results = search_enterprise_knowledge(
            query,
            limit=15,
            parser=parser,
            doc_id=doc_id,
            filename=filename,
            metadata_filter=metadata_filter,
        )
        retrieval_time = round(time.perf_counter() - t0, 3)

        # Detect whether the result came from cache (significantly faster than DB)
        cache_hit = retrieval_time < 0.05 and len(raw_results) > 0
        logfire.info(
            f"Retrieved {len(raw_results)} candidates in {retrieval_time}s "
            f"{'(cache hit)' if cache_hit else '(DB query)'}"
        )

    # ── Stage 2: Semantic Reranking ───────────────────────────────────────────
    with logfire.span("⚖️ Semantic Reranking"):
        t0 = time.perf_counter()
        reranked_docs = rerank_documents(query, raw_results, top_n=5)
        rerank_time = round(time.perf_counter() - t0, 3)
        logfire.info(f"Reranking complete. Kept top {len(reranked_docs)} chunks in {rerank_time}s.")

    return {
        "documents": reranked_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],
        "stage_metrics": {
            "retrieval_time_s": retrieval_time,
            "rerank_time_s": rerank_time,
            "candidates_retrieved": len(raw_results),
            "chunks_after_rerank": len(reranked_docs),
            "cache_hit": cache_hit,
        },
    }
