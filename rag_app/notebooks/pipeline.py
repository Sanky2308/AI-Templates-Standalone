from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import cohere
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING & CONFIG
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("rag")

CONFIG = {
    "parse_model":    "parse-v5.0",
    "embed_model":    "embed-v4.0",
    "rerank_model":   "rerank-english-v3.0",
    "chat_model":     "command-a-plus-05-2026",
    "chunk_size":     800,
    "chunk_overlap":  200,
    "retrieve_top_n": 20,
    "rerank_top_n":   5,
    "dpi":            150,
    "temperature":    0.3,
    "parse_workers":  5,
    "embed_batch":    90,
    "batch_sleep":    0,
    "max_retries":    5,
    "max_history":    6,
    "pricing": {
        "embed-v4.0":              {"per_mtok": 0.10},
        "rerank-english-v3.0":     {"per_1k_search": 2.00},
        "command-a-plus-05-2026":  {"in_per_mtok": 2.50, "out_per_mtok": 10.00},
    },
}

PREAMBLE = """## Task & Context
You are an expert financial document analyst. Answer using ONLY the provided
documents. Cite page numbers when relevant.

## Financial reporting rules
- Net financial position, net debt, and accumulated surplus are DISTINCT line
  items under public sector accounting — never use them interchangeably.
- Net financial position = financial assets − liabilities.
- Accumulated surplus = net financial position + non-financial assets.
- Never add figures from different breakdown dimensions (e.g. functional vs.
  object expense categories) — they are alternative cuts of the same total.
- Always state the statement scope (consolidated vs. fund-level) and the units
  (thousands vs. millions) exactly as reported.

## Style
Be concise. Preserve all numbers exactly. Use bullet points for figure lists.
"""

BASE_DIR = Path(__file__).parent
OUT = BASE_DIR / "output"
(OUT / "runs").mkdir(parents=True, exist_ok=True)
(OUT / "compare").mkdir(parents=True, exist_ok=True)
(OUT / "indexes").mkdir(parents=True, exist_ok=True)
METRICS_FILE = OUT / "metrics.jsonl"

from cohere.errors import TooManyRequestsError
RETRYABLE = (TooManyRequestsError,)


def _retry(fn, what: str):
    for attempt in range(CONFIG["max_retries"]):
        try:
            return fn()
        except RETRYABLE:
            wait = 2 ** attempt
            log.warning("%s rate-limited; retry in %ds (%d/%d)",
                        what, wait, attempt + 1, CONFIG["max_retries"])
            time.sleep(wait)
    raise RuntimeError(f"{what} failed after {CONFIG['max_retries']} retries")


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StageMetric:
    run_id: str
    stage: str
    parser: str | None = None
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0
    cost_usd: float = 0.0
    detail: dict = field(default_factory=dict)
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MetricsLogger:
    def __init__(self, run_id: str | None = None):
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S") + \
            "_" + uuid.uuid4().hex[:6]
        self.stages: list[StageMetric] = []
        self._starts: dict[str, float] = {}

    def start(self, stage: str):
        self._starts[stage] = time.perf_counter()

    def stop(self, stage: str, parser: str | None = None, api_calls: int = 0,
             in_toks: int = 0, out_toks: int = 0, **detail) -> StageMetric:
        m = StageMetric(
            run_id=self.run_id, stage=stage, parser=parser,
            latency_s=round(time.perf_counter() - self._starts[stage], 3),
            input_tokens=in_toks, output_tokens=out_toks,
            api_calls=api_calls, detail=detail,
        )
        m.cost_usd = self._cost(m)
        self.stages.append(m)
        with METRICS_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(m), ensure_ascii=False) + "\\n")
        return m

    @staticmethod
    def _cost(m: StageMetric) -> float:
        p = CONFIG["pricing"]
        if m.stage == "embed":
            return round((m.input_tokens or 1) / 1e6 *
                         p.get(CONFIG["embed_model"], {}).get("per_mtok", 0), 6)
        if m.stage == "rerank":
            return round(m.api_calls / 1000 *
                         p.get(CONFIG["rerank_model"], {}).get("per_1k_search", 0), 6)
        if m.stage == "generate":
            pr = p.get(CONFIG["chat_model"], {})
            return round(m.input_tokens / 1e6 * pr.get("in_per_mtok", 0)
                         + m.output_tokens / 1e6 * pr.get("out_per_mtok", 0), 6)
        return 0.0

    def summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "total_latency_s": round(sum(s.latency_s for s in self.stages), 3),
            "total_tokens": sum(s.input_tokens + s.output_tokens for s in self.stages),
            "total_cost_usd": round(sum(s.cost_usd for s in self.stages), 6),
            "stages": [asdict(s) for s in self.stages],
        }

# ─────────────────────────────────────────────────────────────────────────────
# PARSER BACKENDS
# ─────────────────────────────────────────────────────────────────────────────

Block = dict

class BaseParser(ABC):
    name = "base"

    @abstractmethod
    def parse(self, pdf_path: str, metrics: MetricsLogger) -> list[Block]: ...

class CohereParseParser(BaseParser):
    name = "cohere"

    def __init__(self, client: cohere.ClientV2):
        self.co = client

    @staticmethod
    def _to_data_uri(page) -> str:
        from PIL import Image
        buf = BytesIO()
        IMG_MAX_SIZE = 1536
        page.thumbnail((IMG_MAX_SIZE, IMG_MAX_SIZE), Image.Resampling.LANCZOS)
        if page.mode != "RGB":
            page = page.convert("RGB")
        page.save(buf, format="WEBP", quality=90)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()

    def _parse_page(self, pdf_path: str, page_num: int):
        from pdf2image import convert_from_path
        page = convert_from_path(pdf_path, dpi=CONFIG["dpi"],
                                 first_page=page_num, last_page=page_num)[0]
        uri = self._to_data_uri(page)
        page.close()
        resp = _retry(lambda: self.co.parse(
            model=CONFIG["parse_model"],
            document={"type": "image_url", "image_url": uri},
            output_format="blocks"), f"parse p{page_num}")
        blocks: list[Block] = []
        for pp in resp.pages:
            for b in getattr(pp, "blocks", []) or []:
                if b.type == "text":
                    content = (getattr(b.text, "content", "") or "").strip() if b.text else ""
                    if content:
                        blocks.append({"type": "text", "content": content,
                                       "page_number": page_num, "source": pdf_path})
                elif b.type == "table":
                    desc = getattr(b.table, "description", "") or "" if b.table else ""
                    html = getattr(b.table, "html", "") or "" if b.table else ""
                    blocks.append({"type": "table",
                                   "content": f"[TABLE — Page {page_num}]\\n"
                                              f"Description: {desc}\\nHTML:\\n{html}",
                                   "description": desc,
                                   "page_number": page_num, "source": pdf_path})
        return page_num, blocks

    def parse(self, pdf_path: str, metrics: MetricsLogger) -> list[Block]:
        from pdf2image import pdfinfo_from_path
        total = pdfinfo_from_path(pdf_path)["Pages"]
        log.info("[%s] parsing %d pages, %d workers", self.name, total,
                 CONFIG["parse_workers"])
        metrics.start("parse")
        results, errors, done = {}, [], 0
        with ThreadPoolExecutor(max_workers=CONFIG["parse_workers"]) as ex:
            futs = {ex.submit(self._parse_page, pdf_path, p): p
                    for p in range(1, total + 1)}
            for fut in as_completed(futs):
                try:
                    p, blocks = fut.result()
                    results[p] = blocks
                except Exception as e:
                    errors.append(f"p{futs[fut]}: {e}")
                done += 1
                if done % 10 == 0 or done == total:
                    log.info("[%s] %d/%d pages", self.name, done, total)
        for e in errors:
            log.error("[%s] %s", self.name, e)
        blocks = [b for p in sorted(results) for b in results[p]]
        metrics.stop("parse", parser=self.name, api_calls=total,
                     pages=total, blocks=len(blocks), errors=len(errors))
        return blocks

class LlamaParseParser(BaseParser):
    name = "llamaparse"

    def parse(self, pdf_path: str, metrics: MetricsLogger) -> list[Block]:
        from llama_cloud import LlamaCloud
        client = LlamaCloud()
        
        log.info("[%s] parsing %s (cloud, single job)", self.name, pdf_path)
        metrics.start("parse")
        try:
            file = client.files.create(file=pdf_path, purpose="parse")
            result = client.parsing.parse(
                file_id=file.id,
                tier="agentic_plus",
                version="latest",
                processing_options={"specialized_chart_parsing": "agentic_plus"},
                expand=["items"],
            )
            
            blocks: list[Block] = []
            if getattr(result, "items", None) and result.items.pages:
                for page in result.items.pages:
                    page_num = page.page_number
                    if hasattr(page, "items") and page.items:
                        for item in page.items:
                            item_type = getattr(item, "type", None)
                            if item_type == "table":
                                csv = getattr(item, "csv", "") or ""
                                md = getattr(item, "md", "") or ""
                                blocks.append({
                                    "type": "table",
                                    "content": f"[TABLE — Page {page_num}]\n{md}\nCSV:\n{csv}",
                                    "description": "LlamaParse Extracted Table",
                                    "page_number": page_num,
                                    "source": pdf_path
                                })
                            elif item_type in ("text", "heading", "header", "footer"):
                                md = getattr(item, "md", "") or ""
                                if md.strip():
                                    blocks.append({
                                        "type": "text",
                                        "content": md.strip(),
                                        "page_number": page_num,
                                        "source": pdf_path
                                    })
            
            metrics.stop("parse", parser=self.name, api_calls=1,
                         pages=len(result.items.pages) if getattr(result, "items", None) else 0, 
                         blocks=len(blocks), errors=0)
            return blocks
        except Exception as e:
            metrics.stop("parse", parser=self.name, api_calls=1,
                         pages=0, blocks=0, errors=1)
            log.error("[%s] Error: %s", self.name, e)
            return []

def get_parser(name: str, co: cohere.ClientV2) -> BaseParser:
    return {"cohere": CohereParseParser(co),
            "llamaparse": LlamaParseParser()}[name]

# ─────────────────────────────────────────────────────────────────────────────
# CHUNK / EMBED / RETRIEVE / RERANK / GENERATE
# ─────────────────────────────────────────────────────────────────────────────

def chunk_blocks(blocks: list[Block]) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"], chunk_overlap=CONFIG["chunk_overlap"],
        separators=["\\n\\n", "\\n", ". ", " ", ""])
    consumed, chunks, n, i = set(), [], len(blocks), 0
    while i < n:
        if i in consumed:
            i += 1
            continue
        b = blocks[i]
        if b["type"] == "table":
            fused = []
            if i > 0 and blocks[i - 1]["type"] == "text" and (i - 1) not in consumed:
                prev = blocks[i - 1]["content"].strip()
                if len(prev) <= 400:
                    fused.append(f"[CONTEXT BEFORE TABLE]\\n{prev}")
                    consumed.add(i - 1)
            fused.append(b["content"])
            if i + 1 < n and blocks[i + 1]["type"] == "text":
                nxt = blocks[i + 1]["content"].strip()
                if len(nxt) <= 400:
                    fused.append(f"[CONTEXT AFTER TABLE]\\n{nxt}")
                    consumed.add(i + 1)
                    i += 1
            chunks.append({"text": "\\n\\n".join(fused), "type": "table",
                           "description": b.get("description", ""),
                           "page_number": b["page_number"], "source": b["source"]})
        else:
            for j, sub in enumerate(splitter.split_text(b["content"].strip())):
                if sub.strip():
                    chunks.append({"text": sub.strip(), "type": "text",
                                   "page_number": b["page_number"],
                                   "source": b["source"], "sub_chunk": j})
        i += 1
    log.info("chunked: %d chunks", len(chunks))
    return chunks

class Pipeline:
    def __init__(self, pdf_path: str, parser_name: str = "cohere",
                 co: cohere.ClientV2 | None = None):
        self.co = co or cohere.ClientV2(os.environ["COHERE_API_KEY"])
        self.parser = get_parser(parser_name, self.co)
        self.pdf_path = pdf_path
        digest = hashlib.md5(str(Path(pdf_path).resolve()).encode()).hexdigest()[:8]
        self.index_dir = OUT / "indexes" / f"{parser_name}_{Path(pdf_path).stem}_{digest}"
        self.metrics = MetricsLogger()
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

        if self._index_exists():
            self._load()
        else:
            self._ingest()

    def _index_exists(self) -> bool:
        return (self.index_dir / "embeddings.npy").exists() and \
               (self.index_dir / "chunks.json").exists()

    def _ingest(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        blocks = self.parser.parse(self.pdf_path, self.metrics)
        if not blocks:
            raise RuntimeError(f"{self.parser.name}: zero blocks from {self.pdf_path}")

        self.metrics.start("chunk")
        self.chunks = chunk_blocks(blocks)
        self.metrics.stop("chunk", parser=self.parser.name,
                          chunks=len(self.chunks))

        log.info("embedding %d chunks ...", len(self.chunks))
        self.metrics.start("embed")
        texts = [c["text"] for c in self.chunks]
        bs, vecs, calls, in_toks = CONFIG["embed_batch"], [], 0, 0
        for s in range(0, len(texts), bs):
            resp = _retry(lambda b=texts[s:s + bs]: self.co.embed(
                model=CONFIG["embed_model"], texts=b,
                input_type="search_document", embedding_types=["float"]),
                f"embed batch {s // bs + 1}")
            vecs.extend(resp.embeddings.float)
            calls += 1
            if resp.meta and resp.meta.billed_units:
                in_toks += resp.meta.billed_units.input_tokens or 0
            if CONFIG["batch_sleep"]:
                time.sleep(CONFIG["batch_sleep"])
        self.embeddings = np.array(vecs, dtype=np.float32)
        self.metrics.stop("embed", parser=self.parser.name, api_calls=calls,
                          in_toks=in_toks or sum(len(t) // 4 for t in texts),
                          shape=list(self.embeddings.shape))
        self._save()
        log.info("ingestion complete: %d chunks, %s", len(self.chunks),
                 self.embeddings.shape)

    def _save(self):
        np.save(self.index_dir / "embeddings.npy", self.embeddings)
        (self.index_dir / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        log.info("index cached -> %s", self.index_dir)

    def _load(self):
        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        self.chunks = json.loads((self.index_dir / "chunks.json")
                                 .read_text(encoding="utf-8"))
        log.info("index loaded: %d chunks %s", len(self.chunks),
                 self.embeddings.shape)

    def query(self, question: str,
              chat_history: list[dict] | None = None) -> "QueryResponse":
        self.metrics.start("retrieve")
        resp = self.co.embed(model=CONFIG["embed_model"], texts=[question],
                             input_type="search_query", embedding_types=["float"])
        q = np.array(resp.embeddings.float[0], dtype=np.float32)
        d = self.embeddings / (np.linalg.norm(self.embeddings, axis=1,
                                              keepdims=True) + 1e-10)
        scores = d @ (q / (np.linalg.norm(q) + 1e-10))
        top = np.argsort(scores)[::-1][:CONFIG["retrieve_top_n"]]
        candidates = [{**self.chunks[i], "score": float(scores[i])} for i in top]
        self.metrics.stop("retrieve", parser=self.parser.name, api_calls=1,
                          top_score=round(float(scores[top[0]]), 4))

        self.metrics.start("rerank")
        rr = self.co.rerank(
            model=CONFIG["rerank_model"], query=question,
            documents=[c["description"] if (c["type"] == "table"
                                            and c.get("description")) else c["text"]
                       for c in candidates],
            top_n=CONFIG["rerank_top_n"])
        reranked = [{**candidates[r.index],
                     "rerank_score": round(r.relevance_score, 4)}
                    for r in rr.results]
        self.metrics.stop("rerank", parser=self.parser.name, api_calls=1)

        self.metrics.start("generate")
        documents = [{"id": str(i),
                      "data": {"title": f"Page {c['page_number']} [{c['type'].upper()}]",
                               "page": str(c["page_number"]), "snippet": c["text"]}}
                     for i, c in enumerate(reranked)]
        history = (chat_history or [])[-CONFIG["max_history"] * 2:]
        messages = ([{"role": "system", "content": PREAMBLE}] + history
                    + [{"role": "user", "content": question}])
        chat = self.co.chat(model=CONFIG["chat_model"], messages=messages,
                            documents=documents,
                            temperature=CONFIG["temperature"])
        in_toks = out_toks = 0
        if chat.usage and chat.usage.billed_units:
            in_toks = chat.usage.billed_units.input_tokens or 0
            out_toks = chat.usage.billed_units.output_tokens or 0
        self.metrics.stop("generate", parser=self.parser.name, api_calls=1,
                          in_toks=in_toks, out_toks=out_toks)

        answer = next((it.text for it in chat.message.content
                       if getattr(it, "type", None) == "text"), "")
        citations = []
        if chat.message.citations:
            sorted_citations = sorted(chat.message.citations, key=lambda c: c.start, reverse=True)
            for citation in sorted_citations:
                source_ids = [source.id.split(':')[-1] for source in citation.sources]
                citation_text = f"[{','.join(source_ids)}]"
                answer = answer[:citation.end] + citation_text + answer[citation.end:]
            for cit in (chat.message.citations):
                pages = sorted({int(s.document["page"]) for s in cit.sources
                                if getattr(s, "type", None) == "document"
                                and s.document and str(s.document.get("page", "")).isdigit()})
                citations.append({"text": cit.text, "pages": pages})

        result = QueryResponse(
            run_id=self.metrics.run_id, question=question, answer=answer,
            citations=citations,
            sources=[{"page": c["page_number"], "type": c["type"],
                      "rerank_score": c.get("rerank_score", 0)}
                     for c in reranked],
            metrics=self.metrics.summary(), parser=self.parser.name,
            pdf=self.pdf_path)
        result.save()
        return result

@dataclass
class QueryResponse:
    run_id: str
    question: str
    answer: str
    citations: list[dict]
    sources: list[dict]
    metrics: dict
    parser: str
    pdf: str
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        m = self.metrics
        lines = [
            f"# RAG Response — {self.run_id}",
            "",
            f"- **PDF**: `{self.pdf}`  |  **Parser**: {self.parser}",
            f"- **Timestamp**: {self.ts}",
            "",
            "## Question",
            self.question,
            "",
            "## Answer",
            self.answer,
            "",
            "## Citations",
        ]
        for c in self.citations:
            pages = ", ".join(f"p.{p}" for p in c["pages"]) or "n/a"
            lines.append(f"- {c['text']} — *{pages}*")
        lines += ["", "## Sources", "| Page | Type | Rerank score |",
                  "|---|---|---|"]
        for s in self.sources:
            lines.append(f"| {s['page']} | {s['type']} | {s['rerank_score']} |")
        lines += [
            "", "## Metrics",
            f"- Total latency: **{m['total_latency_s']}s**",
            f"- Total tokens: **{m['total_tokens']:,}**",
            f"- Estimated cost: **${m['total_cost_usd']:.6f}**",
            "", "| Stage | Latency (s) | In tok | Out tok | Cost (USD) |",
            "|---|---|---|---|---|",
        ]
        for st in m["stages"]:
            lines.append(f"| {st['stage']} | {st['latency_s']} | "
                         f"{st['input_tokens']:,} | {st['output_tokens']:,} | "
                         f"{st['cost_usd']:.6f} |")
        return "\n".join(lines) + "\n"

    def save(self) -> tuple[Path, Path]:
        jpath = OUT / "runs" / f"{self.run_id}.json"
        mpath = OUT / "runs" / f"{self.run_id}.md"
        jpath.write_text(self.to_json(), encoding="utf-8")
        mpath.write_text(self.to_markdown(), encoding="utf-8")
        log.info("response saved -> %s / %s", jpath, mpath)
        return jpath, mpath
