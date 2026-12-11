# pgvector Deep Consolidation — Design Spec

**Date:** 2026-09-13
**Status:** Approved (design sections reviewed in chat)
**Approach:** A — relational two-table schema + PG-native state

## 1. Goal

Make Postgres (pgvector) the single source of truth for the RAG backend. Consolidate all application state currently living outside the DB, and harden vector search / ingest performance in the same pass.

## 2. Current state (problem)

| State | Location | Problem |
|---|---|---|
| Chunks + embeddings | Flat table `enterprise_rag` | No doc lifecycle, no FK, dead `ON CONFLICT`, per-row INSERT loop, no vector index (seq scan per query) |
| Chat history | LangGraph `MemorySaver` (in-process) | Lost on restart, single-instance only |
| Chunk cache | `processed_data/*.json` | Redundant — chunks already in DB |
| Raw uploads | `uploads/` on disk, unregistered | No registry, no dedupe by content |
| Doc dedupe | `SELECT COUNT(*) WHERE source = filename` | Filename-based, breaks on rename, no content identity |

The backend already runs pgvector end-to-end (ingestion → `processor.py`, retrieval → `pgvector_service.py` with RRF hybrid search). No Qdrant references remain in code; `qdrant_data/` is a leftover directory.

## 3. Decisions

1. **Files stay on disk; PG holds registry + truth.** PG is not a blob store.
2. **Consolidation + hardening in one pass** (HNSW index, batch inserts, true upsert).
3. **Approach A:** two-table relational schema, deterministic hash-based IDs, `PostgresSaver` checkpointer.
4. **Dev DB wipes + re-ingest.** Current dataset is one test file; no data migration needed.

## 4. Schema

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id              UUID PRIMARY KEY,          -- deterministic: UUIDv5(namespace, content_hash)
    filename        TEXT NOT NULL,
    content_hash    TEXT NOT NULL UNIQUE,      -- sha256 of raw file bytes
    source_type     TEXT NOT NULL,
    parser          TEXT NOT NULL DEFAULT 'cohere',
    status          TEXT NOT NULL DEFAULT 'indexed',   -- pending | indexed | failed
    chunk_count     INT  NOT NULL DEFAULT 0,
    file_path       TEXT,                      -- disk location relative to uploads/
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id           TEXT PRIMARY KEY,             -- deterministic: doc_id:chunk_index
    doc_id       UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    content      TEXT NOT NULL,
    embedding    vector(<dim>) NOT NULL,       -- dim probed at runtime (embed-v4.0)
    metadata     JSONB NOT NULL DEFAULT '{}',
    content_tsvector tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsvector_gin   ON chunks USING gin (content_tsvector);
CREATE INDEX chunks_doc_id_idx     ON chunks (doc_id);
```

Key properties:

- **Deterministic IDs** — `documents.id = UUIDv5(NAMESPACE, sha256(file bytes))`; `chunks.id = doc_id:chunk_index`. Re-ingest of unchanged content is a no-op; changed content replaces chunks transactionally. The old dead `ON CONFLICT (id)` path disappears.
- **Cascading delete** — doc removal is `DELETE FROM documents`; chunks follow.
- **`documents` registry replaces** the filename `COUNT(*)` check and the `processed_data/` JSON cache.

## 5. Ingestion flow (`app/ingestion/processor.py` rewrite)

```
upload → sha256(file bytes)
  ├─ SELECT id, chunk_count FROM documents WHERE content_hash = %s
  │    → hit → no-op, return existing counts
  ├─ miss → INSERT documents row (status='pending', committed)
  │    → parse → chunk → embed (batched, existing embed_texts)
  │    → chunks INSERT via executemany in one transaction (single roundtrip)
  │    → success → UPDATE documents SET status='indexed', chunk_count=N
  │    → failure → chunks rollback; documents row remains with status='failed'
  └─ same filename with older content_hash → DELETE old document row (cascade) → insert new
```

- `ensure_schema()` runs idempotently at startup; `--wipe` drops and recreates both tables.
- `processed_data/` JSON cache removed entirely.
- Chunk metadata JSONB: `{page_number, chunk_index, char_len}` where available from parsers.

## 6. Retrieval (`app/services/retrieval/pgvector_service.py`)

- RRF hybrid search (cosine `<=>` + tsvector FTS) retargeted at `chunks`, `JOIN documents` for source filename.
- New optional filter params: `doc_id`, `source_type`.
- Public signature `search_enterprise_knowledge(query, limit, doc_id=None, source_type=None)` unchanged for existing callers → retriever node untouched.

## 7. Chat persistence

- `MemorySaver` → `PostgresSaver` (`langgraph-checkpoint-postgres`), official LangGraph checkpointer.
- `PostgresSaver.from_conn_string(settings.PG_CONN_STRING)`; `.setup()` at FastAPI startup.
- `thread_id` already parameterized in `/api/query`; conversations survive restarts, multi-thread ready.

## 8. Config / infra / cleanup

- `config.py`: fixed table names (`documents`, `chunks`); `UPLOADS_DIR` constant.
- `requirements.txt`: add `langgraph-checkpoint-postgres`; ensure `psycopg[binary]`.
- Delete: `qdrant_data/`, `processed_data/` (after cutover), stale notebook index files at repo root (`toronto_report_index.*`) — confirm with user before rm.
- Fix stale Qdrant strings in `main.py` response message and code comment.
- Update `rag_architecture_diagram.md` + drawio to pgvector-only.

## 9. Testing

- **Unit** (pytest, injected fake embedder — no network):
  - deterministic IDs stable; re-ingest no-op; changed content replaces chunks
  - `ensure_schema()` idempotent; wipe recreates
  - retrieval: RRF ordering on seeded fixtures; doc filter works
- **Integration** (real PG via docker-compose):
  - full ingest → query roundtrip through `/api/ingest` + `/api/query`
  - chat history survives simulated restart (new connection, same `thread_id`)
- **Regression baseline:** golden Q&A pair against `test.pdf` before/after; answers comparable.

## 10. Out of scope

- Object storage migration (files stay on local disk).
- Auth / multi-user tenancy (`thread_id` plumbing only).
- Rerank service changes.
- Notebooks (`notebooks/`) — exercises, untouched.
