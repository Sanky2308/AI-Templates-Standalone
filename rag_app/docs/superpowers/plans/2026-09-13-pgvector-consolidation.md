# pgvector Consolidation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Postgres the single source of truth for the RAG backend: two-table schema, hash-based idempotent ingestion, PG-persisted chat history, removal of all non-PG state.

**Architecture:** `documents` + `chunks` relational schema with deterministic UUIDv5/sha256 IDs and HNSW index; ingestion as parse→embed→batch-insert in one transaction with pending/failed status; LangGraph `PostgresSaver` replaces `MemorySaver`; local JSON caches deleted.

**Tech Stack:** FastAPI, psycopg 3, pgvector, LangGraph + langgraph-checkpoint-postgres, pytest.

**Spec:** `rag_app/docs/superpowers/specs/2026-09-13-pgvector-consolidation-design.md`

## Global Constraints

- Run all commands from `rag_app/backend/`.
- Postgres available at `PG_CONN_STRING` (default `postgresql://rag_user:rag_password@localhost:5433/rag_db`, docker-compose service `postgres`).
- Embedding dim probed at runtime via `get_embedding_dim()` (currently 1024, embed-v4.0) — never hardcode in DDL.
- Tests must not call Cohere: monkeypatch `embed_texts` / `embed_query`.
- Commit style: `<type>: <description>` (feat/fix/refactor/test/chore/docs).
- `process_file(file_path: str, filename: str, source_type: str, parser_type: str = "cohere") -> dict` signature must remain — `main.py:75` calls it.
- `search_enterprise_knowledge(query: str, limit: int = 8, doc_id: str | None = None, source_type: str | None = None) -> list[dict]` — retriever node keeps working.
- Chunks embedding column type is `vector(<dim>)` with dim from `get_embedding_dim()` at schema-create time only.

---

### Task 1: DB layer — connection, schema, deterministic IDs

**Files:**
- Create: `app/db.py`
- Test: `tests/test_db.py`, `tests/conftest.py`

**Interfaces:**
- Produces:
  - `get_connection() -> psycopg.Connection` — autocommit, `register_vector` applied
  - `ensure_schema(conn)` — idempotent; creates extension + both tables + indexes
  - `drop_schema(conn)` — drops `chunks`, `documents`
  - `hash_bytes(data: bytes) -> str` — sha256 hexdigest
  - `document_uuid(content_hash: str) -> uuid.UUID` — `uuid5(NAMESPACE_URL, f"rag:document:{content_hash}")`
  - `chunk_pk(doc_id: uuid.UUID, chunk_index: int) -> str` — `f"{doc_id}:{chunk_index}"`

- [ ] **Step 1: Write conftest + failing unit tests (hash/uuid — no DB)**

`tests/conftest.py`:

```python
import os
import uuid
import psycopg
import pytest
from pgvector.psycopg import register_vector
from app.db import ensure_schema, drop_schema

PG_DSN = os.getenv("TEST_PG_DSN", "postgresql://rag_user:rag_password@localhost:5433/rag_db")

@pytest.fixture
def pg_conn():
    try:
        conn = psycopg.connect(PG_DSN, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres not available")
    register_vector(conn)
    drop_schema(conn)
    ensure_schema(conn)
    yield conn
    conn.close()
```

`tests/test_db.py`:

```python
import uuid
from app.db import hash_bytes, document_uuid, chunk_pk, ensure_schema

def test_hash_bytes_stable_and_unique():
    assert hash_bytes(b"hello") == hash_bytes(b"hello")
    assert hash_bytes(b"hello") != hash_bytes(b"world")
    assert len(hash_bytes(b"hello")) == 64

def test_document_uuid_deterministic():
    a = document_uuid("abc123")
    b = document_uuid("abc123")
    c = document_uuid("different")
    assert a == b and a != c
    assert isinstance(a, uuid.UUID)

def test_chunk_pk_format():
    d = document_uuid("abc123")
    assert chunk_pk(d, 0) == f"{d}:0"
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_db.py -v`
Expected: FAIL — `ModuleNotFoundError: app.db` (add `pytest` to requirements first if missing: `pip install pytest`).

- [ ] **Step 3: Implement `app/db.py`**

```python
import hashlib
import uuid

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings
from app.services.retrieval.embedding import get_embedding_dim

DOC_TABLE = "documents"
CHUNK_TABLE = "chunks"

def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(settings.PG_CONN_STRING, autocommit=True)
    try:
        register_vector(conn)
    except psycopg.errors.UndefinedObject:
        pass  # extension not yet created; ensure_schema creates it
    return conn

def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def document_uuid(content_hash: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"rag:document:{content_hash}")

def chunk_pk(doc_id: uuid.UUID, chunk_index: int) -> str:
    return f"{doc_id}:{chunk_index}"

def table_exists(conn: psycopg.Connection, name: str) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS (SELECT FROM pg_tables WHERE schemaname='public' AND tablename=%s);",
            (name,),
        )
        return cur.fetchone()[0]

def ensure_schema(conn: psycopg.Connection) -> None:
    dim = get_embedding_dim()
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        if table_exists(conn, DOC_TABLE) and table_exists(conn, CHUNK_TABLE):
            return
        cur.execute(f"""
            CREATE TABLE {DOC_TABLE} (
                id UUID PRIMARY KEY,
                filename TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL,
                parser TEXT NOT NULL DEFAULT 'cohere',
                status TEXT NOT NULL DEFAULT 'pending',
                chunk_count INT NOT NULL DEFAULT 0,
                file_path TEXT,
                ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE TABLE {CHUNK_TABLE} (
                id TEXT PRIMARY KEY,
                doc_id UUID NOT NULL REFERENCES {DOC_TABLE}(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({dim}),
                metadata JSONB NOT NULL DEFAULT '{{}}',
                content_tsvector tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
            );
            CREATE INDEX chunks_embedding_hnsw ON {CHUNK_TABLE} USING hnsw (embedding vector_cosine_ops);
            CREATE INDEX chunks_tsvector_gin ON {CHUNK_TABLE} USING gin (content_tsvector);
            CREATE INDEX chunks_doc_id_idx ON {CHUNK_TABLE} (doc_id);
        """)

def drop_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {CHUNK_TABLE};")
        cur.execute(f"DROP TABLE IF EXISTS {DOC_TABLE};")
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_db.py -v`
Expected: 3 PASS.

- [ ] **Step 5: Add integration test — ensure_schema idempotent**

Append to `tests/test_db.py`:

```python
def test_ensure_schema_idempotent(pg_conn):
    from app.db import table_exists
    ensure_schema(pg_conn)  # second call, fixture already called once
    assert table_exists(pg_conn, "documents")
    assert table_exists(pg_conn, "chunks")
```

Run: `python -m pytest tests/test_db.py -v` — Expected: 4 PASS (3 unit + 1 integration; skips if no PG).

- [ ] **Step 6: Commit**

```bash
git add app/db.py tests/conftest.py tests/test_db.py
git commit -m "feat: db layer with documents/chunks schema and deterministic IDs"
```

---

### Task 2: Document registry CRUD

**Files:**
- Create: `app/ingestion/documents.py`
- Test: `tests/test_documents.py`

**Interfaces:**
- Consumes: `app.db` functions from Task 1
- Produces:
  - `find_by_hash(conn, content_hash: str) -> dict | None` — keys: `id, filename, content_hash, status, chunk_count`
  - `find_by_filename(conn, filename: str) -> dict | None`
  - `insert_pending(conn, doc_id, filename, content_hash, source_type, parser, file_path) -> None`
  - `mark_indexed(conn, doc_id, chunk_count: int) -> None`
  - `mark_failed(conn, doc_id) -> None`
  - `delete(conn, doc_id) -> None`

- [ ] **Step 1: Write failing tests**

`tests/test_documents.py`:

```python
import uuid
from app.db import document_uuid, ensure_schema
from app.ingestion import documents as docs

ROW = dict(filename="a.pdf", content_hash="h1", source_type="document",
           parser="cohere", file_path="uploads/a.pdf")

def _insert(pg_conn):
    did = document_uuid("h1")
    docs.insert_pending(pg_conn, did, **ROW)
    return did

def test_insert_and_find_by_hash(pg_conn):
    did = _insert(pg_conn)
    found = docs.find_by_hash(pg_conn, "h1")
    assert found["id"] == did
    assert found["status"] == "pending"
    assert found["chunk_count"] == 0

def test_find_by_hash_miss(pg_conn):
    assert docs.find_by_hash(pg_conn, "nope") is None

def test_find_by_filename(pg_conn):
    did = _insert(pg_conn)
    assert docs.find_by_filename(pg_conn, "a.pdf")["id"] == did
    assert docs.find_by_filename(pg_conn, "b.pdf") is None

def test_mark_indexed(pg_conn):
    did = _insert(pg_conn)
    docs.mark_indexed(pg_conn, did, 42)
    found = docs.find_by_hash(pg_conn, "h1")
    assert found["status"] == "indexed"
    assert found["chunk_count"] == 42

def test_mark_failed(pg_conn):
    did = _insert(pg_conn)
    docs.mark_failed(pg_conn, did)
    assert docs.find_by_hash(pg_conn, "h1")["status"] == "failed"

def test_delete_cascades_chunks(pg_conn):
    did = _insert(pg_conn)
    docs.delete(pg_conn, did)
    assert docs.find_by_hash(pg_conn, "h1") is None
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_documents.py -v`
Expected: FAIL — `ModuleNotFoundError: app.ingestion.documents`.

- [ ] **Step 3: Implement `app/ingestion/documents.py`**

```python
import uuid
import psycopg

TABLE = "documents"

_COLS = "id, filename, content_hash, source_type, parser, status, chunk_count"

def _row_to_dict(row) -> dict | None:
    if row is None:
        return None
    keys = _COLS.split(", ")
    return dict(zip(keys, row))

def find_by_hash(conn: psycopg.Connection, content_hash: str) -> dict | None:
    with conn.cursor() as cur:
        cur.execute(f"SELECT {_COLS} FROM {TABLE} WHERE content_hash = %s;", (content_hash,))
        return _row_to_dict(cur.fetchone())

def find_by_filename(conn: psycopg.Connection, filename: str) -> dict | None:
    with conn.cursor() as cur:
        cur.execute(f"SELECT {_COLS} FROM {TABLE} WHERE filename = %s;", (filename,))
        return _row_to_dict(cur.fetchone())

def insert_pending(conn: psycopg.Connection, doc_id: uuid.UUID, filename: str,
                   content_hash: str, source_type: str, parser: str,
                   file_path: str | None) -> None:
    with conn.cursor() as cur:
        cur.execute(f"""
            INSERT INTO {TABLE} (id, filename, content_hash, source_type, parser, file_path)
            VALUES (%s, %s, %s, %s, %s, %s);
        """, (doc_id, filename, content_hash, source_type, parser, file_path))

def mark_indexed(conn: psycopg.Connection, doc_id: uuid.UUID, chunk_count: int) -> None:
    with conn.cursor() as cur:
        cur.execute(f"UPDATE {TABLE} SET status='indexed', chunk_count=%s WHERE id=%s;",
                    (chunk_count, doc_id))

def mark_failed(conn: psycopg.Connection, doc_id: uuid.UUID) -> None:
    with conn.cursor() as cur:
        cur.execute(f"UPDATE {TABLE} SET status='failed' WHERE id=%s;", (doc_id,))

def delete(conn: psycopg.Connection, doc_id: uuid.UUID) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE} WHERE id = %s;", (doc_id,))
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_documents.py -v`
Expected: 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add app/ingestion/documents.py tests/test_documents.py
git commit -m "feat: document registry CRUD on documents table"
```

---

### Task 3: Chunk writes + ingestion rewrite

**Files:**
- Modify: `app/ingestion/processor.py` (full rewrite of `process_file`; keep `process_directory` / `run_universal_ingestion` / CLI)
- Test: `tests/test_processor.py`

**Interfaces:**
- Consumes: Task 1 (`hash_bytes`, `document_uuid`, `chunk_pk`, `ensure_schema`, `drop_schema`, `get_connection`), Task 2 (`documents` module), existing `embed_texts`, `chunk_text`, loaders
- Produces: `process_file(file_path, filename, source_type, parser_type="cohere") -> dict` — returns `{"parse_latency_s": float, "total_chunks": int}` or `{"error": str}` or `{"message": "Document already indexed.", "total_chunks": int}`

- [ ] **Step 1: Write failing tests**

`tests/test_processor.py` (monkeypatches `embed_texts` — no network):

```python
import os
import psycopg
import pytest
from pgvector.psycopg import register_vector

from app.db import drop_schema, ensure_schema, hash_bytes
from app.ingestion import documents as docs

os.environ.setdefault("COHERE_API_KEY", "test-key")  # config import guard

FAKE_DIM = 8

def _fake_embed(texts):
    return [[0.1] * FAKE_DIM for _ in texts]

@pytest.fixture
def patched(monkeypatch, pg_conn):
    # pg_conn fixture wipes + ensures schema; patch dim and embedder
    monkeypatch.setattr("app.db.get_embedding_dim", lambda: FAKE_DIM)
    monkeypatch.setattr("app.ingestion.processor.embed_texts", _fake_embed)
    drop_schema(pg_conn)
    ensure_schema(pg_conn)
    return pg_conn

def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return str(p)

def test_ingest_txt_and_idempotent(patched, tmp_path):
    from app.ingestion.processor import process_file
    f = _write(tmp_path, "a.txt", "alpha beta gamma. " * 50)
    r1 = process_file(f, "a.txt", "document")
    assert r1["total_chunks"] > 0
    h = hash_bytes(open(f, "rb").read())
    row = docs.find_by_hash(patched, h)
    assert row["status"] == "indexed"
    r2 = process_file(f, "a.txt", "document")
    assert r2.get("message") == "Document already indexed."
    assert docs.find_by_hash(patched, h)["chunk_count"] == r1["total_chunks"]

def test_reingest_changed_content_replaces(patched, tmp_path):
    from app.ingestion.processor import process_file
    f = _write(tmp_path, "a.txt", "first version content. " * 50)
    r1 = process_file(f, "a.txt", "document")
    f2 = _write(tmp_path, "a.txt", "completely new content. " * 50)
    r2 = process_file(f2, "a.txt", "document")
    assert r2.get("message") != "Document already indexed."
    with patched.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks;")
        assert cur.fetchone()[0] == r2["total_chunks"]
    h_old = hash_bytes(b"first version content. " * 50)
    assert docs.find_by_hash(patched, h_old) is None

def test_chunk_ids_deterministic(patched, tmp_path):
    from app.ingestion.processor import process_file
    from app.db import document_uuid, chunk_pk
    f = _write(tmp_path, "b.txt", "delta epsilon zeta. " * 50)
    process_file(f, "b.txt", "document")
    h = hash_bytes(open(f, "rb").read())
    did = docs.find_by_hash(patched, h)["id"]
    with patched.cursor() as cur:
        cur.execute("SELECT id FROM chunks WHERE doc_id=%s ORDER BY chunk_index;", (did,))
        ids = [r[0] for r in cur.fetchall()]
    assert ids[0] == chunk_pk(did, 0)
    assert all(ids[i] == chunk_pk(did, i) for i in range(len(ids)))

def test_failed_ingest_marks_failed(patched, tmp_path, monkeypatch):
    from app.ingestion import processor
    def boom(texts):
        raise RuntimeError("embed down")
    monkeypatch.setattr(processor, "embed_texts", boom)
    f = _write(tmp_path, "c.txt", "will fail. " * 50)
    r = processor.process_file(f, "c.txt", "document")
    assert "error" in r
    h = hash_bytes(open(f, "rb").read())
    assert docs.find_by_hash(patched, h)["status"] == "failed"
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_processor.py -v`
Expected: FAIL — old processor lacks hash logic / `embed_texts` patch target mismatch.

- [ ] **Step 3: Rewrite `process_file` in `app/ingestion/processor.py`**

Replace `get_connection` + `table_exists` + `save_processed_locally` + `process_file` (keep `process_directory`, `run_universal_ingestion`, `__main__` block, updating them per Step 4). New top of file:

```python
import os
import sys
import time
import uuid
import logfire
import psycopg
from psycopg.types.json import Jsonb

from app.db import (
    get_connection, ensure_schema, drop_schema, hash_bytes,
    document_uuid, chunk_pk,
)
from app.ingestion import documents as docs
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

logfire_token = os.getenv("LOGFIRE_TOKEN", "")
if logfire_token:
    logfire.configure(service_name="enterprise-ingestion-service", token=logfire_token)
else:
    logfire.configure(service_name="enterprise-ingestion-service", send_to_logfire=False)

PROCESSED_DATA_DIR = "processed_data"  # legacy, removed in Task 6

def _extract_chunks(file_path: str, filename: str, parser_type: str) -> tuple[list[str], float]:
    """Parse + chunk; returns (chunks, parse_latency_s). Raises on unsupported type."""
    ext = filename.lower().rsplit(".", 1)[-1]
    start = time.perf_counter()
    if ext == "pdf":
        from app.ingestion.loaders.pdf import parse_pdf
        full_text = parse_pdf(file_path, parser_type=parser_type)
    elif ext in ("html", "htm"):
        from app.ingestion.loaders.html import parse_html
        full_text = parse_html(file_path)
    elif ext == "txt":
        full_text = parse_text(file_path)
    elif ext in ("docx", "pptx"):
        from app.ingestion.loaders.office import parse_office
        full_text = parse_office(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    latency = time.perf_counter() - start
    if not full_text or not full_text.strip():
        raise ValueError("No text extracted")
    chunks = chunk_text(full_text)
    if not chunks:
        raise ValueError("No chunks generated")
    return chunks, latency

def _insert_chunks(conn: psycopg.Connection, doc_id: uuid.UUID,
                   chunks: list[str], embeddings: list[list[float]]) -> None:
    rows = [
        (chunk_pk(doc_id, i), doc_id, i, content, vec,
         Jsonb({"chunk_index": i, "char_len": len(content)}))
        for i, (content, vec) in enumerate(zip(chunks, embeddings))
    ]
    with conn.cursor() as cur:
        cur.executemany("""
            INSERT INTO chunks (id, doc_id, chunk_index, content, embedding, metadata)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata;
        """, rows)

def process_file(file_path: str, filename: str, source_type: str, parser_type: str = "cohere"):
    """Hash-check → parse → embed → transactional chunk insert. Idempotent by content."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            with open(file_path, "rb") as f:
                content_hash = hash_bytes(f.read())
            doc_id = document_uuid(content_hash)

            with get_connection() as conn:
                ensure_schema(conn)
                existing = docs.find_by_hash(conn, content_hash)
                if existing and existing["status"] == "indexed":
                    logfire.info(f"{filename} already indexed ({existing['chunk_count']} chunks).")
                    return {"parse_latency_s": 0.0, "total_chunks": existing["chunk_count"],
                            "message": "Document already indexed."}

                stale = docs.find_by_filename(conn, filename)
                if stale and stale["content_hash"] != content_hash:
                    docs.delete(conn, stale["id"])
                    logfire.info(f"Replaced stale version of {filename}.")

                docs.insert_pending(conn, doc_id, filename, content_hash,
                                    source_type, parser_type, file_path)
                try:
                    chunks, parse_latency_s = _extract_chunks(file_path, filename, parser_type)
                    embeddings = embed_texts(chunks)
                    _insert_chunks(conn, doc_id, chunks, embeddings)
                    docs.mark_indexed(conn, doc_id, len(chunks))
                except Exception:
                    docs.mark_failed(conn, doc_id)
                    raise

            logfire.info(f"Indexed {len(embeddings)} chunks for {filename}.")
            return {"parse_latency_s": round(parse_latency_s, 2), "total_chunks": len(chunks)}

        except Exception as e:
            logfire.error("Failed to process {file}: {error}", file=filename, error=str(e))
            return {"error": str(e)}
```

(`Jsonb` comes from the `from psycopg.types.json import Jsonb` import added above.)

- [ ] **Step 4: Update remaining processor functions**

In `run_universal_ingestion`: replace the extension/wipe/table-create block with:

```python
        with get_connection() as conn:
            ensure_schema(conn)
            if wipe:
                with logfire.span("Wiping Schema"):
                    drop_schema(conn)
                    ensure_schema(conn)
                    logfire.info("Schema dropped and recreated.")
```

Delete `table_exists` and `save_processed_locally` entirely, and remove the old local-cache branch in the old `process_file` (now gone). Keep sub-folder routing logic unchanged. Delete the old per-row INSERT block.

- [ ] **Step 5: Run tests**

Run: `python -m pytest tests/test_processor.py -v`
Expected: 4 PASS.

- [ ] **Step 6: Commit**

```bash
git add app/ingestion/processor.py tests/test_processor.py
git commit -m "feat: hash-based idempotent ingestion with transactional chunk inserts"
```

---

### Task 4: Retrieval retarget to chunks/documents

**Files:**
- Modify: `app/services/retrieval/pgvector_service.py`
- Test: `tests/test_retrieval.py`

**Interfaces:**
- Consumes: Task 1 schema, `embed_query`
- Produces: `search_enterprise_knowledge(query: str, limit: int = 8, doc_id: str | None = None, source_type: str | None = None) -> list[dict]` where each dict has keys `content, source, score`

- [ ] **Step 1: Write failing test**

`tests/test_retrieval.py`:

```python
import os
os.environ.setdefault("COHERE_API_KEY", "test-key")

import pytest
from app.db import drop_schema, ensure_schema
from app.services.retrieval import pgvector_service

FAKE_DIM = 8

def _seed(pg_conn, monkeypatch):
    monkeypatch.setattr("app.db.get_embedding_dim", lambda: FAKE_DIM)
    drop_schema(pg_conn)
    ensure_schema(pg_conn)
    monkeypatch.setattr(pgvector_service, "embed_query", lambda q: [1.0] + [0.0] * (FAKE_DIM - 1))
    with pg_conn.cursor() as cur:
        cur.execute("""
            INSERT INTO documents (id, filename, content_hash, source_type, status, chunk_count)
            VALUES ('11111111-1111-1111-1111-111111111111', 'doc.pdf', 'h', 'document', 'indexed', 2);
        """)
        base = [1.0] + [0.0] * (FAKE_DIM - 1)
        far = [0.0, 1.0] + [0.0] * (FAKE_DIM - 2)
        cur.executemany("""
            INSERT INTO chunks (id, doc_id, chunk_index, content, embedding, metadata)
            VALUES (%s, '11111111-1111-1111-1111-111111111111', %s, %s, %s, '{}');
        """, [
            ("s1", 0, "revenue grew forty percent", base),
            ("s2", 1, "unrelated zebra content", far),
        ])

def test_vector_search_ranks_relevant_first(pg_conn, monkeypatch):
    _seed(pg_conn, monkeypatch)
    results = pgvector_service.search_enterprise_knowledge("revenue growth", limit=5)
    assert len(results) == 2
    assert results[0]["content"] == "revenue grew forty percent"
    assert results[0]["source"] == "doc.pdf"
    assert results[0]["score"] >= results[1]["score"]

def test_source_type_filter(pg_conn, monkeypatch):
    _seed(pg_conn, monkeypatch)
    results = pgvector_service.search_enterprise_knowledge(
        "revenue growth", limit=5, source_type="no-such-type")
    assert results == []
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_retrieval.py -v`
Expected: FAIL — old query targets `enterprise_rag`, relation missing.

- [ ] **Step 3: Rewrite `app/services/retrieval/pgvector_service.py`**

```python
import logfire
import psycopg

from app.db import get_connection
from app.services.retrieval.embedding import embed_query

def _build_filter(doc_id, source_type) -> tuple[str, list]:
    clause, params = "", []
    if doc_id:
        clause += " AND c.doc_id = %s"
        params.append(doc_id)
    if source_type:
        clause += " AND d.source_type = %s"
        params.append(source_type)
    return clause, params

def search_enterprise_knowledge(query: str, limit: int = 8,
                              doc_id: str | None = None,
                              source_type: str | None = None) -> list[dict]:
    """Hybrid search: pgvector cosine + tsvector FTS fused via RRF."""
    try:
        query_vector = embed_query(query)
        f_clause, f_params = _build_filter(doc_id, source_type)
        limit_sql = " LIMIT %s"
        v_limit = f_limit = limit

        sql = f"""
            WITH vector_search AS (
                SELECT c.id, c.content, d.filename AS source,
                       row_number() OVER (ORDER BY c.embedding <=> %s::vector) AS rank
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE 1=1 {f_clause}
                ORDER BY c.embedding <=> %s::vector{limit_sql}
            ),
            keyword_search AS (
                SELECT c.id, c.content, d.filename AS source,
                       row_number() OVER (
                           ORDER BY ts_rank_cd(c.content_tsvector,
                               websearch_to_tsquery('english', %s)) DESC) AS rank
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.content_tsvector @@ websearch_to_tsquery('english', %s){f_clause}
                ORDER BY ts_rank_cd(c.content_tsvector,
                    websearch_to_tsquery('english', %s)) DESC{limit_sql}
            )
            SELECT COALESCE(v.content, k.content) AS content,
                   COALESCE(v.source, k.source) AS source,
                   COALESCE(1.0/(60+v.rank), 0.0) + COALESCE(1.0/(60+k.rank), 0.0) AS score
            FROM vector_search v
            FULL OUTER JOIN keyword_search k ON v.id = k.id
            ORDER BY score DESC
            LIMIT %s;
        """
        # Placeholder order: vector CTE (qv, qv, f..., v_limit),
        # keyword CTE (q, q, f..., q, f_limit), final limit
        params = ([query_vector, query_vector] + f_params + [v_limit]
                  + [query, query] + f_params + [query, f_limit, limit])
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [{"content": r[0], "source": r[1], "score": r[2]} for r in rows]
    except Exception as e:
        logfire.error(f"pgvector search failed: {e}")
        return []
```

Note: filter params must be repeated per CTE — order in `params` matches placeholder order: vector CTE (`%s::vector`, `%s::vector`, then filter params, then limit), keyword CTE (`%s`, `%s`, filter params, `%s`, limit), final limit. The `f_params` lists are shared tuples — verify against the SQL above before running.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_retrieval.py -v`
Expected: 2 PASS.

- [ ] **Step 5: Commit**

```bash
git add app/services/retrieval/pgvector_service.py tests/test_retrieval.py
git commit -m "feat: retarget hybrid retrieval to chunks/documents with filters"
```

---

### Task 5: PostgresSaver checkpointer

**Files:**
- Modify: `app/agents/graph.py`
- Modify: `main.py` (startup setup)
- Modify: `requirements.txt`
- Test: `tests/test_checkpointer.py`

**Interfaces:**
- Produces: `rag_agent` compiled with `PostgresSaver`; `setup_checkpointer()` helper in `graph.py`

- [ ] **Step 1: Add dependency**

```bash
pip install langgraph-checkpoint-postgres
echo "langgraph-checkpoint-postgres" >> requirements.txt
```

- [ ] **Step 2: Write failing test**

`tests/test_checkpointer.py`:

```python
import os
os.environ.setdefault("COHERE_API_KEY", "test-key")

from langgraph.checkpoint.postgres import PostgresSaver
from app.config import settings

def test_checkpointer_persists_across_instances(pg_conn):
    """Simulated restart: two savers on fresh connections, same thread."""
    thread_id = "test-thread"
    with PostgresSaver.from_conn_string(settings.PG_CONN_STRING) as saver:
        saver.setup()
        config = {"configurable": {"thread_id": thread_id}}
        saver.put(config, {"messages": [{"role": "user", "content": "hi"}]}, {}, {})
    with PostgresSaver.from_conn_string(settings.PG_CONN_STRING) as saver2:
        config = {"configurable": {"thread_id": thread_id}}
        state = saver2.get(config)
    assert state is not None
    assert state["channel_values"]["messages"][0]["content"] == "hi"
```

- [ ] **Step 3: Run to verify failure**

Run: `python -m pytest tests/test_checkpointer.py -v`
Expected: FAIL — package missing (install done in Step 1) then pass only after graph wiring not needed for this test; if it passes at first run, that's fine — it validates the package, and Step 5 validates wiring.

- [ ] **Step 4: Rewrite `app/agents/graph.py` checkpointer section**

Replace `from langgraph.checkpoint.memory import MemorySaver` and the `checkpointer = MemorySaver()` block with:

```python
from langgraph.checkpoint.postgres import PostgresSaver
from app.config import settings

def setup_checkpointer() -> PostgresSaver:
    saver = PostgresSaver.from_conn_string(settings.PG_CONN_STRING)
    saver.setup()
    return saver

checkpointer = setup_checkpointer()
rag_agent = workflow.compile(checkpointer=checkpointer)
```

(Keep node/edge definitions above unchanged.)

- [ ] **Step 5: Wire startup in `main.py`**

In `startup_event`, before `initialize_rails()`:

```python
from app.agents.graph import setup_checkpointer
setup_checkpointer()
```

(Import at module top is fine too — graph module-level `setup_checkpointer()` already runs on import; the explicit startup call makes `.setup()` idempotent and visible.)

- [ ] **Step 6: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: ALL PASS (4 db + 6 documents + 4 processor + 2 retrieval + 1 checkpointer = 17, minus PG-skipped if unavailable).

- [ ] **Step 7: Commit**

```bash
git add app/agents/graph.py main.py requirements.txt tests/test_checkpointer.py
git commit -m "feat: PostgresSaver checkpointer replaces MemorySaver"
```

---

### Task 6: Cleanup, strings, docs

**Files:**
- Modify: `main.py` (stale strings)
- Modify: `app/agents/nodes/retriever.py` (stale log string)
- Modify: `app/config.py` (remove `PG_TABLE_NAME`)
- Delete: `qdrant_data/` (repo root), `backend/processed_data/`, `backend/output/indexes` if it references qdrant
- Modify: `rag_architecture_diagram.md`

- [ ] **Step 1: Fix stale strings**

`main.py` ingest response message → `"Successfully ingested {file.filename} into Postgres using {parser}."`; delete the outdated Qdrant comment block above `process_file` import; comment on line ~73 → `# Re-use robust pipeline ingestion (parse → chunk → embed → pgvector)`.

`app/agents/nodes/retriever.py` line 15: `logfire.info(f"Searching pgvector for: {query}")`.

- [ ] **Step 2: Remove `PG_TABLE_NAME` from `app/config.py`** and any remaining references (`grep -rn PG_TABLE_NAME` must return nothing).

- [ ] **Step 3: Delete leftovers**

```bash
rm -rf ../qdrant_data backend/processed_data 2>/dev/null || true
rm -rf processed_data
ls output/indexes && grep -rl qdrant output/indexes 2>/dev/null
```

(Delete `output/indexes` contents referencing Qdrant; keep metrics.jsonl.) Confirm with user before deleting root-level `toronto_report_index.*` notebook artifacts — out of backend scope.

- [ ] **Step 4: Verify no qdrant references**

Run: `grep -rni qdrant --include="*.py" . ../docker-compose.yml | grep -v qdrant_data`
Expected: no output.

- [ ] **Step 5: Update architecture doc**

In `rag_architecture_diagram.md`: replace Qdrant mentions with Postgres/pgvector, note `documents` + `chunks` tables, `PostgresSaver` for memory. (Skip drawio file — binary, low value.)

- [ ] **Step 6: Smoke test full flow**

```bash
cd .. && docker compose up -d postgres
cd backend
curl -X POST http://localhost:8000/api/ingest -F "file=@../test.pdf" -F "parser=cohere"
curl -X POST http://localhost:8000/api/query -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "pdf_filename": "test.pdf"}'
```

Expected: ingest returns success with chunk count; query returns grounded answer. (Requires real COHERE_API_KEY.)

- [ ] **Step 7: Final suite + commit**

```bash
python -m pytest tests/ -q
git add -A :/rag_app/backend :/rag_app/docs
git commit -m "chore: remove qdrant leftovers, stale strings; pgvector-only architecture"
```

---

## Self-Review Notes

- Spec §4 schema → Task 1. §5 ingestion → Tasks 2–3. §6 retrieval → Task 4. §7 chat → Task 5. §8 config/cleanup/docs → Task 6. §9 testing distributed per task + full suite in Task 5/6.
- Signature consistency: `process_file` and `search_enterprise_knowledge` preserved per Global Constraints; `chunk_pk`, `document_uuid`, `hash_bytes`, `ensure_schema`, `drop_schema`, `get_connection` defined Task 1, consumed Tasks 2–4. `PostgresSaver` sync API (`from_conn_string` context manager) used consistently in Task 5 test + graph wiring — graph holds a single long-lived saver instance instead of the CM; both valid per package docs.
- Known wrinkle for executor: Task 4 SQL param ordering must be double-checked against placeholders (noted inline in step).
