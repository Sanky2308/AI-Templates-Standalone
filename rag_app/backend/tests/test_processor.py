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
