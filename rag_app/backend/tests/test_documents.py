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
