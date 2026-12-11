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

def test_ensure_schema_idempotent(pg_conn):
    from app.db import table_exists
    ensure_schema(pg_conn)  # second call, fixture already called once
    assert table_exists(pg_conn, "documents")
    assert table_exists(pg_conn, "chunks")
