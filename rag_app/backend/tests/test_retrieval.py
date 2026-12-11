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
