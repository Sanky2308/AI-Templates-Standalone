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
