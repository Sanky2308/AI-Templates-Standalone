import hashlib
import uuid

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings
from app.services.retrieval.embedding import get_embedding_dim

DOC_TABLE = "documents"
CHUNK_TABLE = "chunks"
FEEDBACK_TABLE = "feedback"

def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(settings.PG_CONN_STRING, autocommit=True)
    try:
        register_vector(conn)
    except (psycopg.errors.UndefinedObject, psycopg.ProgrammingError) as exc:
        # A brand-new database does not have the vector type until
        # ensure_schema() creates the pgvector extension.
        if "vector type not found" not in str(exc).lower():
            conn.close()
            raise
    return conn

def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def document_uuid(content_hash: str, parser: str = "") -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"rag:document:{content_hash}:{parser}")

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
        # Register the adapter after creating the extension. This is required
        # on the first connection to a freshly initialized database.
        register_vector(conn)
        if table_exists(conn, DOC_TABLE) and table_exists(conn, CHUNK_TABLE):
            # Schema already exists — ensure feedback table too (added later)
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {FEEDBACK_TABLE} (
                    id SERIAL PRIMARY KEY,
                    session_id TEXT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    rating INT NOT NULL CHECK (rating IN (0, 1)),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
            """)
            return
        cur.execute(f"""
            CREATE TABLE {DOC_TABLE} (
                id UUID PRIMARY KEY,
                filename TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                source_type TEXT NOT NULL,
                parser TEXT NOT NULL DEFAULT 'cohere',
                status TEXT NOT NULL DEFAULT 'pending',
                chunk_count INT NOT NULL DEFAULT 0,
                parse_time_s FLOAT,
                configuration JSONB,
                file_path TEXT,
                ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                CONSTRAINT documents_content_hash_parser_key UNIQUE (content_hash, parser)
            );
            CREATE TABLE {CHUNK_TABLE} (
                id TEXT PRIMARY KEY,
                doc_id UUID NOT NULL REFERENCES {DOC_TABLE}(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({dim}),
                metadata JSONB NOT NULL DEFAULT '{{}}',
                content_tsvector tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', content || ' ' || COALESCE(metadata->>'table_html', ''))
                ) STORED
            );
            CREATE INDEX chunks_embedding_hnsw ON {CHUNK_TABLE} USING hnsw (embedding vector_cosine_ops);
            CREATE INDEX chunks_tsvector_gin ON {CHUNK_TABLE} USING gin (content_tsvector);
            CREATE INDEX chunks_doc_id_idx ON {CHUNK_TABLE} (doc_id);
            CREATE TABLE {FEEDBACK_TABLE} (
                id SERIAL PRIMARY KEY,
                session_id TEXT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                rating INT NOT NULL CHECK (rating IN (0, 1)),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
        """)


def drop_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {CHUNK_TABLE};")
        cur.execute(f"DROP TABLE IF EXISTS {DOC_TABLE};")
