import os
import sys
import time
import uuid
import logfire
import psycopg
import json
from psycopg.types.json import Jsonb

from app.db import (
    get_connection, ensure_schema, drop_schema, hash_bytes,
    document_uuid, chunk_pk,
)
from app.config import settings
from app.ingestion import documents as docs
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_blocks
from app.ingestion.chunking.cleaner import clean_blocks



PROCESSED_DATA_DIR = "processed_data"
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

def _extract_chunks(file_path: str, filename: str, parser_type: str, force: bool = False) -> tuple[list[dict], float]:
    """Parse + clean + chunk; returns (chunk_dicts, parse_latency_s). Raises on unsupported type."""
    ext = filename.lower().rsplit(".", 1)[-1]
    start = time.perf_counter()
    if ext == "pdf":
        from app.extraction.blocks import load_or_parse_blocks

        blocks, _parse_time, _cache_hit = load_or_parse_blocks(
            file_path, parser_type, force=force
        )
                
        # Clean the blocks
        blocks, qa_report = clean_blocks(blocks, file_path)
    elif ext in ("html", "htm"):
        from app.ingestion.loaders.html import parse_html
        blocks = [{"type": "text", "content": parse_html(file_path)}]
    elif ext == "txt":
        blocks = [{"type": "text", "content": parse_text(file_path)}]
    elif ext in ("docx", "pptx"):
        from app.ingestion.loaders.office import parse_office
        blocks = [{"type": "text", "content": parse_office(file_path)}]
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    latency = time.perf_counter() - start
    
    if not blocks:
        raise ValueError("No text extracted")
        
    chunks = chunk_blocks(blocks)
    if not chunks:
        raise ValueError("No chunks generated")
    return chunks, latency

def _insert_chunks(conn: psycopg.Connection, doc_id: uuid.UUID, content_hash: str,
                   chunks: list[dict], embeddings: list[list[float]]) -> None:
    rows = []
    for i, (chunk_data, vec) in enumerate(zip(chunks, embeddings)):
        metadata = chunk_data.get("metadata", {})
        metadata["chunk_index"] = i
        metadata["content_hash"] = content_hash
        rows.append((
            chunk_pk(doc_id, i), doc_id, i, chunk_data["content"], vec, Jsonb(metadata)
        ))
        
    with conn.cursor() as cur:
        cur.executemany("""
            INSERT INTO chunks (id, doc_id, chunk_index, content, embedding, metadata)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata;
        """, rows)

def process_file(file_path: str, filename: str, source_type: str, parser_type: str = "cohere", force: bool = False):
    """Hash-check → parse → embed → transactional chunk insert. Idempotent by content."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            with open(file_path, "rb") as f:
                content_hash = hash_bytes(f.read())
            doc_id = document_uuid(content_hash, parser_type)

            with get_connection() as conn:
                ensure_schema(conn)
                existing = docs.find_by_hash(conn, content_hash, parser=parser_type)
                if existing:
                    if existing["status"] == "indexed" and not force:
                        logfire.info(f"{filename} ({parser_type}) already indexed ({existing['chunk_count']} chunks).")
                        return {"parse_latency_s": 0.0, "total_chunks": existing["chunk_count"],
                                "message": "Document already indexed."}
                    else:
                        # Document exists but is failed or pending, or force is True. Delete to restart.
                        docs.delete(conn, existing["id"])
                        logfire.info(f"Deleted existing ingestion for {filename} ({parser_type}) to retry.")

                stale = docs.find_by_filename(conn, filename, parser=parser_type)
                if stale and stale["content_hash"] != content_hash:
                    docs.delete(conn, stale["id"])
                    logfire.info(f"Replaced stale version of {filename} ({parser_type}).")

                # Hygiene: don't leak absolute path to DB. Use a safe URI.
                safe_file_uri = f"rag://{filename}"
                docs.insert_pending(conn, doc_id, filename, content_hash,
                                    source_type, parser_type, safe_file_uri)
                try:
                    chunks, parse_latency_s = _extract_chunks(file_path, filename, parser_type, force=force)
                    
                    chunks_cache_path = os.path.join(PROCESSED_DATA_DIR, f"{content_hash}_{parser_type}_chunks.json")
                    logfire.info(f"Saving chunks to {chunks_cache_path}")
                    with open(chunks_cache_path, "w", encoding="utf-8") as f:
                        json.dump(chunks, f, indent=2, ensure_ascii=False)
                        
                    # Embed using just the text content
                    embeddings = embed_texts([c["content"] for c in chunks])
                    _insert_chunks(conn, doc_id, content_hash, chunks, embeddings)
                    config = {
                        "chunking_strategy": "RecursiveCharacterTextSplitter",
                        "chunk_size": 800,
                        "chunk_overlap": 200,
                        "embedding_model": settings.COHERE_EMBED_MODEL,
                        "parser": parser_type
                    }
                    docs.mark_indexed(conn, doc_id, len(chunks), parse_time_s=parse_latency_s, configuration=config)
                except Exception:
                    docs.mark_failed(conn, doc_id)
                    raise

            logfire.info(f"Indexed {len(embeddings)} chunks for {filename}.")
            return {"parse_latency_s": round(parse_latency_s, 2), "total_chunks": len(chunks)}

        except Exception as e:
            logfire.error("Failed to process {file}: {error}", file=filename, error=str(e))
            raise


def process_directory(dir_path: str, source_type: str, force: bool = False):
    """Process every file in a directory."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type, force=force)


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False, force: bool = False):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to drop and recreate the schema before ingestion.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):

        with get_connection() as conn:
            ensure_schema(conn)
            if wipe:
                with logfire.span("Wiping Schema"):
                    drop_schema(conn)
                    ensure_schema(conn)
                    logfire.info("Schema dropped and recreated.")

        # Route to sub-folders or treat the whole dir as one source
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type, force=force)
        else:
            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type, force=force)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    force_requested = "--force" in sys.argv
    clean_args = [a for a in sys.argv if a not in ("--wipe", "--force")]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested, force=force_requested)
    logfire.info("Ingestion job completed.")
