import uuid
import psycopg

TABLE = "documents"

_COLS = "id, filename, content_hash, source_type, parser, status, chunk_count, parse_time_s, configuration"

def _row_to_dict(row) -> dict | None:
    if row is None:
        return None
    keys = _COLS.split(", ")
    return dict(zip(keys, row))

def find_by_hash(conn: psycopg.Connection, content_hash: str, parser: str | None = None) -> dict | None:
    with conn.cursor() as cur:
        if parser:
            cur.execute(f"SELECT {_COLS} FROM {TABLE} WHERE content_hash = %s AND parser = %s;", (content_hash, parser))
        else:
            cur.execute(f"SELECT {_COLS} FROM {TABLE} WHERE content_hash = %s;", (content_hash,))
        return _row_to_dict(cur.fetchone())

def find_by_filename(conn: psycopg.Connection, filename: str, parser: str | None = None) -> dict | None:
    with conn.cursor() as cur:
        if parser:
            cur.execute(f"SELECT {_COLS} FROM {TABLE} WHERE filename = %s AND parser = %s;", (filename, parser))
        else:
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

def mark_indexed(conn: psycopg.Connection, doc_id: uuid.UUID, chunk_count: int, parse_time_s: float = None, configuration: dict = None) -> None:
    import json
    config_json = json.dumps(configuration) if configuration else None
    with conn.cursor() as cur:
        cur.execute(f"UPDATE {TABLE} SET status='indexed', chunk_count=%s, parse_time_s=%s, configuration=%s WHERE id=%s;",
                    (chunk_count, parse_time_s, config_json, doc_id))

def mark_failed(conn: psycopg.Connection, doc_id: uuid.UUID) -> None:
    with conn.cursor() as cur:
        cur.execute(f"UPDATE {TABLE} SET status='failed' WHERE id=%s;", (doc_id,))

def delete(conn: psycopg.Connection, doc_id: uuid.UUID) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE} WHERE id = %s;", (doc_id,))
