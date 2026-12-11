import logfire
import psycopg

from app.db import get_connection
from app.services.retrieval.embedding import embed_query
from app.services.retrieval.cache import retrieval_cache
from langfuse import observe

import json

def _build_filter(doc_id, source_type, parser, filename, metadata_filter) -> tuple[str, list]:
    clause, params = "", []
    if doc_id:
        clause += " AND c.doc_id = %s"
        params.append(doc_id)
    if source_type:
        clause += " AND d.source_type = %s"
        params.append(source_type)
    if parser:
        clause += " AND d.parser = %s"
        params.append(parser)
    if filename:
        clause += " AND d.filename = %s"
        params.append(filename)
    if metadata_filter:
        clause += " AND c.metadata @> %s::jsonb"
        params.append(json.dumps(metadata_filter))
    return clause, params

@observe(as_type="generation")
def search_enterprise_knowledge(query: str, limit: int = 8,
                              doc_id: str | None = None,
                              source_type: str | None = None,
                              parser: str | None = None,
                              filename: str | None = None,
                              metadata_filter: dict | None = None) -> list[dict]:
    """Hybrid search: pgvector cosine + tsvector FTS fused via RRF.
    
    Checks the semantic retrieval cache first. Bypasses pgvector entirely
    on a cache hit (cosine similarity ≥ 0.85 to a previous query).
    Cache is only used when no per-document/parser filters are applied,
    since filters make results non-generalizable across queries.
    """
    try:
        query_vector = embed_query(query)

        # ── Semantic cache check (skip when filters are active) ───────────────
        # Filtered queries are too specific to be safely reused across calls
        no_filters = not any([doc_id, source_type, parser, filename, metadata_filter])
        if no_filters:
            cached = retrieval_cache.get(query_vector)
            if cached is not None:
                return cached

        f_clause, f_params = _build_filter(doc_id, source_type, parser, filename, metadata_filter)
        limit_sql = " LIMIT %s"
        v_limit = f_limit = limit

        sql = f"""
            WITH vector_search AS (
                SELECT c.id, c.content, c.metadata->>'table_html' AS table_html, d.filename AS source,
                       row_number() OVER (ORDER BY c.embedding <=> %s::vector) AS rank
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE 1=1 {f_clause}
                ORDER BY c.embedding <=> %s::vector{limit_sql}
            ),
            keyword_search AS (
                SELECT c.id, c.content, c.metadata->>'table_html' AS table_html, d.filename AS source,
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
                   COALESCE(1.0/(60+v.rank), 0.0) + COALESCE(1.0/(60+k.rank), 0.0) AS score,
                   COALESCE(v.table_html, k.table_html) AS table_html
            FROM vector_search v
            FULL OUTER JOIN keyword_search k ON v.id = k.id
            ORDER BY score DESC
            LIMIT %s;
        """
        params = (
            [query_vector] + f_params + [query_vector, v_limit]
            + [query, query] + f_params + [query, f_limit, limit]
        )
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
                
        results = []
        for r in rows:
            text = r[0]
            table_html = r[3]
            if table_html:
                text = f"{text}\n\n--- Full Table HTML ---\n{table_html}"
            results.append({"content": text, "source": r[1], "score": r[2]})

        # ── Store in cache (only for unfiltered queries) ───────────────────────
        if no_filters:
            retrieval_cache.put(query_vector, query, results)

        return results
    except Exception as e:
        logfire.error(f"pgvector search failed: {e}")
        return []

