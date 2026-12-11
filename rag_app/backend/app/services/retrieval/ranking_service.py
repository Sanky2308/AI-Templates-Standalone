import time
import logfire
from app.config import settings
from app.services.llm import get_client
from langfuse import observe


def _retry_rerank(client, model, query, documents, top_n, max_retries=5):
    for attempt in range(max_retries):
        try:
            return client.rerank(
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
            )
        except Exception as e:
            if "429" in str(e) or "TooManyRequests" in type(e).__name__:
                wait = 2 ** attempt
                logfire.warning(f"Reranker rate-limited; retry in {wait}s ({attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Reranker failed after {max_retries} retries")


@observe(as_type="generation")
def rerank_documents(query: str, documents: list[dict], top_n: int = 5) -> list[dict]:
    """
    Re-score documents against the query using Cohere Rerank.
    Raises on failure — no silent fallbacks.
    """
    if not documents:
        return []

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to Cohere Rerank...")

    client = get_client()
    
    texts = [doc["content"] for doc in documents]

    response = _retry_rerank(
        client=client,
        model=settings.COHERE_RERANK_MODEL,
        query=query,
        documents=texts,
        top_n=top_n,
    )

    reranked_docs = [documents[res.index] for res in response.results]

    duration = time.time() - start_time
    top_score = response.results[0].relevance_score if response.results else "N/A"
    logfire.info(f"✅ [Reranker] Done in {duration:.2f}s. Top semantic score: {top_score}")

    return reranked_docs
