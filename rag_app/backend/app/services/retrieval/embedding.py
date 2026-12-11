import time
import logfire
from app.config import settings
from app.services.llm import get_client

BATCH_SIZE = 96
_COHERE_DIM = 1536


def get_embedding_dim() -> int:
    """Return the vector dimension for the active model."""
    return _COHERE_DIM


def _embed_batch(batch: list[str], input_type: str) -> list[list[float]]:
    for attempt in range(4):
        try:
            response = get_client().embed(
                texts=batch,
                model=settings.COHERE_EMBED_MODEL,
                input_type=input_type,
                embedding_types=["float"],
            )
            return response.embeddings.float
        except Exception as e:
            err = str(e).lower()
            is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
            if is_rate_limit and attempt < 3:
                wait = 60  # Trial key limits reset every minute
                logfire.warning(
                    f"Cohere rate limit hit — retrying in {wait}s "
                    f"(attempt {attempt + 1}/4)."
                )
                time.sleep(wait)
            else:
                logfire.error("Cohere embedding failed: {error}", error=str(e))
                raise
    raise RuntimeError("Cohere rate limit persisted after 4 attempts.")


def embed_query(query: str) -> list[float]:
    return _embed_batch([query], input_type="search_query")[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model="cohere", start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch, input_type="search_document"))
    return all_embeddings
