"""
Centralised Cohere client — single TCP connection pool shared across the app.
Every module that needs a Cohere client imports `get_client()` from here.
"""
import os

import cohere
from app.config import settings

_client: cohere.ClientV2 | None = None


def get_client() -> cohere.ClientV2:
    """Return the shared Cohere ClientV2 singleton."""
    global _client
    if _client is None:
        _client = cohere.ClientV2(
            api_key=settings.COHERE_API_KEY,
            timeout=float(os.getenv("COHERE_REQUEST_TIMEOUT_S", "600")),
        )
    return _client
