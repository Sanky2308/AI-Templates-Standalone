"""
Semantic Retrieval Cache
========================
Caches retrieval results for semantically similar queries using cosine similarity.
Avoids redundant pgvector + Cohere Embed calls for repeated/paraphrased questions.

Key design choices (per Chapter 4 guidance):
  - In-memory (no Redis needed at current scale).
  - LRU eviction when max_entries is exceeded.
  - Cosine similarity threshold (default 0.85) gates cache hits.
  - Full cache clear on document ingestion (simple, safe invalidation strategy).
"""
import time
import threading
from collections import OrderedDict
from typing import Optional

import numpy as np
import logfire


class SemanticRetrievalCache:
    """
    Thread-safe, in-memory semantic cache for retrieval results.
    Stores (query_embedding, query_text, results, timestamp) tuples.
    Hits are returned when cosine similarity to a stored query exceeds `threshold`.
    LRU eviction ensures memory stays bounded by `max_entries`.
    """

    def __init__(self, threshold: float = 0.85, max_entries: int = 256):
        self._threshold = threshold
        self._max_entries = max_entries
        # OrderedDict preserves insertion order — newest at the end, evict from front
        self._store: OrderedDict[int, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # ── Core API ─────────────────────────────────────────────────────────────

    def get(self, query_embedding: list[float]) -> Optional[list[dict]]:
        """
        Look up retrieval results for a semantically similar past query.
        Returns cached results if similarity ≥ threshold, else None.
        """
        q_vec = np.array(query_embedding, dtype=np.float32)
        norm_q = np.linalg.norm(q_vec)
        if norm_q == 0:
            return None

        with self._lock:
            best_sim = 0.0
            best_key = None

            for key, entry in self._store.items():
                c_vec = entry["embedding"]
                sim = float(np.dot(q_vec, c_vec) / (norm_q * entry["norm"]))
                if sim > best_sim:
                    best_sim = sim
                    best_key = key

            if best_key is not None and best_sim >= self._threshold:
                # Move to end (most recently used)
                self._store.move_to_end(best_key)
                self._hits += 1
                logfire.info(
                    f"🟢 [Cache] HIT — similarity={best_sim:.3f} "
                    f"matched: \"{self._store[best_key]['query_text'][:60]}\" "
                    f"| hits={self._hits} misses={self._misses}"
                )
                return self._store[best_key]["results"]

            self._misses += 1
            logfire.info(
                f"🔴 [Cache] MISS — best_sim={best_sim:.3f} "
                f"| hits={self._hits} misses={self._misses}"
            )
            return None

    def put(
        self,
        query_embedding: list[float],
        query_text: str,
        results: list[dict],
    ) -> None:
        """Store retrieval results for this query embedding."""
        vec = np.array(query_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm == 0:
            return

        key = id(vec)  # unique object id as dict key

        with self._lock:
            # Evict oldest entry (front of OrderedDict) if at capacity
            if len(self._store) >= self._max_entries:
                evicted_key, evicted = self._store.popitem(last=False)
                logfire.info(
                    f"♻️ [Cache] Evicted LRU entry: \"{evicted['query_text'][:40]}\""
                )

            self._store[key] = {
                "embedding": vec,
                "norm": norm,
                "query_text": query_text,
                "results": results,
                "stored_at": time.time(),
            }
            self._store.move_to_end(key)

    def clear(self) -> None:
        """Clear all cache entries. Called after document ingestion."""
        with self._lock:
            count = len(self._store)
            self._store.clear()
            logfire.info(f"🗑️ [Cache] Cleared {count} entries after document ingestion.")

    # ── Stats ─────────────────────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "entries": len(self._store),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total else 0.0,
            "threshold": self._threshold,
            "max_entries": self._max_entries,
        }


# Module-level singleton — shared across the entire app process
retrieval_cache = SemanticRetrievalCache(threshold=0.85, max_entries=256)
