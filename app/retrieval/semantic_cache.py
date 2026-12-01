import hashlib
import json
import os
import time
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import redis
except ImportError:  # pragma: no cover
    redis = None  # type: ignore[assignment]

CACHE_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class SemanticCache:
    """Cosine-similarity semantic cache with Redis backend and in-memory fallback."""

    def __init__(
        self,
        similarity_threshold: float = 0.93,
        ttl_seconds: int = 3600,
        redis_url: str | None = None,
        namespace: str = "finops:semcache",
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.namespace = namespace
        self._embedder: SentenceTransformer | None = None
        self._memory_store: dict[str, dict[str, Any]] = {}
        self._redis: Any = None
        self.backend = "memory"

        target_url = redis_url or os.getenv("REDIS_URL")
        if target_url and redis is not None:
            try:
                client = redis.Redis.from_url(target_url, decode_responses=True)
                client.ping()
                self._redis = client
                self.backend = "redis"
            except Exception:
                self._redis = None
                self.backend = "memory"

    def _encode(self, text: str) -> list[float]:
        if self._embedder is None:
            self._embedder = SentenceTransformer(CACHE_EMBEDDING_MODEL)
        vec = self._embedder.encode(text, normalize_embeddings=True)
        return [float(x) for x in vec]

    def _load_entries(self) -> dict[str, dict[str, Any]]:
        if self._redis is not None:
            raw = self._redis.hgetall(self.namespace)
            return {k: json.loads(v) for k, v in raw.items()}
        return self._memory_store

    def get(self, query: str) -> tuple[dict[str, Any], float] | None:
        """Return (cached_payload, similarity_score) if a semantically matching query exists."""
        entries = self._load_entries()
        if not entries:
            return None

        now = time.time()
        query_vec = np.asarray(self._encode(query), dtype=np.float32)
        best_payload: dict[str, Any] | None = None
        best_sim = -1.0

        for key, entry in list(entries.items()):
            if entry.get("expires_at", 0) < now:
                self._delete_key(key)
                continue
            cached_vec = np.asarray(entry["vector"], dtype=np.float32)
            sim = float(np.dot(query_vec, cached_vec))
            if sim > best_sim:
                best_sim = sim
                best_payload = entry["payload"]

        if best_payload is not None and best_sim >= self.similarity_threshold:
            return best_payload, round(best_sim, 4)
        return None

    def set(self, query: str, payload: dict[str, Any]) -> None:
        key = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:16]
        entry = {
            "query": query,
            "vector": self._encode(query),
            "payload": payload,
            "expires_at": time.time() + self.ttl_seconds,
        }
        if self._redis is not None:
            self._redis.hset(self.namespace, key, json.dumps(entry))
        else:
            self._memory_store[key] = entry

    def _delete_key(self, key: str) -> None:
        if self._redis is not None:
            self._redis.hdel(self.namespace, key)
        else:
            self._memory_store.pop(key, None)

    def clear(self) -> None:
        if self._redis is not None:
            self._redis.delete(self.namespace)
        self._memory_store.clear()