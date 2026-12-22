"""Semantic cache: reuse an estimate when a new description means the same.

Lookups are limited to a bucket of everything that must match exactly (prompt,
model and reference projects); inside it, descriptions are compared by the cosine
similarity of their embeddings. Needs Redis with the search module (Redis Stack).
It is an optimisation: any failure is logged and treated as a miss.
"""

import hashlib
import json
from collections.abc import Callable

import numpy as np
import structlog
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag

from app.config import settings
from app.guardrails.input import openai_client

logger = structlog.get_logger()

EMBEDDING_DIMS = 1536  # text-embedding-3-small
SCHEMA = {
    "index": {"name": "estimations", "prefix": "estimation:semantic", "storage_type": "hash"},
    "fields": [
        {"name": "bucket", "type": "tag"},
        {"name": "response", "type": "text"},
        {"name": "embedding", "type": "vector", "attrs": {
            "dims": EMBEDDING_DIMS, "algorithm": "flat", "distance_metric": "cosine", "datatype": "float32",
        }},
    ],
}


def bucket_for(prompt_version: str, model: str, system_prompt: str, references: list | None) -> str:
    """The system prompt carries type, detail, format and examples, so editing a
    template moves to new buckets and old entries just expire."""
    raw = json.dumps([prompt_version, model, system_prompt, references], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class SemanticCache:
    def __init__(
        self, index, embed: Callable[[str], list[float]], threshold: float, ttl: int, log_only: bool
    ):
        self.index = index
        self._embed = embed
        self.threshold = threshold
        self.ttl = ttl
        self.log_only = log_only

    def embed(self, text: str) -> bytes | None:
        """One embedding per request, used both to look up and to store."""
        try:
            return np.array(self._embed(text), dtype=np.float32).tobytes()
        except Exception as exc:
            logger.warning("semantic_cache_error", step="embed", error_type=type(exc).__name__)
            return None

    def lookup(self, bucket: str, vector: bytes) -> dict | None:
        query = VectorQuery(
            vector=vector,
            vector_field_name="embedding",
            return_fields=["response"],
            filter_expression=Tag("bucket") == bucket,
            num_results=1,
        )
        try:
            found = self.index.query(query)
        except Exception as exc:
            logger.warning("semantic_cache_error", step="lookup", error_type=type(exc).__name__)
            return None
        if not found:
            logger.info("semantic_cache_lookup", hit=False, similarity=None)
            return None
        similarity = 1.0 - float(found[0]["vector_distance"])  # redisvl returns cosine distance
        hit = similarity >= self.threshold
        logger.info(
            "semantic_cache_lookup",
            hit=hit,
            similarity=round(similarity, 4),
            threshold=self.threshold,
            log_only=self.log_only,
        )
        if not hit or self.log_only:
            return None
        return json.loads(found[0]["response"])

    def store(self, bucket: str, vector: bytes, response: dict) -> None:
        entry = {"bucket": bucket, "response": json.dumps(response), "embedding": vector}
        try:
            self.index.load([entry], ttl=self.ttl)
        except Exception as exc:
            logger.warning("semantic_cache_error", step="store", error_type=type(exc).__name__)


_cache: SemanticCache | None = None


def get_semantic_cache() -> SemanticCache | None:
    """The configured cache, or None. A failed setup is tried again next time."""
    global _cache
    client = openai_client()
    if not (settings.semantic_cache_enabled and settings.redis_url and client):
        return None
    if _cache is None:
        try:
            index = SearchIndex.from_dict(
                SCHEMA,
                redis_url=settings.redis_url,
                connection_kwargs={"socket_connect_timeout": 1, "socket_timeout": 2},
            )
            index.create(overwrite=False)
        except Exception as exc:
            logger.warning("semantic_cache_unavailable", error_type=type(exc).__name__, error_msg=str(exc)[:200])
            return None

        def embed(text: str) -> list[float]:
            return client.embeddings.create(model=settings.embedding_model, input=text).data[0].embedding

        _cache = SemanticCache(
            index, embed,
            threshold=settings.semantic_cache_threshold,
            ttl=settings.cache_ttl_seconds,
            log_only=settings.semantic_cache_log_only,
        )
    return _cache
