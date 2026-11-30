"""Optional semantic index (OpenAI embeddings, brute-force cosine in numpy).

Build once (≈$0.01 for the whole catalog):   python -m app.catalog.embeddings
Vectors are cached in data/embeddings.npy, keyed by a content hash, so unchanged rows are
never re-embedded. At query time the index fails soft: any error or timeout returns [] and
search continues with BM25 only.
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache

import numpy as np
import openai

from app.catalog.models import Product
from app.catalog.repository import Catalog
from app.config import DATA_DIR, Settings, get_settings

log = logging.getLogger(__name__)

VECTORS_PATH = DATA_DIR / "embeddings.npy"
META_PATH = DATA_DIR / "embeddings.json"
_QUERY_TIMEOUT_S = 2.0
_BATCH = 256


def embedding_text(p: Product) -> str:
    parts = [p.product_name, p.product_type, p.subcategory, p.category, p.short_description,
             "; ".join(p.key_features), "Works with: " + ", ".join(p.compatible_with) if p.compatible_with else ""]
    return ". ".join(part for part in parts if part)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class OpenAIEmbeddingIndex:
    def __init__(self, client: openai.OpenAI, model: str, skus: list[str], vectors: np.ndarray):
        self.client = client
        self.model = model
        self.skus = skus
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self._embed_query = lru_cache(maxsize=512)(self._embed_query_uncached)

    @classmethod
    def load(cls, settings: Settings) -> OpenAIEmbeddingIndex:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        client = openai.OpenAI(api_key=settings.llm.api_key, base_url=settings.llm.base_url, max_retries=0)
        return cls(client, meta["model"], meta["skus"], np.load(VECTORS_PATH))

    def _embed_query_uncached(self, query: str) -> tuple[float, ...]:
        response = self.client.embeddings.create(model=self.model, input=query, timeout=_QUERY_TIMEOUT_S)
        return tuple(response.data[0].embedding)

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        try:
            vector = np.asarray(self._embed_query(query), dtype=np.float32)
        except Exception as exc:  # fail soft: BM25 still works
            log.warning("Query embedding failed (%s); BM25 only", type(exc).__name__)
            return []
        scores = self.vectors @ (vector / np.linalg.norm(vector))
        top = np.argsort(-scores)[:limit]
        return [(self.skus[i], float(scores[i])) for i in top]


def build(settings: Settings) -> None:
    catalog = Catalog.load(settings.db_path)
    client = openai.OpenAI(api_key=settings.llm.api_key, base_url=settings.llm.base_url)
    texts = {p.sku: embedding_text(p) for p in catalog.products}

    cached: dict[str, list[float]] = {}
    if META_PATH.exists() and VECTORS_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        if meta.get("model") == settings.embedding_model:
            old = np.load(VECTORS_PATH)
            cached = {h: old[i].tolist() for i, h in enumerate(meta["hashes"])}

    skus = list(texts)
    hashes = [_hash(texts[s]) for s in skus]
    missing = [(s, h) for s, h in zip(skus, hashes) if h not in cached]
    for start in range(0, len(missing), _BATCH):
        batch = missing[start:start + _BATCH]
        response = client.embeddings.create(model=settings.embedding_model, input=[texts[s] for s, _ in batch])
        for (_, h), item in zip(batch, response.data):
            cached[h] = item.embedding
        log.info("Embedded %d/%d new rows", min(start + _BATCH, len(missing)), len(missing))

    np.save(VECTORS_PATH, np.asarray([cached[h] for h in hashes], dtype=np.float32))
    META_PATH.write_text(json.dumps({"model": settings.embedding_model, "skus": skus, "hashes": hashes}),
                         encoding="utf-8")
    log.info("Embedding index: %d rows (%d newly embedded) -> %s", len(skus), len(missing), VECTORS_PATH)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build(get_settings())
