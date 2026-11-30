"""Hybrid retrieval: BM25 keyword search (+ optional embeddings) fused with reciprocal rank."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from rapidfuzz import fuzz, process

from app.catalog.repository import Catalog

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("""
a an and any are best can do does for from good have i in is it me my need of on or show some
something that the to under want what which with you your over than more less looking get buy
tool tools product products bosch please volt volts inch inches into
""".split())
_RRF_K = 60


class EmbeddingIndex(Protocol):
    """Semantic retriever. Implementations must fail soft (return [] on errors)."""

    def search(self, query: str, limit: int) -> list[tuple[str, float]]: ...


@dataclass
class QueryAnalysis:
    terms: list[str]
    corrections: dict[str, str] = field(default_factory=dict)


class Retriever:
    def __init__(self, catalog: Catalog, embeddings: EmbeddingIndex | None = None):
        self.catalog = catalog
        self.embeddings = embeddings
        self._vocab = sorted(catalog.vocabulary)

    def analyse(self, query: str) -> QueryAnalysis:
        """Tokenise, drop stopwords, and correct typos against the catalog vocabulary
        ('dremmel rotery' -> 'dremel rotary')."""
        analysis = QueryAnalysis(terms=[])
        for token in _TOKEN.findall(query.lower()):
            # Bare numbers ("18 volt", "under 100") belong in structured filters, not BM25.
            if token in _STOPWORDS or len(token) < 2 or token.isdigit():
                continue
            if token.isalpha() and len(token) > 3 and token not in self.catalog.vocabulary:
                match = process.extractOne(token, self._vocab, scorer=fuzz.ratio, score_cutoff=80)
                if match:
                    analysis.corrections[token] = match[0]
                    token = match[0]
            analysis.terms.append(token)
        return analysis

    def search(self, query: str, limit: int = 200) -> tuple[dict[str, float], QueryAnalysis]:
        """Return {sku: fused relevance score} and the query analysis."""
        analysis = self.analyse(query)
        rankings = [self.catalog.keyword_search(analysis.terms, limit)]
        if self.embeddings is not None:
            rankings.append(self.embeddings.search(query, limit))
        # An embedding index older than the catalog can name products that no longer exist.
        fused = reciprocal_rank_fusion(rankings)
        return {sku: score for sku, score in fused.items() if sku in self.catalog.by_sku}, analysis


def reciprocal_rank_fusion(rankings: list[list[tuple[str, float]]]) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for position, (sku, _score) in enumerate(ranking):
            fused[sku] = fused.get(sku, 0.0) + 1.0 / (_RRF_K + position + 1)
    return fused
