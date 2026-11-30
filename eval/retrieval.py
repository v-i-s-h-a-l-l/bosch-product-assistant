"""Retrieval evaluation (no LLM): `python -m eval.retrieval [--hybrid]`.

Recall@5 / MRR at kit-family level for needs-based queries. Decides whether embeddings earn
their place: run once with BM25 only, once with --hybrid (needs embeddings built + API key).
"""

from __future__ import annotations

import argparse

from app.catalog.repository import Catalog
from app.catalog.search import Retriever
from app.config import get_settings

# query -> product types that count as relevant
CASES: list[tuple[str, set[str]]] = [
    ("cut ceramic tile", {"Jigsaw Blade", "Glass & Tile Bit", "Diamond Hole Saw"}),
    ("remove old grout", {"Oscillating Multi-Tool Blade", "Oscillating Accessory"}),
    ("drill holes in concrete", {"SDS-plus Rotary Hammer", "Rotary Hammer Bit", "Masonry Drill Bit", "Hammer Drill/Driver"}),
    ("drive screws into wood fast", {"Impact Driver", "Drill/Driver", "Screwdriver Bit"}),
    ("cut metal pipe", {"Reciprocating Saw Blade", "Reciprocating Saw", "Angle Grinder", "Cutting", "Band Saw"}),
    ("level a shelf on a wall", {"Cross-Line Laser", "Green-Beam Cross-Line Laser", "360° Line Laser", "Combination Line & Point Laser", "Rotary Laser"}),
    ("measure the length of a room", {"Laser Distance Measure"}),
    ("sand kitchen cabinets", {"Random Orbit Sander", "Sanding Disc", "Sanding"}),
    ("keep warm on a cold jobsite", {"Heated Jacket", "Heated Vest", "Heated Hoodie"}),
    ("engrave glass", {"Carving & Engraving", "Rotary Tool", "Engraver"}),
    ("cut drywall openings", {"Spiral Saw", "Zip Bit", "Oscillating Multi-Tool Blade", "Rotary Tool"}),
    ("rounded edges on wood", {"Router Bit", "Router Bit Set", "Palm Router"}),
    ("big holes for plumbing pipes", {"Bi-Metal Hole Saw", "Carbide Hole Saw", "Power Change Plus Hole Saw", "Core Bit"}),
    ("charge my 18V batteries", {"Charger", "Battery & Charger Kit"}),
    ("find studs behind the wall", {"Wall Scanner"}),
    ("carry and organise my tools", {"Tool Storage"}),
    ("3D printer filament", {"3D Filament"}),
    ("cut curves in plywood", {"Jigsaw", "Jigsaw Blade"}),
    ("break up concrete floor", {"Breaker Hammer", "SDS-max Demolition Hammer", "SDS-max Rotary Hammer"}),
    ("tighten lug nuts", {"Impact Wrench"}),
]


def evaluate(retriever: Retriever, catalog: Catalog, k: int = 5) -> tuple[float, float, list[str]]:
    hits, reciprocal, misses = 0, 0.0, []
    for query, relevant in CASES:
        scores, _ = retriever.search(query)
        ranked = sorted(scores, key=scores.get, reverse=True)
        families, seen = [], set()
        for sku in ranked:
            p = catalog.by_sku[sku]
            if p.family_id not in seen:
                seen.add(p.family_id)
                families.append(p)
            if len(families) == k:
                break
        rank = next((i for i, p in enumerate(families, 1) if p.product_type in relevant), None)
        if rank:
            hits += 1
            reciprocal += 1 / rank
        else:
            misses.append(f"{query!r} -> {[p.product_type for p in families]}")
    return hits / len(CASES), reciprocal / len(CASES), misses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hybrid", action="store_true", help="Include the embedding index.")
    args = parser.parse_args()
    settings = get_settings()
    catalog = Catalog.load(settings.db_path)
    embeddings = None
    if args.hybrid:
        from app.catalog.embeddings import OpenAIEmbeddingIndex
        embeddings = OpenAIEmbeddingIndex.load(settings)
    recall, mrr, misses = evaluate(Retriever(catalog, embeddings), catalog)
    mode = "hybrid (BM25 + embeddings)" if args.hybrid else "BM25 only"
    print(f"{mode}: recall@5 = {recall:.0%}, MRR = {mrr:.2f} over {len(CASES)} queries")
    for miss in misses:
        print("  miss:", miss)


if __name__ == "__main__":
    main()
