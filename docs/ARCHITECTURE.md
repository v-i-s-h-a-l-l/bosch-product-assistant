# Architecture — Bosch Power Tools Product Assistant

> Design note for the review call.

## 1. Summary

| Question | Decision |
|---|---|
| Is RAG needed? | **Retrieval yes, classic chunk-RAG no.** The catalog is ≈570k tokens, too large for the prompt. Most questions are lookups, filters, comparisons, compatibility and price arithmetic over **structured fields**, so the agent calls **typed tools over a structured store**. Semantic search is one tool among several, used for needs-based discovery. |
| In memory or DB? | **In-process SQLite** (stdlib, FTS5 for BM25) + an in-memory numpy embedding matrix. 2,261 rows ≈ 10 MB on disk; brute-force cosine over 2,261 vectors is < 1 ms. A vector DB adds operational surface for zero benefit. A repository interface keeps a move to Postgres + pgvector contained. |
| Embeddings? | **Useful, not essential — measured.** Hybrid BM25 + embeddings (reciprocal-rank fusion). Pure keyword search fails on vocabulary mismatch (e.g. "tile" matches 142 rows, mostly lasers for *tile layout*). **Measured:** recall@5 80% for both BM25 and hybrid, MRR 0.60 vs 0.70 on 20 queries, so embeddings are built but off by default (see README). |
| Framework? | **None.** A custom loop of about 200 lines on the OpenAI SDK (Chat Completions). The loop is where the hard limits live (tool cap, timeouts, budget, fallback model, grounding validation). Chat Completions keeps OpenAI-compatible providers (DeepSeek) swappable. |

Core principle: **the LLM decides and words; code computes facts.** Price differences, unit
conversion, compatibility verdicts, staleness flags, sorting and counts are deterministic tool
outputs.

## 2. Data findings that shape the design

The most consequential findings (codes are referenced below):

- **N1:** some UPCs are shared by more than one product.
- **N2:** replacements are often not like-for-like.
- **N3:** discontinued and coming-soon items still list retailers.
- **N4:** many kit families mix statuses.
- **N6:** 10-digit SKUs look like phone numbers.
- **N7:** UTF-8 characters break under Windows default encoding.
- **N8:** some product types are misspelt.
- **N13:** pandas and torch are blocked on the development laptop.

The ingest step regenerates [data_quality.md](data_quality.md) with the counts.

## 3. System overview

```
 Web chat widget (HTML/JS, SSE)          CLI (same core)          Eval harness (same core)
            │                                  │                          │
            ▼                                  ▼                          ▼
 ┌──────────────────────── FastAPI  /api/chat ─────────────────────────────────────────┐
 │ ① Edge: rate limit (session / IP / global) · size limit · daily-cost breaker        │
 │ ② Input guard: NFKC · strip control & zero-width · catalog-ID allow-list            │
 │                → PII redaction → injection heuristics (log, don't block)            │
 │ ③ Session state (in-memory, TTL): trimmed history · focus products ·                │
 │                numbered last results · evidence ledger                              │
 │ ④ AGENT LOOP (≤3 LLM rounds, ≤5 tool calls, parallel calls allowed)                 │
 │      LLM client: timeouts · retry + jitter · circuit breaker · fallback model       │
 │          ⇅ tool calls                                                               │
 │      Tool executor: Pydantic-validated args · result size cap · evidence ledger     │
 │ ⑤ Output guard: grounding validator (models, $, status, URLs) → 1 repair round      │
 │                → deterministic fallback                                             │
 │ ⑥ Response {type, message, products[], suggested_replies[]} → cards from DB         │
 │ ⑦ Telemetry: JSONL trace per turn (tools, args, ms, tokens, $, validator)           │
 └──────────────────────────────────────────────────────────────────────────────────────┘
            │ read-only
 ┌──────────▼─────────── Catalog layer ────────────────┐      built offline by `ingest`
 │ SQLite: products (typed + normalised columns)        │ ◄── CSV → validate → normalise →
 │         products_fts (FTS5 / BM25)                   │     parse specs → families →
 │         product_specs (all 175 keys)                 │     quality report → embeddings
 │ embeddings.npy (content-hash cached, optional)       │
 └──────────────────────────────────────────────────────┘
```

## 4. Data layer (ingest)

- **Load** with the `csv` module, every column as a string, `encoding="utf-8"` (D1, N7).
- **Normalise:** `model_norm` (upper-case alphanumerics, so `gsr18v535cn` = `GSR18V-535CN`);
  `power_type` ∈ {cordless, corded, manual, non-powered, battery-device}; `bluetooth` flag;
  `product_type` typo fixes (D9, N8).
- **Specs:** promote high-value keys to typed columns (`torque_in_lbs`, `rpm_min/max` parsed from
  `"0-450/0-1750"`, `capacity_ah`, `watt_hours`, `working_range_ft`, `beam_color`, …), parse
  fractions (`"3-1/2"` → 3.5); keep all keys in `product_specs` for long-tail filters (D2).
- **Kit families (D6):** power tools with `kit_type` → strip `(NL|N|B\d*)$` (keeps `CP` =
  PROFACTOR, so `GBH18V-100` = Compact family + PROFACTOR family); Dremel kits → part before `-`;
  apparel → strip size. `variant_label` from `kit_type`.
- **Derived:** `is_stale_coming_soon` (launch date < today), `missing_fields`, search text.
- **Quality report** generated to `docs/data_quality.md`.

## 5. Retrieval

| Option | Verdict | Reason |
|---|---|---|
| Whole catalog in prompt | ✗ | ≈570k tokens/turn |
| Vector DB + chunk RAG | ✗ | Loses structure; can't filter / sort / count |
| LLM writes SQL | ✗ | Hallucinated columns, injection, unbounded queries |
| **Typed tools over SQLite + hybrid search** | ✓ | Exact, cheap, explainable, enum-validated |

`find_products` pipeline: LLM rewrites the need into an English query + filters → SQL hard
filters → BM25 (FTS5) and (optional) embedding candidates fused with RRF → collapse to kit
families → business re-rank (Active first in discovery; Bayesian-average rating for "highest
rated") → top family cards + `total` + facets. Units: spec filters accept `{value, unit}`; tools
convert mm → in and report the conversion.

## 6. Tools

| Tool | Input | Output |
|---|---|---|
| `lookup_product` | model / SKU / UPC / name | `match_type` exact / family / fuzzy / none. Exact → full record, `missing_fields`, `status_note`, `as_of`; discontinued → replacement card with diffs; family → variant table; UPC → all matches (N1) |
| `find_products` | `query?`, filters, `sort`, `limit` | Family cards, `total`, facets, applied filters, conversions |
| `get_variants` | model or family | Variants: kit type, contents, MSRP, delta vs bare tool, status |
| `compare_products` | 2–4 models | Side-by-side on type-relevant attributes, "not listed" for gaps, computed deltas |
| `check_compatibility` | item, target | `compatible_per_catalog` / `not_stated` / `different_platforms` + evidence |
| `get_alternatives` | model | Official replacement with diffs, else same-family Active variants, else similar (labelled "not an official replacement") |

Shared contract: explicit `missing_fields` (missing ≠ no), MSRP labelling, server-clock staleness,
structured errors with "did you mean", results capped to ~1.5k tokens.

## 7. Agent

- **Loop:** Chat Completions + function calling, low reasoning effort, max output tokens 1,500 (a cut-off reply is retried once, shorter, else replaced by the evidence-only reply),
  ≤3 rounds / ≤5 tool calls; when a cap is hit, the final round forces `tool_choice="none"`.
- **Final output (structured):** `{type: answer|clarify|dont_know|decline, message, products[],
  suggested_replies[]}`. `type` makes behaviour checkable in eval; `products[]` drives UI cards from
  the DB; `suggested_replies` become quick-reply chips.
- **Prompt layout:** stable prefix (role, scope, rules, clarification policy, format, short
  examples) first for prompt caching; then today's date, session state, trimmed history.
- **Clarify vs answer** (tool signals drive the policy):

| Signal | Behaviour |
|---|---|
| No referent and no focus product | Ask which product |
| Family with >1 variant and a variant-dependent question (price, contents) | Show variant table grouped by tier, then ask |
| Large result set where the missing detail changes the answer (battery → platform, blades → tool) | One question with 3–4 options from facets |
| Large set with a useful summary ("all PROFACTOR") | Summarise facets, offer to narrow |
| Otherwise | Answer with top 3, then offer a filter |

- **Memory:** server-side `focus_products`, numbered `last_results` ("the second one"), compact
  history (all turns kept verbatim; sessions capped at 20 turns). Tool results are not carried across turns. Summarising older turns is the next step only if longer chats are allowed.

## 8. Grounding enforcement

An **evidence ledger** records every product returned by tools in the session. The validator
checks the final answer: every model number is in the ledger (or was named by the user and
reported as not found); every `$` amount equals an evidence MSRP or a difference/sum of two
(±$0.01); non-Active products recommended have their status mentioned; URLs are allow-listed.
Failure → one repair round with the violations → else a deterministic fallback built from tool
data. Violations are logged and become the hallucination metric.

## 9. Guardrails for a public site

| Layer | Controls |
|---|---|
| Rate limiting | Token buckets per session / per IP, global concurrency cap, **daily $ circuit breaker** |
| Input | Length cap, NFKC, control / zero-width removal, repeated-char collapse, garbled-input short-circuit |
| Moderation | OpenAI moderation on the redacted message before the LLM; blocked messages are kept out of history; self-harm gets a supportive reply with 988; 3 s timeout, fails open |
| PII | Regex email / phone / card (Luhn) / SSN; catalog IDs allow-listed first (N6); redacted before LLM and logs |
| Injection | Heuristics logged; real defence is structural (read-only tools, no secrets, facts only from tools, validator, prompt-leak canary) |
| Output | Validator, URL allow-list, HTML-escaped markdown (XSS), no discounts / codes |
| Scope | Polite decline + redirect; placeholder support link |

## 10. Resilience

| Failure | Handling |
|---|---|
| Slow LLM | Connect 3 s / request 15 s / turn deadline 25 s; answer from gathered evidence if hit |
| 429 / 5xx / timeout | 2 retries, exponential backoff + jitter, honour `Retry-After`; never retry 400 |
| Provider down | Circuit breaker → fallback model from config |
| Embeddings down | BM25-only |
| Tool error / empty | Structured error or "0 results; relaxed X" back to the model |
| Full LLM outage | **Degraded deterministic mode:** model/SKU/UPC lookups answered from the DB; otherwise apology + support link |
| Validation fails twice | Deterministic answer from tool data |

## 11. UI, observability, privacy

FastAPI + static HTML/JS widget (realistic for an embedded site widget; avoids pandas-dependent
Streamlit/Gradio): progress events, product cards with status badge / MSRP / link, quick-reply
chips, "catalog info as of" footnote, debug drawer (tool calls, args, ms, tokens, $, validator).
CLI shares the core. JSONL metric traces per turn (no message text unless LOG_MESSAGE_TEXT=true); random session IDs; nothing persisted beyond the
session; logs redacted; API key from `.env`.

## 12. Evaluation

Unit tests (no LLM) for parsing, normalisation, families, compatibility, validator, PII, rate
limiter. Retrieval set → recall@5, BM25 vs hybrid. Agent set (YAML, S1–S12 + red-team): expected
`type`, `must_mention`, `must_not_mention`, expected tools; deterministic checks first, optional
LLM judge. Model comparison: accuracy, hallucination rate, clarify/don't-know correctness, latency,
$/turn. Example transcripts generated from eval runs.

## 13. Project layout

```
app/
  config.py            settings from env / .env
  ingest/              CSV → SQLite pipeline, quality report
  catalog/             repository, normalisation, search
  tools/               tool schemas + implementations + registry
  agent/               llm client, loop, prompts, session state, validator
  guardrails/          input sanitising, PII, rate limiting
  api/                 FastAPI server
  web/                 static chat widget
  observability/       logging, cost accounting
  cli.py
eval/                  cases + runner + report
examples/              conversation transcripts
tests/                 unit tests
docs/                  this note, data-quality report
data/                  catalog CSV (+ generated catalog.db)
```
