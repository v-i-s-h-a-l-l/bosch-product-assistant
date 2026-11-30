# Bosch Power Tools — Product Assistant Agent

An AI agent for the Bosch Power Tools website that answers product questions **only from the
product catalog** (`data/bosch_product_catalog_mock.csv`, 2,261 SKUs across Bosch, Dremel,
RotoZip and CST/berger). It looks products up, discovers them from needs, filters, compares,
checks compatibility, explains kits and lifecycle, asks clarifying questions, and says when it
doesn't know.

- **Design note:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Decision log:** [docs/conversation-log.md](docs/conversation-log.md)
- **Data-quality report** (generated): [docs/data_quality.md](docs/data_quality.md)
- **Evaluation report** (generated): [eval/report.md](eval/report.md) · transcripts in [examples/](examples/)

## Results (final run)

| Model | Main set (64) | Hard set (15) | p50 / p95 latency | Cost per turn |
|---|---|---|---|---|
| `gpt-6.1-terra` (default) | 63/64 (98.4%) | 15/15 | 6.2 s / 8.9 s | $0.0021 |
| `gpt-6-luna` (fallback) | 62/64 (96.9%) | not run | 3.7 s / 6.1 s | $0.0002 |

- **Failures:** both models answered "don't know" to "difference between Standard, Compact and
  PROFACTOR" (the catalog has no definition; the case expected an answer). Luna also said no
  green-beam Bluetooth line lasers exist. That is **wrong** and is caused by the product-type
  filter treating "Line Laser" as one exact type. Fixed after this run
  (re-checked on both models); the table shows the numbers as measured.
- **Not a held-out test:** the prompt and tools were adjusted using failures from these same
  cases, and the cases were written and graded by the author.
- **"0% hallucination"** covers only invented model numbers, prices and URLs. False "the catalog
  has none" claims are not caught by the validator.

## Run with Docker

```bash
docker build -t bosch-assistant .
docker run -p 8000:8000 -e OPENAI_API_KEY=... -e ACCESS_PASSWORD=... bosch-assistant
```

On a public URL set `ACCESS_PASSWORD`, leave `EXPOSE_DEBUG` unset, and run one instance (sessions
and rate limits are in memory). The spend ledger lives inside the container, so a restart resets
it: keep OpenAI auto-recharge off.

## Privacy

Nothing a user types is kept beyond the in-memory session (30 min). Traces in `logs/` hold
metrics only; `LOG_MESSAGE_TEXT=true` adds PII-redacted text for debugging. Messages are sent to
OpenAI for moderation and answering.

## Retrieval: keyword only vs hybrid

20 needs-based queries, scored at kit-family level (`python -m eval.retrieval [--hybrid]`):

| Method | recall@5 | MRR |
|---|---|---|
| BM25 (default) | 80% | 0.60 |
| BM25 + `text-embedding-3-small` (rank fusion) | 80% | 0.70 |

Embeddings rank relevant products higher but find no more of them, and miss different queries
(they fix "measure the length of a room" and "tighten lug nuts"; they lose "cut metal pipe",
"level a shelf on a wall" and "break up concrete floor"). They stay **off by default**: no recall
gain for an extra API dependency per search, and 20 hand-labelled queries are too few to trust a
0.10 MRR difference. One label error (an Engraver counted as irrelevant) was corrected after
the first run. Enable with `EMBEDDINGS_ENABLED=true` after `python -m app.catalog.embeddings`.

## Quick start

Requires Python 3.12. No pandas / torch (blocked on some managed Windows machines).

```bash
python run.py setup                 # pip install -r requirements.txt  +  build data/catalog.db
cp .env.example .env                # then set OPENAI_API_KEY (and LLM_MODEL if needed)
python run.py serve                 # web chat at http://127.0.0.1:8000  (Debug button shows tool calls)
python run.py chat                  # terminal chat (/new, /debug, /quit)
python run.py test                  # unit tests, no API key needed
python run.py eval --transcripts    # agent eval + examples/*.md (uses API credit, capped by --max-cost)
python -m eval.retrieval            # retrieval eval (BM25); add --hybrid after building embeddings
python -m app.catalog.embeddings    # optional: build the embedding index (~$0.01), then EMBEDDINGS_ENABLED=true
```

Without an API key the app still runs in **degraded mode**: model numbers, SKUs and UPCs are
answered straight from the catalog, everything else gets a polite "temporarily limited" reply.

## How it works (one paragraph)

The LLM never sees the raw catalog. It calls six typed tools (`lookup_product`, `find_products`,
`get_variants`, `compare_products`, `check_compatibility`, `get_alternatives`) over an
in-process SQLite catalog (FTS5/BM25 + optional embeddings). Tools return compact JSON with the
lifecycle wording, missing-field lists and price arithmetic already computed. The final reply is
structured (`answer | clarify | dont_know | decline`) and passes a **grounding validator**
(every model number, price and URL must come from this session's tool results; non-Active
products must have their status stated). One repair round is allowed; otherwise a deterministic
evidence-only reply is shown. Guardrails before the LLM: rate limits, daily budget breaker,
input sanitising, PII redaction (with SKU/UPC protection), content moderation. Resilience: timeouts, retries with
jitter, circuit breaker + fallback model, degraded mode.

## Project layout

```
app/
  config.py           settings from env / .env (model, provider, caps, timeouts, prices)
  ingest/             CSV -> validated, normalised SQLite + data-quality report
  catalog/            Product model, normalisation, kit families, repository, search, embeddings
  tools/              tool schemas (Pydantic), implementations, registry
  agent/              LLM client, loop, prompts, session state, validator, degraded mode, service
  guardrails/         input sanitising, PII redaction, rate limiting + budget
  api/server.py       FastAPI: /api/chat, /api/chat/stream (SSE), /api/health
  web/                chat widget (product cards, quick replies, debug drawer)
  observability/      per-turn JSONL traces + cost estimate (logs/)
  cli.py
eval/                 cases.yaml (S1-S12), run.py, retrieval.py, report.md, results/
examples/             conversation transcripts generated from eval runs
tests/                unit tests (tools, guardrails, agent loop with a scripted LLM)
docs/                 architecture, decision log, data-quality report
```

## Configuration

All in `.env` (see `.env.example`): `OPENAI_API_KEY`, `LLM_MODEL`, `LLM_FALLBACK_MODEL`,
`LLM_BASE_URL` (any OpenAI-compatible provider, e.g. DeepSeek), `LLM_REASONING_EFFORT`,
`PRICE_*_PER_M` (cost logging), `DAILY_BUDGET_USD`, `EMBEDDINGS_ENABLED`, `TODAY` (freeze the
date for reproducible staleness checks). Hard limits (rounds, tool calls, deadlines, message
size, rate limits) live in `app/config.py`.

## Assumptions

US English site, USD MSRP; the CSV is the only source of truth (no web lookups); competitor
brands are discussed only where the catalog states compatibility; stale "Coming Soon" items
are shown with their date and an out-of-date caveat; the support link is a labelled placeholder.

## Known limitations

- `gpt-6.1-terra` allows tools on Chat Completions only with reasoning effort `none`; low effort
  would need the Responses API.
- The fact check does not verify specs, warranty text or compatibility claims.
- Latency is 6.2 s typical on the default model (two sequential model calls); target was 5 s.
- The support link is a placeholder; the model does not always label it as one.
- Session state and rate limits are in-memory (single process); production would use Redis.
- PII redaction is regex-based (emails, phones, cards with Luhn, SSNs, street addresses); names
  need an NER model such as Presidio.
- The price check allows amounts the user typed (budgets like "under $150"), so a reply that
  repeats a user-supplied fake price would pass the validator; the prompt and the eval
  (`S12-01`) cover that case.
- Final answers are buffered (progress events stream) so they can be validated before display.
