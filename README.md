# ContextFlux

ContextFlux is a Python 3.12 project for an LLM optimization gateway.
**Phase 1 adds local tokenization and accounting as Python APIs.** The only
HTTP endpoint is still `GET /health`. No LLM credentials or storage services
are required.

The planned gateway will compress context by content type, preserve omitted
material for local recovery, and reuse stable provider prompt prefixes.
It will select capable models within a routing policy, validate answers,
and measure token use, cost, latency and answer quality against baselines.

## Run locally

From the project root on macOS or Linux, create the environment once. If
`.venv` already exists, start with the install command.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,tokens]'
.venv/bin/python -m uvicorn contextflux.gateway.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

In a second terminal, run `curl -fsS http://127.0.0.1:8000/health`.
Expect HTTP 200 with `{"status":"ok"}`. This checks process liveness only.

## Count tokens locally

Run `.venv/bin/python examples/token_accounting.py` to compare two supplied
strings. The example prints the encoding, count type and signed savings.
The tokenizer may download public vocabulary data on first use. It never
sends the input text to a provider.

The registry accepts model metadata supplied by the caller. Tiktoken counts
standalone text exactly for a resolved encoding. Message lists are estimates.
Unsupported models and environments without the `tokens` extra get a labeled
UTF-8 byte heuristic. See [tokenization](docs/tokenization.md) for offline
setup, usage examples, error handling and the separate provider usage schema.

## Run with Docker Compose

With Docker running, use `docker compose up --build` and the same health
check. Compose exposes the gateway on loopback. Use `docker compose down`
to remove the service. The image installs only runtime dependencies and
runs as a non-root user.

## Verify

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pip check
docker compose config --quiet
```

Unit tests use synthetic inputs and an in-memory vocabulary. Tiktoken-specific
tests skip without the `tokens` extra. The smoke test uses an in-process
client. Compose validation requires the Docker Compose CLI.

## Optional dependencies

| Extra | Packages | Intended use |
| --- | --- | --- |
| `dev` | pytest, Ruff | Tests, lint and formatting |
| `tokens` | Tiktoken | Model-specific token counts |
| `ml` | NumPy, scikit-learn | Relevance and classification experiments |
| `redis` | redis | Redis client |
| `postgres` | psycopg | PostgreSQL client using system libpq |

To install every group in the same environment, run
`.venv/bin/python -m pip install -e '.[dev,tokens,ml,redis,postgres]'`.
For PostgreSQL on machines without libpq, also install `psycopg[binary]`
in that environment. Extras do not start services or activate features.

## Routing and privacy

The request schema defaults to `strict`. The planned router must keep the
user's model for every attempt in strict mode. `balanced` will weigh quality
and cost. `economy` will prefer the cheapest capable model. No routing runs yet.

`.env.example` documents the future policy default. The settings class reads
exported environment variables when instantiated. Compose forwards the
setting from the shell or a local `.env`. Health checks ignore it.

Keep credentials and raw prompts out of logs, traces, metrics, fixtures and
version control. The documented server commands disable access logs.
The inference schemas mask text in their standard representations.

## Repository map

| Location | Purpose |
| --- | --- |
| `src/contextflux/core/` | Shared contracts, configuration, tokenization and planned pipeline |
| `src/contextflux/compressors/`, `relevance/` | Reserved for content reduction and passage ranking |
| `src/contextflux/routing/`, `providers/` | Metadata registry and future routing and provider adapters |
| `src/contextflux/retrieval/`, `cache/` | Reserved for local recovery, compression reuse and prefix tracking |
| `src/contextflux/gateway/`, `metrics/` | Health endpoint and local token accounting |
| `examples/` | Runnable local token comparison |
| `tests/` | Unit, integration and end-to-end suites |
| `benchmarks/` | Reserved offline experiments |
| `dashboard/` | Future Next.js and TypeScript frontend |
| `docs/` | [Architecture](docs/architecture.md), [roadmap](docs/roadmap.md) and [references](docs/references.md) |
| [AGENTS.md](AGENTS.md) | Shared instructions for coding agents |

[Headroom AI](https://github.com/headroomlabs-ai/headroom) inspired the
architecture. ContextFlux is independent. No Headroom source code is included.
