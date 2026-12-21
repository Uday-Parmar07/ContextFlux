# Working on ContextFlux

Read [the architecture](docs/architecture.md) and [the roadmap](docs/roadmap.md)
before changing a subsystem. Follow the phase explicitly requested by the user.
Phase 1 covers local tokenization and accounting. Keep HTTP limited to
`GET /health`. Wait for an explicit request before starting Phase 2.

## Repository conventions

- Use Python 3.12 and the repository's `.venv`. Keep application code under
  `src/contextflux`. Document every Python module, including package initializers.
- Keep imports free of network, model and storage side effects. Keep optional
  dependencies out of the health path. Prefer direct functions and small typed
  contracts to wrappers. Keep web and vendor details out of shared schemas.
- Preserve the requested model in strict mode, including failures, retries and
  escalation. Never silently fall back to a different model.
- Never log API keys, prompts, model output, authorization headers or stored
  context. Use synthetic fixtures and keep local secrets out of Git and Docker.
- Implement algorithms independently. Credit research in `docs/references.md`.
  Distinguish plans from shipped behavior. Report only measured results.

## Commands

Prefix shell commands with `rtk`, including each part of a chain.
Use `rtk proxy <command>` for unfiltered output. The README lists portable
commands for human contributors.

```sh
rtk .venv/bin/python -m pip install -e '.[dev,tokens]'
rtk .venv/bin/python -m pytest -q
rtk .venv/bin/ruff check .
rtk .venv/bin/ruff format --check .
rtk .venv/bin/python -m pip check
rtk docker compose config --quiet
```

Add focused tests for changed behavior. Keep tests offline by default. Run
relevant checks and state which passed, failed or could not run. Update docs
when contracts, setup or phase status change. Do not commit generated environments,
private data or build artifacts.
