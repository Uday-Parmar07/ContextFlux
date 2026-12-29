# ContextFlux 0.1.0a2 release readiness

This is a local preparation record only. Version 0.1.0a2 is not published,
tagged or pushed by this work. Claude passthrough is the default; the
`--optimize` mode is experimental and has synthetic offline evidence only.
Do not claim live Claude token, billing, quota or cache savings.

## 0.1.0a2 acceptance checklist

- [x] Project metadata, README and Claude guide identify 0.1.0a2.
- [x] Changelog covers changes since 0.1.0a1 and labels optimizer evidence.
- [x] Doctor states that the Claude optimizer is optional and experimental.
- [x] Claude request hints, cache protection and abstention are documented.
- [x] CI runs both Claude synthetic benchmarks and installed Claude CLI help.
- [x] Full regression suite, Ruff, local synthetic benchmarks and dependency
  consistency recorded below.
- [x] Wheel and source archive were built with local setuptools/pip tooling;
  `scripts/check_dist.py` passed. A clean dependency-resolved install, Twine
  check and pip-audit remain blocked by unavailable release tools/package-index
  access and must run in CI or another network-enabled clean environment.
- [ ] Confirm hosted CI matrix, clean dependency-resolved installs, Twine and
  pip-audit before approving a release.
- [ ] Maintainer reviews artifacts and explicitly authorizes any publication.

Local verification on macOS arm64 with Python 3.12.14:

- `python -m pytest -q -rs`: **1,519 passed, 7 skipped**. Five skips are
  sandbox loopback restrictions; two are opt-in native CLI tests.
- `ruff check .`, `ruff format --check .` and `python -m pip check`: passed.
- `python -m benchmarks.claude_compression`: 50 synthetic requests, 15
  transformed, 61,040 HTTP-body bytes removed, mean local optimization time
  0.371 ms/request. No provider was contacted and no Claude token/cache/quota
  result was measured.
- `python -m benchmarks.claude_lineages`: moving-marker case transformed 0/6
  (0 bytes saved); verified fresh JSON case transformed 1/6 (8,823 bytes
  saved), with the expected deterministic evidence preserved.
- `python -m pip wheel --no-build-isolation --no-deps --wheel-dir dist .`,
  setuptools sdist generation, wheel-from-sdist build and
  `python scripts/check_dist.py`: passed for 0.1.0a2.
- Editable installation in the existing development environment and
  `contextflux --version`, `contextflux wrap claude --help`, `contextflux
  config show` passed. This is not a clean dependency-resolved wheel install.
- A wheel installed into a newly created temporary virtual environment with
  `pip install --no-deps` reported 0.1.0a2 and passed CLI version and Claude
  help smoke checks. Dependencies were deliberately not resolved there; this
  does not close the clean dependency-resolved installation item.
- `python -m build`, Twine and pip-audit are not installed. Attempting to
  install release extras failed because the sandbox could not resolve the
  package index. A direct pip-audit invocation also confirmed the module is
  absent. The clean install and dependency vulnerability audit remain open.

## Historical 0.1.0a1 release checklist

This section records the original preparation of the 0.1.0a1 alpha. The
observations and open items below describe that checkout. The Claude Code
integration was added after that version.
The release workflow has no publish step, no write permissions and no provider
credentials. A separate maintainer decision is required for any public release.

## Package identity

The intended distribution and console script are both `contextflux`. On
2026-12-23 the public [project page](https://pypi.org/project/contextflux/),
[JSON API](https://pypi.org/pypi/contextflux/json) and
[simple index](https://pypi.org/simple/contextflux/) returned HTTP 404.
No public listing was visible. This cannot rule out a reserved, prohibited,
confusable or previously removed name. Check again immediately before release.
A network failure or an index mirror miss is inconclusive.

```sh
curl -sS -o /dev/null -w '%{http_code}\n' https://pypi.org/pypi/contextflux/json
curl -sS -o /dev/null -w '%{http_code}\n' https://pypi.org/simple/contextflux/
```

If an entry appears, stop and establish project ownership before using the
name. Do not install an unrelated package to test availability. Confirm
maintainer access, 2FA, trusted publishing configuration, public source and
issue tracker URLs, and the private security contact before publication.
No remote repository URL has been assumed.

## Repeatable checks

Start from a clean source checkout with an empty `dist/` and Python 3.12.
The target CI matrix also covers 3.13 and 3.14 on Ubuntu and macOS. Native
process supervision uses POSIX signals. Windows and other Python versions
are unverified. Codex 0.168.0 is required for subscription use only.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,release]'
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q -rs
python -m build
python -m twine check --strict dist/*
python scripts/check_dist.py
```

The distribution check validates the version, license, entry point,
runtime module set, source parity and allowed archive paths. It flags common
secret formats, private paths, links and binary data. It cannot detect every
secret. Review archive listings and source files manually as well. Do not
include local reports, agent configuration, user data or generated environments.

Install the built wheel in an independent environment outside the source tree.
The following commands use a virtual environment and a separate pipx home.

```sh
root="$PWD"
scratch="$(mktemp -d)"
python -m venv "$scratch/alpha"
(
  cd "$scratch"
  source alpha/bin/activate
  python -m pip install "$root"/dist/*.whl
  python -m pip check
  python -I -c 'import contextflux.proxy, contextflux.providers.responses, tiktoken'
  contextflux --version
  contextflux config show
  contextflux wrap codex --help
  contextflux evaluate --candidate example --tasks 1
  python -m pip freeze --exclude contextflux > runtime.txt
)
python -m pip_audit --strict --no-deps --disable-pip -r "$scratch/runtime.txt"
(
  export PIPX_HOME="$scratch/pipx" PIPX_BIN_DIR="$scratch/bin"
  cd "$scratch"
  pipx install --python python3.12 "$root"/dist/*.whl
  "$scratch/bin/contextflux" --version
  "$scratch/bin/contextflux" evaluate --candidate example --tasks 1
)
```

Resolve the dependencies normally. Installing with `--no-deps` verifies only
a limited part of the distribution and is insufficient for acceptance. The
CLI should report `contextflux 0.1.0a1` and the evaluation should return
`offline_preview`. A clean runtime audit must include all resolved production
dependencies. The local project itself has no public advisory identity yet.

## Offline benchmarks

Use `contextflux prepare-tokenizers` once in a trusted environment. Initial
vocabulary setup may require a download. The following workloads use cached
vocabularies, synthetic fixtures, scripted results and mock transports.

```sh
for suite in content_detection json_compression context_recovery lossy_compression \
  relevance rag_compression gateway codex_sessions tokenizer_compatibility \
  native_tool_outputs shadow_routing pre_session model_profiles empirical_routing
do
  python -m "benchmarks.$suite" || exit 1
done
```

The optional pretrained MiniLM evaluation requires local weights and separate
dependencies. It is outside this suite. No release check needs a real login,
discovery request or billable model call. Use [the benchmark notes](../README.md#measurements)
to interpret offline results separately from developer-reported live samples.

## Dependency and license review

The project owner selected MIT. The source and wheel contain the license.
[References](references.md) acknowledge Headroom's architectural inspiration,
Codex protocol sources, model documentation and algorithm research. No vendored
Headroom or Codex implementation was identified. A provenance review cannot
independently establish the authorship of every line.

The inspected FastAPI, Pydantic, Pydantic Settings, Tiktoken and AnyIO releases
use MIT. HTTPX, Starlette and Uvicorn use BSD-style licenses. Other installed
runtime components include Apache-2.0, PSF, CNRI and MPL-2.0 terms. These
dependencies remain separate installations. No dependency code, models or
vocabularies are redistributed in the Python wheel. Redis, PostgreSQL and ML
extras are optional clients or experiments. Psycopg has LGPL obligations.
Review exact resolved licenses and notices again for optional extras, models,
binary wheels and container images before redistributing them.

Public PyPI advisory metadata for the local runtime identified these updates.
Each minimum below had no listed outstanding advisory in the release metadata
checked. An absence of published advisories cannot establish security.

| Package | Development cache | Minimum for alpha | Example advisory |
| --- | --- | --- | --- |
| Starlette | 0.52.1 | 1.3.1 | [GHSA-82w8-qh3p-5jfq](https://github.com/advisories/GHSA-82w8-qh3p-5jfq) |
| Pydantic Settings | 2.12.0 | 2.14.2 | [GHSA-4xgf-cpjx-pc3j](https://github.com/advisories/GHSA-4xgf-cpjx-pc3j) |
| AnyIO | 4.12.0 | 4.14.2 | [GHSA-82r6-8w77-94w6](https://github.com/advisories/GHSA-82r6-8w77-94w6) |
| certifi | 2025.11.12 | 2026.10.18 | [GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2) |
| idna | 3.11 | 3.15 | [GHSA-65pc-fj4g-8rjx](https://github.com/advisories/GHSA-65pc-fj4g-8rjx) |
| python-dotenv | 1.0.1 | 1.2.2 | [GHSA-mf9w-mj56-hr94](https://github.com/advisories/GHSA-mf9w-mj56-hr94) |

## Acceptance record

- [x] Versioned metadata, approved MIT license and console script.
- [x] Local Python 3.12.14 regression run on macOS arm64 with existing
  development dependencies. 1,383 passed and four skipped. The sandbox
  denied TCP binding for two fake subprocess and two opt-in native loopback
  tests. CI runs mock integrations without enabling native Codex.
- [x] Ruff, Docker Compose configuration and the 14 offline benchmark modules.
- [x] Source archive and wheel built offline using setuptools' PEP 517 backend
  and pip wheel from the archive. Artifact content and metadata checks passed.
- [x] Isolated entry point and offline CLI smoke checks using cached dependency
  wheels outside the checkout. This is a partial installation check.
- [ ] Run normal pip and pipx installation with patched dependencies. The local
  sandbox could not fetch them. Its `pip check` reports all six mismatches.
  Re-run tests on the resolved environment, especially the Starlette upgrade.
- [ ] Confirm all six hosted CI jobs, isolated frontend build, Twine checks,
  runtime audit, and local loopback smoke tests on a permitted host.
- [ ] Verify that all intended source, test and workflow files are included
  in a clean release commit. Review artifacts, history and secret scanning.
- [ ] Establish public repository links, maintainer access, final package-name
  clearance and explicit authorization before tagging or publication.

Do not enable automatic model selection as part of the release. Inventory,
task classification and empirical routing remain experimental advice only.
