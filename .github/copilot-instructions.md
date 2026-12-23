# ContextFlux instructions for GitHub Copilot

Follow [AGENTS.md](../AGENTS.md) for scope, design and verification.
Use Python 3.12 in `.venv`. Phase 7 adds authenticated inference and recovery.
Keep lossless JSON storage-free. Require trusted tenant and conversation
identity, enforce limits and verify integrity. Never resolve prompt text as
authorization. Keep credentials, payloads, references and scope out of logs.
Default to lossless-only. Respect complete tasks and mandatory positions.
Measure the full subset including its actual reference, commit and verify
recovery before publication. Clean up failed or cancelled transactions.
Never log queries or persist vectors. Load only explicit offline models.
Keep mandatory evidence and source citations intact. Never merge passages
on semantic similarity alone. Keep provider overrides process-scoped and preserve CODEX_HOME.
Preserve Responses items and SSE framing. Use native Codex login status and
keep subscription credentials confined to the originating request.
Always keep the requested model. Only optimize eligible tool results or explicit
context. Keep streaming lossless. Enforce scoped, request-issued references and
bounded internal calls. Use operator credentials and endpoints, sanitized failures
and mock transports. Never run live inference without explicit authorization.
