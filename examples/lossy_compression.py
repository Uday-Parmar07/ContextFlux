"""Opt in to JSON and log subsets and verify exact scoped recovery locally."""

import asyncio
import json

from contextflux.compressors.log_compressor import LogCompressor
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.core.tokenizer import get_tokenizer
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope


async def main() -> None:
    scope = ContextScope(tenant_id="demo", conversation_id="session")
    tokenizer = get_tokenizer("gpt-4o")
    policy = CompressionPolicy(mode="recoverable_lossy", retention_ratio=0.25)
    store = InMemoryContextStore()
    engine = RecoveryEngine(store)
    rows = [{"id": i, "reading": 9000 if i == 93 else i % 5} for i in range(200)]
    lines = ["INFO: heartbeat"] * 400
    lines[93] = "ERROR: worker unavailable E-42"
    try:
        for compressor, original in (
            (StatisticalJSONCompressor(tokenizer, store, policy), json.dumps(rows)),
            (LogCompressor(tokenizer, store, policy), "\r\n".join(lines)),
        ):
            result = await compressor.compress(original, scope=scope)
            if not result.selection:
                raise RuntimeError(f"Example expected a subset, got {result.reason}")
            assert 93 in json.loads(result.optimized_content)["indices"]
            ref = result.selection.reference
            recovered = await engine.recover(scope=scope, reference=ref)
            assert recovered.success and recovered.content == original
            print(result.strategy, result.accounting.tokens_saved, "tokens saved, exact recovery")
            await store.delete(scope=scope, reference=ref)
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
