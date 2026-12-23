"""Run BM25, hybrid ranking, MMR and scoped RAG recovery without model downloads."""

import asyncio

from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.rag_compressor import (
    RAGCompressor,
    RAGDocument,
    selected_documents,
    serialize_documents,
)
from contextflux.core.tokenizer import get_tokenizer
from contextflux.relevance.bm25 import BM25
from contextflux.relevance.hybrid import HybridScorer
from contextflux.relevance.mmr import mmr_select, redundancy
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope


async def main() -> None:
    query = "diagnose E-714"
    texts = [
        "Garden maintenance",
        "E-714 certificate issue",
        "E-714 certificate issue",
        "Certificate replacement instructions",
    ]
    print("BM25 order", BM25().rank(query, texts))
    scorer = HybridScorer()
    ranking = scorer.score(query, texts)
    print("Hybrid order", ranking.order, "embeddings", ranking.semantic.status)
    chosen = mmr_select(
        ranking.scores, [1] * 4, 2, redundancy(texts), lambda_=0.4, mandatory=frozenset({1})
    )
    print("MMR order", chosen)

    texts.extend(
        f"Appendix {chr(65 + i)} explains routine equipment maintenance." for i in range(24)
    )
    docs = [
        RAGDocument(
            document_id=f"doc-{i}",
            source={"title": f"Guide {i}"},
            content=text,
            citation_id=f"C{i}",
        )
        for i, text in enumerate(texts)
    ]
    engine = RecoveryEngine()
    scope = ContextScope(tenant_id="demo", conversation_id="session")
    policy = CompressionPolicy(mode="recoverable_lossy", query=query, retention_ratio=0.5)
    try:
        compressor = RAGCompressor(get_tokenizer("gpt-4o"), engine.store, policy, scorer)
        result = await compressor.compress_documents(docs, scope=scope)
        if not result.selection:
            raise RuntimeError(result.reason)
        selected = selected_documents(result)
        assert {"C1", "C2"} <= {doc.citation_id for doc in selected}
        ref = result.selection.reference
        full = await engine.recover(scope=scope, reference=ref)
        assert full.success and full.content == serialize_documents(docs)
        print("RAG passages", len(selected), "tokens saved", result.accounting.tokens_saved)
        print("Exact recovery verified")
        await engine.store.delete(scope=scope, reference=ref)
    finally:
        await engine.store.close()


if __name__ == "__main__":
    asyncio.run(main())
