"""Offline top-three retrieval on fixed held-out synthetic questions."""

import json
import os
import platform
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter_ns

from contextflux.compressors.policy import terms
from contextflux.compressors.rag_compressor import RAGDocument
from contextflux.relevance.embeddings import EmbeddingBackend, SentenceTransformerBackend
from contextflux.relevance.hybrid import HybridScorer, Ranking, RelevanceScorer
from contextflux.relevance.mmr import mmr_select, redundancy

K = 3
REPEATS = 3


@dataclass(frozen=True, repr=False)
class Case:
    name: str
    query: str
    docs: list[RAGDocument]
    evidence: set[int]
    mandatory: set[int]


def cases() -> list[Case]:
    if os.getenv("CONTEXTFLUX_HOLDOUT") == "1":
        from benchmarks.holdout import fixtures

        return fixtures(Case)
    return development_cases()


def development_cases() -> list[Case]:
    """Fixed labels and queries. Separate from the unit and Phase 5 fixtures."""
    background = [
        "The garden committee assigns planting plots near the village fountain.",
        "Staff reserve the east meeting room by signing a paper calendar.",
        "The city issues a printed guide to bicycle routes through public parks.",
        "New residents can request a map from the visitor centre during opening hours.",
        "A supplier ships replacement lenses for microscopes to the coastal laboratory.",
        "The purchasing office requires receipts for international conference travel.",
        "During repair work the library accepts returns at the side entrance.",
        "Applications for the research grant require an academic reference.",
        "Students take a shuttle from the ferry terminal to the hillside campus.",
        "A maintenance crew inspects bridge joints after heavy storms.",
        "Fire alarms in the warehouse connect directly to the watch station.",
        "The exhibition includes sketches donated by local architects.",
        "Catering staff receive training about allergy labels during orientation.",
        "The courier leaves outgoing mail at the sorting office each afternoon.",
        "Solar panels supply electricity to the greenhouse ventilation system.",
        "The archive stores public records in cabinets in the basement.",
        "Rental agreements include a copy of the building safety policy.",
        "Transit schedules change on weekends during the festival.",
        "Delivery drivers collect signatures at the hospital loading dock.",
        "The water authority publishes river levels on its public website.",
        "Technicians replace filters in the clean room before production starts.",
        "The cinema sells refreshments in the lobby during the interval.",
        "School buses use a dedicated lane outside the main entrance.",
        "A volunteer prepares a digest of council proceedings for the newspaper.",
    ]
    cases = []

    def add(name, query, answers, required=(), noise=None):
        passages = background.copy()
        for i, text in (noise or {}).items():
            passages[i] = text
        for i, text in answers.items():
            passages[i] = text
        docs = [
            RAGDocument(
                document_id=f"d{i}",
                source={"origin": f"source-{i}"},
                citation_id=f"C{i}",
                content=text,
            )
            for i, text in enumerate(passages)
        ]
        cases.append(Case(name, query, docs, set(answers), {0, 23, *required}))

    add(
        "paraphrase",
        "Where can I leave my automobile overnight?",
        {13: "The underground car park permits vehicles to stay until morning."},
        noise={4: "Guests leave their room keys with reception before boarding the shuttle."},
    )
    add(
        "identifier",
        "Diagnose E-714 at /srv/api.py",
        {17: "E-714 at /srv/api.py indicates a damaged certificate chain."},
        (17, 5),
        {5: "E-7140 at /srv/api.py indicates a missing configuration file."},
    )
    add(
        "conflict",
        "Is rooftop access permitted during repairs?",
        {
            9: "Rooftop access is permitted during repairs according to operations.",
            18: "Safety says rooftop access is not permitted during repairs.",
        },
        (18,),
    )
    add(
        "numeric",
        "What is the pressure limit for the supply valve?",
        {15: "The supply valve pressure limit is 36 kPa."},
        (15, 4),
        {4: "The return valve pressure limit is 63 kPa."},
    )
    passage = "The botanical collection opens at sunrise on market days."
    add("duplicate", "When does the botanical collection open?", {6: passage, 16: passage})
    add(
        "sources",
        "Which teams authorize release of medical files?",
        {
            10: "Clinical governance must authorize release of medical files.",
            20: "The privacy team must also approve disclosure of patient records.",
        },
    )
    add(
        "distractors",
        "Where are lost passports returned?",
        {19: "Police send lost passports to the consulate for collection."},
        noise={
            2: "Lost keys are returned to the reception desk.",
            8: "Passports are inspected during boarding at the airport.",
        },
    )
    add(
        "complete",
        "List every document about parking restrictions",
        {
            7: "Roadside parking restrictions apply during street cleaning.",
            21: "Parking restrictions end at dusk in the central district.",
        },
        tuple(range(24)),
    )
    return cases


class Phase5Lexical:
    """The query-overlap component of Phase 5 without its JSON-specific signals."""

    def score(self, query: str, documents: Sequence[str]) -> Ranking:
        words = terms(query)
        return Ranking(tuple(len(words & terms(doc)) / max(1, len(words)) for doc in documents))


class LocalWorker:
    """Use a persistent local CPU process for synthetic benchmark inputs only."""

    model_id = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, python: str, path: Path):
        self.process = subprocess.Popen(
            [python, str(Path(__file__).with_name("local_minilm.py")), str(path)],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.versions = json.loads(self.process.stdout.readline())

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        print(json.dumps(texts), file=self.process.stdin, flush=True)
        return json.loads(self.process.stdout.readline())

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()


@contextmanager
def models() -> Iterator[EmbeddingBackend | None]:
    path = os.getenv("CONTEXTFLUX_MINILM")
    python = os.getenv("CONTEXTFLUX_BENCH_PYTHON")
    if not path or not Path(path).is_dir():
        yield None
        return
    backend = LocalWorker(python, Path(path)) if python else SentenceTransformerBackend(Path(path))
    try:
        warm = HybridScorer("semantic", backend).score("sample", ["example"])
        yield backend if warm.semantic.status == "available" else None
    finally:
        if isinstance(backend, LocalWorker):
            backend.close()


def methods(backend: EmbeddingBackend | None) -> dict[str, tuple[RelevanceScorer, float]]:
    options = {"phase5": (Phase5Lexical(), 1.0), "bm25": (HybridScorer("bm25"), 1.0)}
    if backend:
        options["semantic"] = (HybridScorer("semantic", backend), 1.0)
    options.update(
        weighted=(HybridScorer("weighted", backend), 1.0),
        rrf=(HybridScorer("rrf", backend), 1.0),
        mmr=(HybridScorer("weighted", backend), 0.75),
    )
    return options


def latency(times: list[float]) -> list[float]:
    return [round(median(times), 3), round(quantiles(times, n=20, method="inclusive")[18], 3)]


def benchmark() -> dict:
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "k": K,
        "repeats": REPEATS,
    }
    cases_for_run = cases()
    report["suite"] = "holdout" if os.getenv("CONTEXTFLUX_HOLDOUT") == "1" else "development"
    with models() as backend:
        report["model"] = backend.model_id if backend else None
        report["worker"] = getattr(backend, "versions", None)
        for name, (scorer, diversity) in methods(backend).items():
            hits = []
            recalls = []
            reciprocal = []
            times = []
            overhead = []
            hits_by_case = {}
            for case in cases_for_run:
                texts = [d.content for d in case.docs]
                for _ in range(REPEATS):
                    start = perf_counter_ns()
                    ranking = scorer.score(case.query, texts)
                    order = ranking.order
                    if diversity < 1:
                        order = mmr_select(
                            ranking.scores,
                            [1] * len(texts),
                            len(texts),
                            redundancy(texts, ranking.semantic.vectors),
                            lambda_=diversity,
                        )
                    times.append((perf_counter_ns() - start) / 1e6)
                    if backend and name not in {"phase5", "bm25"}:
                        assert ranking.semantic.status == "available"
                        overhead.append(ranking.semantic.elapsed_ms)
                correct = len(set(order[:K]) & case.evidence)
                hits.append(correct)
                recalls.append(correct / len(case.evidence))
                reciprocal.append(1 / (1 + min(order.index(i) for i in case.evidence)))
                hits_by_case[case.name] = correct
            report[name] = {
                "recall": round(mean(recalls), 4),
                "precision": round(mean(hits) / K, 4),
                "mrr": round(mean(reciprocal), 4),
                "hits": hits_by_case,
                "latency": latency(times),
                "embedding_ms": latency(overhead) if overhead else None,
            }
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
