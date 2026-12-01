"""LangGraph pipeline: decompose -> retrieve -> verify -> aggregate -> route.

Every node is a plain function of the state; the graph only wires them, so each stage can be
tested with fakes and timed separately (timings_s in the report).

Claim confidence (used for routing):
  SUPPORTS / REFUTES  strongest document for that label
  CONFLICTING         weaker of the strongest supporting and strongest refuting document
  NEI                 lowest NEI confidence (the least sure "nothing here")
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from claimlens.data.schema import Document, Label
from claimlens.pipeline.aggregate import ClaimLabel, DocVerdict, aggregate
from claimlens.pipeline.decompose import split_sentences
from claimlens.pipeline.report import ClaimReport, DocumentFinding, Report
from claimlens.pipeline.review_queue import ReviewQueue
from claimlens.pipeline.verify import PairResult
from claimlens.retrieval.base import Retriever


class State(TypedDict, total=False):
    text: str
    decompose: bool
    decomposition: str
    claims: list[str]
    retrieved: list[list[str]]  # doc ids per claim
    results: list[list[PairResult]]  # per claim, aligned with retrieved
    reports: list[ClaimReport]
    timings_s: dict[str, float]


@dataclass
class PipelineConfig:
    top_k: int = 3
    tau: float = 0.0  # aggregation threshold (dev: tau = 0 is best, reports/aggregation.md)
    review_threshold: float = 0.0  # claims below this confidence go to human review
    review_conflicting: bool = True  # a human decides between conflicting sources


@dataclass
class Pipeline:
    retriever: Retriever
    corpus: dict[str, Document]
    verifier: Callable[[list[tuple[str, Document]]], list[PairResult]]
    decomposer: Callable[[str], list[str]] | None = None
    queue: ReviewQueue | None = None
    config: PipelineConfig = field(default_factory=PipelineConfig)

    def __post_init__(self) -> None:
        g = StateGraph(State)
        for name in ("decompose", "retrieve", "verify", "aggregate", "route"):
            g.add_node(name, self._timed(name, getattr(self, name)))
        g.add_edge(START, "decompose")
        g.add_conditional_edges("decompose", lambda s: "retrieve" if s["claims"] else END)
        g.add_edge("retrieve", "verify")
        g.add_edge("verify", "aggregate")
        g.add_edge("aggregate", "route")
        g.add_edge("route", END)
        self.graph = g.compile()

    @staticmethod
    def _timed(name: str, fn: Callable[[State], State]) -> Callable[[State], State]:
        def node(state: State) -> State:
            t0 = time.perf_counter()
            update = fn(state)
            timings = {**state.get("timings_s", {}), name: round(time.perf_counter() - t0, 4)}
            return {**update, "timings_s": timings}

        return node

    # ---- nodes -------------------------------------------------------------------------
    def decompose(self, state: State) -> State:
        text = state["text"].strip()
        if state.get("decompose") and self.decomposer is not None and text:
            claims = self.decomposer(text)
            if claims:
                return {"claims": claims, "decomposition": "model"}
            return {"claims": split_sentences(text), "decomposition": "fallback"}
        return {"claims": [text] if text else [], "decomposition": "off"}

    def retrieve(self, state: State) -> State:
        rankings = self.retriever.search(state["claims"], self.config.top_k)
        return {"retrieved": [[doc_id for doc_id, _ in r] for r in rankings]}

    def verify(self, state: State) -> State:
        pairs = [
            (claim, self.corpus[doc_id])
            for claim, ids in zip(state["claims"], state["retrieved"], strict=True)
            for doc_id in ids
        ]
        flat = self.verifier(pairs) if pairs else []
        results, i = [], 0
        for ids in state["retrieved"]:
            results.append(flat[i : i + len(ids)])
            i += len(ids)
        return {"results": results}

    def aggregate(self, state: State) -> State:
        reports = []
        for claim, ids, res in zip(
            state["claims"], state["retrieved"], state["results"], strict=True
        ):
            verdicts = [DocVerdict(d, r.label, r.confidence) for d, r in zip(ids, res, strict=True)]
            label = aggregate(verdicts, self.config.tau)
            docs = [
                DocumentFinding(
                    doc_id=d,
                    title=self.corpus[d].title,
                    label=r.label,
                    confidence=round(r.confidence, 4),
                    rationale=[self.corpus[d].sentences[j] for j in r.rationale_ids],
                )
                for d, r in zip(ids, res, strict=True)
            ]
            reports.append(
                ClaimReport(
                    claim=claim,
                    label=label,
                    confidence=round(claim_confidence(label, verdicts), 4),
                    route="auto",
                    documents=docs,
                )
            )
        return {"reports": reports}

    def route(self, state: State) -> State:
        out = []
        for r in state["reports"]:
            review = r.confidence < self.config.review_threshold or (
                self.config.review_conflicting and r.label == ClaimLabel.CONFLICTING
            )
            r = r.model_copy(update={"route": "human_review" if review else "auto"})
            if review and self.queue is not None:
                self.queue.add(r)
            out.append(r)
        return {"reports": out}

    # ---- entry point -------------------------------------------------------------------
    def run(self, text: str, decompose: bool = False) -> Report:
        state = self.graph.invoke({"text": text, "decompose": decompose, "timings_s": {}})
        return Report(
            input=text,
            decomposition=state.get("decomposition", "off"),
            claims=state.get("reports", []),
            timings_s=state.get("timings_s", {}),
        )


def claim_confidence(label: ClaimLabel, verdicts: list[DocVerdict]) -> float:
    def best(lab: Label) -> float:
        return max((v.confidence for v in verdicts if v.label == lab), default=0.0)

    if label == ClaimLabel.SUPPORTS:
        return best(Label.SUPPORTS)
    if label == ClaimLabel.REFUTES:
        return best(Label.REFUTES)
    if label == ClaimLabel.CONFLICTING:
        return min(best(Label.SUPPORTS), best(Label.REFUTES))
    return min((v.confidence for v in verdicts if v.label == Label.NEI), default=0.0)
