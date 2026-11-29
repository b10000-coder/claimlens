"""Common retriever interface."""

from typing import Protocol

from claimlens.data.schema import Document

# One ranked list per query: [(doc_id, score), ...], best first.
Ranking = list[tuple[str, float]]


def doc_text(doc: Document) -> str:
    """Text used for indexing: title + abstract."""
    return f"{doc.title}. {' '.join(doc.sentences)}"


class Retriever(Protocol):
    name: str

    def index(self, docs: list[Document]) -> None: ...

    def search(self, queries: list[str], k: int) -> list[Ranking]: ...
