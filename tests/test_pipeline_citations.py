"""The pipeline reports what the answer cited.

The prompt asks for numbered citations; these tests make sure the numbers leave
the pipeline validated rather than merely formatted. A citation naming a chunk
that was not retrieved must be visible on the result, not just in a log line.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from rag_ic.config import Settings
from rag_ic.llm.base import LLMProvider
from rag_ic.models import Chunk, ScoredChunk
from rag_ic.pipeline import RagPipeline


class FakeRetriever:
    """Duck-typed stand-in: `RagPipeline` only calls `search`."""

    def __init__(self, count: int) -> None:
        self._chunks = [
            ScoredChunk(
                chunk=Chunk(
                    chunk_id=f"c{i}",
                    doc_id=f"d{i}",
                    doc_title=f"Documento {i}",
                    source_path=f"d{i}.md",
                    source_format="markdown",
                    section_path=(f"Seção {i}",),
                    text=f"Trecho {i}.",
                    token_count=3,
                    ordinal=0,
                ),
                fused_score=1.0,
            )
            for i in range(1, count + 1)
        ]

    def search(self, _query: str, top_k: int = 5, strategy: str = "hybrid") -> list[ScoredChunk]:
        return self._chunks[:top_k]


class FakeLLM(LLMProvider):
    def __init__(self, answer: str) -> None:
        self._answer = answer

    @property
    def name(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake-1"

    def generate_stream(self, system_instruction: str, prompt: str) -> AsyncIterator[str]:
        async def stream() -> AsyncIterator[str]:
            yield self._answer

        return stream()


def build(answer: str, sources: int = 3) -> RagPipeline:
    return RagPipeline(FakeRetriever(sources), FakeLLM(answer), Settings())


async def test_answer_reports_valid_citations() -> None:
    result = await build("A troca é semestral [2], conforme a política [1].").answer("prazo?")

    assert result.citations == [2, 1]
    assert result.invalid_citations == []
    assert result.refused is False


async def test_answer_flags_a_citation_that_does_not_exist() -> None:
    result = await build("Conforme o anexo [9].").answer("prazo?")

    assert result.citations == [9]
    assert result.invalid_citations == [9]


async def test_a_refusal_cites_nothing() -> None:
    result = await build("CONTEXTO_INSUFICIENTE\nO acervo não traz o prazo.").answer("prazo?")

    assert result.refused is True
    assert result.citations == []


async def test_stream_reports_the_same_validation_as_the_json_path() -> None:
    pipeline = build("Conforme o anexo [9].")
    events = [event async for event in pipeline.answer_stream("prazo?")]

    done = events[-1]
    assert done.event == "done"
    assert done.data["citations"] == [9]
    assert done.data["invalid_citations"] == [9]
