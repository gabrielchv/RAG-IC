"""The ask endpoints, exercised through the real FastAPI stack.

The guards are unit-tested elsewhere. What these tests add is that the guards are
*attached* — a dependency that is written but not wired looks exactly like a
working one until someone tries the attack. The pipeline is a stub: this is
about the boundary, not about generation.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from rag_ic.api import main
from rag_ic.api.rate_limit import RateLimiter
from rag_ic.config import Settings
from rag_ic.models import AnswerResult
from rag_ic.pipeline import StreamEvent


class StubPipeline:
    async def answer(self, question: str, top_k: int | None = None, strategy=None) -> AnswerResult:
        return AnswerResult(
            question=question,
            answer="A troca é semestral [1].",
            refused=False,
            sources=[],
            provider="stub",
            model="stub-1",
            strategy=strategy or "hybrid",
            retrieval_ms=1.0,
            generation_ms=1.0,
            citations=[1],
            invalid_citations=[],
        )

    def retrieve(self, question: str, top_k: int | None = None, strategy=None) -> list:
        return []

    def answer_stream(
        self, question: str, top_k: int | None = None, strategy=None
    ) -> AsyncIterator[StreamEvent]:
        async def events() -> AsyncIterator[StreamEvent]:
            yield StreamEvent(event="done", data={"refused": False})

        return events()


@pytest.fixture()
def client() -> TestClient:
    main.state.pipeline = StubPipeline()  # type: ignore[assignment]
    main.state.settings = Settings(ask_rate_limit_per_minute=0)
    main.state.ask_limiter = None
    return TestClient(main.app)


def test_a_same_origin_question_is_answered(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"question": "de quanto em quanto tempo troco o protetor?"},
        headers={"host": "assist.aurora.local", "origin": "https://assist.aurora.local"},
    )

    assert response.status_code == 200
    assert response.json()["citations"] == [1]


def test_a_cross_origin_post_is_refused_before_retrieval(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"question": "qualquer pergunta suficientemente longa"},
        headers={"host": "assist.aurora.local", "origin": "https://evil.example"},
    )

    assert response.status_code == 403


def test_a_cross_origin_stream_is_refused(client: TestClient) -> None:
    """The GET is the one a page can trigger without a preflight."""
    response = client.get(
        "/api/ask/stream",
        params={"q": "qualquer pergunta suficientemente longa"},
        headers={"host": "assist.aurora.local", "origin": "https://evil.example"},
    )

    assert response.status_code == 403


def test_a_configured_front_end_is_allowed() -> None:
    main.state.pipeline = StubPipeline()  # type: ignore[assignment]
    main.state.settings = Settings(
        ask_rate_limit_per_minute=0,
        allowed_origins="https://intranet.aurora.example",
    )
    client = TestClient(main.app)

    response = client.post(
        "/api/ask",
        json={"question": "de quanto em quanto tempo troco o protetor?"},
        headers={"host": "assist.aurora.local", "origin": "https://intranet.aurora.example"},
    )

    assert response.status_code == 200


def test_the_answer_route_is_rate_limited_per_client() -> None:
    main.state.pipeline = StubPipeline()  # type: ignore[assignment]
    main.state.settings = Settings(ask_rate_limit_per_minute=60, ask_rate_limit_burst=1)
    main.state.ask_limiter = RateLimiter(capacity=1, refill_per_second=1 / 60)
    client = TestClient(main.app)
    body = {"question": "de quanto em quanto tempo troco o protetor?"}

    assert client.post("/api/ask", json=body).status_code == 200

    refused = client.post("/api/ask", json=body)
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) >= 1


def test_retrieval_only_endpoints_are_not_charged() -> None:
    """Inspecting the index spends no tokens, so it is not limited."""
    main.state.pipeline = StubPipeline()  # type: ignore[assignment]
    main.state.settings = Settings(ask_rate_limit_per_minute=60, ask_rate_limit_burst=1)
    main.state.ask_limiter = RateLimiter(capacity=1, refill_per_second=1 / 60)
    client = TestClient(main.app)
    body = {"question": "de quanto em quanto tempo troco o protetor?"}
    client.post("/api/ask", json=body)

    # The ask budget is exhausted; retrieval has its own path and no limiter.
    response = client.get("/api/retrieve", params={"q": "protetor auricular"})
    assert response.status_code == 200
    assert response.json()["sources"] == []
