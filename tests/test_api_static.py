"""The UI routes: served from `web/`, resolved per request, traversal-safe."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_ic.api import main
from rag_ic.config import Settings


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<h1>ok</h1>", encoding="utf-8")
    (web / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")

    # The routes under test need settings, not the pipeline.
    main.state.settings = Settings(web_dir=web)
    return TestClient(main.app)


def test_serves_the_interface(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "<h1>ok</h1>" in response.text


def test_serves_an_asset(client: TestClient) -> None:
    response = client.get("/static/app.js")
    assert response.status_code == 200
    assert "console.log" in response.text


def test_does_not_escape_the_web_directory(client: TestClient) -> None:
    # `../secret.txt` sits next to `web/`, not inside it.
    for path in ("/static/../secret.txt", "/static/%2e%2e/secret.txt", "/static/../../etc/passwd"):
        response = client.get(path)
        assert response.status_code == 404, path
        assert "do not serve" not in response.text


def test_missing_asset_is_404(client: TestClient) -> None:
    assert client.get("/static/nope.js").status_code == 404


def test_missing_index_is_a_clear_404(tmp_path: Path) -> None:
    main.state.settings = Settings(web_dir=tmp_path / "absent")
    response = TestClient(main.app).get("/")
    assert response.status_code == 404
    assert "interface web" in response.text
