"""Configuration boundaries.

The settings are the one place where an environment variable becomes a
filesystem path, so the values that are used as path components have to be
constrained here rather than trusted downstream.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_ic.config import Settings


def test_a_plain_slug_is_accepted() -> None:
    settings = Settings(company="aurora")
    assert settings.company == "aurora"


@pytest.mark.parametrize("name", ["aurora-2", "tenant_1", "a", "0abc"])
def test_slugs_with_separators_and_digits_are_accepted(name: str) -> None:
    assert Settings(company=name).company == name


@pytest.mark.parametrize(
    "name",
    [
        "../etc",
        "a/b",
        "..",
        "/absolute",
        "C:\\windows",
        "",
        "Aurora",
        "aurora ",
        "a" * 65,
    ],
)
def test_a_company_that_is_not_a_slug_is_refused(name: str) -> None:
    # The value becomes `data/<company>` and `index/<company>`; anything with a
    # separator or a leading dot escapes or aliases those directories.
    with pytest.raises(ValidationError):
        Settings(company=name)


def test_derived_paths_stay_under_the_configured_roots(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", index_dir=tmp_path / "index", company="aurora")

    assert settings.company_docs_dir == tmp_path / "data" / "aurora" / "docs"
    assert settings.company_index_dir == tmp_path / "index" / "aurora"
    for derived in (settings.company_docs_dir, settings.company_index_dir):
        assert tmp_path in derived.parents


def test_rate_limit_settings_are_bounded() -> None:
    with pytest.raises(ValidationError):
        Settings(ask_rate_limit_per_minute=-1)
    with pytest.raises(ValidationError):
        Settings(ask_rate_limit_burst=0)
    # 0 is the documented way to disable the limiter.
    assert Settings(ask_rate_limit_per_minute=0).ask_rate_limit_per_minute == 0
