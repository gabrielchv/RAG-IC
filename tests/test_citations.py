"""Citation validation.

The domain makes this a correctness requirement rather than a nicety: a citation
naming a chunk that was never retrieved is a reference a safety officer cannot
follow, and it looks exactly like a fabricated source.
"""

from __future__ import annotations

import pytest

from rag_ic.citations import MAX_CITATION, extract_citations, validate_citations


class TestExtract:
    def test_finds_single_and_adjacent_citations(self) -> None:
        assert extract_citations("A troca é semestral [2].") == [2]
        assert extract_citations("Prazo [1][3] e luvas [3].") == [1, 3]

    def test_preserves_first_appearance_order(self) -> None:
        assert extract_citations("Vide [3], depois [1], e de novo [3].") == [3, 1]

    def test_ignores_text_that_is_not_a_citation(self) -> None:
        for text in ["sem citação", "[]", "[abc]", "ver NR-6", "(2)", "[2,3]"]:
            assert extract_citations(text) == [], text

    def test_ignores_numbers_wider_than_the_pattern(self) -> None:
        assert extract_citations("[1234]") == []
        assert extract_citations(f"[{MAX_CITATION}]") == [MAX_CITATION]


class TestValidate:
    def test_all_citations_in_range(self) -> None:
        report = validate_citations("Resposta [1], com [2][3].", source_count=3)
        assert report.ok
        assert report.valid == [1, 2, 3]
        assert report.invalid == []

    def test_citation_past_the_end_is_invalid(self) -> None:
        # Five sources were retrieved; [6] names one that does not exist.
        report = validate_citations("Resposta [6].", source_count=5)
        assert not report.ok
        assert report.invalid == [6]

    def test_zero_is_invalid(self) -> None:
        # The prompt numbers sources from 1.
        assert validate_citations("Resposta [0].", source_count=5).invalid == [0]

    def test_no_citations_is_not_an_error_here(self) -> None:
        # An answer may legitimately cite nothing when it refuses; detecting
        # uncited claims is a different (harder) question this module does not
        # claim to answer.
        report = validate_citations("Resposta.", source_count=5)
        assert report.ok
        assert report.cited == []

    def test_refuses_a_negative_source_count(self) -> None:
        with pytest.raises(ValueError):
            validate_citations("Resposta [1].", source_count=-1)
