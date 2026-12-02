"""Reciprocal Rank Fusion, checked against hand-computed values."""

from __future__ import annotations

import pytest

from rag_ic.retrieval.fusion import ranks_by_index, reciprocal_rank_fusion


def test_single_ranking_is_monotonically_decreasing():
    fused = reciprocal_rank_fusion({"dense": [10, 20, 30]}, k=60)
    assert fused[10] > fused[20] > fused[30]


def test_score_matches_the_formula():
    fused = reciprocal_rank_fusion({"dense": [7]}, k=60)
    assert fused[7] == pytest.approx(1 / 61)


def test_agreement_between_retrievers_beats_a_single_first_place():
    # Chunk 2 is 2nd and 2nd; chunk 1 is 1st and absent.
    # 2/62 = 0.03226 > 1/61 = 0.01639
    fused = reciprocal_rank_fusion({"dense": [1, 2], "bm25": [3, 2]}, k=60)
    assert fused[2] > fused[1]
    assert fused[2] == pytest.approx(2 / 62)


def test_smaller_k_sharpens_the_advantage_of_rank_one():
    sharp = reciprocal_rank_fusion({"dense": [1, 2]}, k=1)
    flat = reciprocal_rank_fusion({"dense": [1, 2]}, k=1000)
    assert sharp[1] / sharp[2] > flat[1] / flat[2]


def test_empty_rankings_produce_no_scores():
    assert reciprocal_rank_fusion({"dense": [], "bm25": []}) == {}


def test_ranks_by_index_is_one_based():
    assert ranks_by_index([5, 9, 2]) == {5: 1, 9: 2, 2: 3}


def test_a_duplicate_index_is_counted_once() -> None:
    """A retriever that lists a chunk twice must not double its weight.

    Rank fusion is a vote. A duplicate is one source voting twice for the same
    document, and silently promoting it turns a retriever bug into a ranking
    decision nobody made.
    """
    duplicated = reciprocal_rank_fusion({"dense": [1, 1, 2]}, k=60)
    clean = reciprocal_rank_fusion({"dense": [1, 2]}, k=60)

    assert duplicated == clean


def test_a_duplicate_keeps_its_best_rank() -> None:
    # [1, 2, 1]: index 1 appears first at rank 1, so it keeps 1/(60+1).
    fused = reciprocal_rank_fusion({"dense": [1, 2, 1]}, k=60)
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[2] == pytest.approx(1 / 62)


def test_duplicates_across_retrievers_still_add_up() -> None:
    """The same chunk found by both retrievers is exactly what fusion rewards."""
    fused = reciprocal_rank_fusion({"dense": [7], "bm25": [7]}, k=60)
    assert fused[7] == pytest.approx(2 / 61)


def test_ranks_by_index_keeps_the_first_rank() -> None:
    assert ranks_by_index([4, 5, 4]) == {4: 1, 5: 2}
