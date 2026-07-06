"""
Selector tool — deterministic ranking and top-N selection.

This is the final stage of the pipeline.  It takes aggregated evidence
for all board words and returns the top N by final score.
"""

from __future__ import annotations

from models.evidence import AggregatedEvidence


def select_top_n(
    evidence: list[AggregatedEvidence],
    n: int,
) -> list[AggregatedEvidence]:
    """Select the top N words by aggregated final score.

    Args:
        evidence: List of ``AggregatedEvidence``, one per board word.
        n: Number of words to select (equal to the clue number).

    Returns:
        The top N ``AggregatedEvidence`` objects, sorted by
        ``final_score`` descending.

    Raises:
        ValueError: If n is larger than the number of available words.
    """
    if n > len(evidence):
        raise ValueError(
            f"Requested {n} guesses but only {len(evidence)} words available."
        )
    sorted_evidence = sorted(
        evidence, key=lambda e: e.final_score, reverse=True
    )
    return sorted_evidence[:n]
