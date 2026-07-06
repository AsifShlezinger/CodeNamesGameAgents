"""
History filter tool — deterministic filtering of game history turns.

Only *informative* turns are passed to the LLM-based history analyzer.
A turn is informative if it was NOT fully successful, meaning the
spymaster's intended words were not all correctly guessed.
"""

from __future__ import annotations

from models.game import HistoryTurn


def filter_informative_turns(
    history: list[HistoryTurn],
) -> list[HistoryTurn]:
    """Return only the informative (non-fully-successful) turns.

    A turn is **informative** when:
    - The number of correct guesses is less than the clue number, OR
    - At least one guess was an opponent / neutral / assassin word.

    Fully successful turns (all intended words guessed correctly) are
    excluded because they carry no residual uncertainty — the clue
    giver's intent was fully resolved.

    Args:
        history: Complete list of historical turns.

    Returns:
        Filtered list containing only informative turns,
        preserving chronological order.
    """
    return [turn for turn in history if not turn.was_fully_successful]
