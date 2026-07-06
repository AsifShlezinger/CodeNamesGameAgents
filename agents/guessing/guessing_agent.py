"""
Guessing Agent — the top-level agent that receives game state and
produces ranked guesses.

This agent is the public interface.  Internally it delegates all work
to the guessing pipeline (``agents.guessing.pipeline``).
"""

from __future__ import annotations

from models.evidence import GuessResult
from models.game import Clue, HistoryTurn

from agents.guessing.pipeline import run_pipeline


class GuessingAgent:
    """Codenames guessing agent.

    Usage::

        agent = GuessingAgent()
        result = agent.guess(
            board_words=["dog", "cat", "apple", ...],
            clue=Clue(word="pet", number=2),
            history=[...],
        )
        print(result)
    """

    def guess(
        self,
        board_words: list[str],
        clue: Clue,
        history: list[HistoryTurn] | None = None,
    ) -> GuessResult:
        """Produce ranked guesses for the given clue.

        Args:
            board_words: Unrevealed words on the board.
            clue: The current clue from the spymaster.
            history: Previous turns (may be empty or None).

        Returns:
            A ``GuessResult`` with ranked guesses and evidence.
        """
        if history is None:
            history = []

        print(f"\n{'═' * 60}")
        print(f"  GUESSING AGENT — Processing clue: {clue}")
        print(f"  Board has {len(board_words)} unrevealed words")
        print(f"  History has {len(history)} turn(s)")
        print(f"{'═' * 60}\n")

        result = run_pipeline(board_words, clue, history)

        print(f"\n{'─' * 60}")
        print(f"  ★ Final guesses: {result.guesses}")
        print(f"{'─' * 60}\n")

        return result
