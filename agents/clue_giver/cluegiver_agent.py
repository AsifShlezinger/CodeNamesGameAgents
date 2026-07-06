"""
Clue Giver Agent — placeholder for future implementation.

This module will implement the spymaster's clue-generation logic,
which is the counterpart to the guessing agent.  It is NOT in scope
for the current task.
"""

from __future__ import annotations


class ClueGiverAgent:
    """Placeholder for the clue-giving (spymaster) agent.

    Future implementation will:
    - Analyze the board to find clusters of team words.
    - Generate candidate clues using embeddings and LLM reasoning.
    - Score candidates by coverage, safety, and clarity.
    - Return the best clue (word + number).
    """

    def give_clue(self) -> None:
        raise NotImplementedError(
            "ClueGiverAgent is not yet implemented. "
            "See the guessing agent for the current pipeline."
        )
