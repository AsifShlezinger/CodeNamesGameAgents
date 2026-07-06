"""
Game domain models for Codenames.

Defines the core data structures representing the board, clues,
history turns, and overall game state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class WordType(Enum):
    """The identity of a word card on the Codenames board."""
    BLUE = "blue"
    RED = "red"
    NEUTRAL = "neutral"
    ASSASSIN = "assassin"


class Team(Enum):
    """Which team is playing."""
    BLUE = "blue"
    RED = "red"


@dataclass(frozen=True)
class BoardWord:
    """A single word card on the board.

    Attributes:
        word: The word displayed on the card.
        type: The card's hidden identity (blue, red, neutral, assassin).
    """
    word: str
    type: WordType

    def __str__(self) -> str:
        return f"{self.word} ({self.type.value})"


@dataclass(frozen=True)
class Clue:
    """A clue given by the spymaster.

    Attributes:
        word: The one-word (or two-word) clue.
        number: How many board words the clue relates to.
    """
    word: str
    number: int

    def __str__(self) -> str:
        return f'"{self.word}: {self.number}"'


@dataclass(frozen=True)
class HistoryTurn:
    """A single turn in the game history.

    Attributes:
        team: Which team gave this clue.
        clue: The clue that was given.
        guesses: Ordered list of words guessed during this turn.
        intended_count: Number of words the clue was intended for
                        (same as clue.number).
        correct_guesses: Number of guesses that matched the team's words.
    """
    team: Team
    clue: Clue
    guesses: tuple[str, ...]
    intended_count: int
    correct_guesses: int

    @property
    def was_fully_successful(self) -> bool:
        """A turn is fully successful if every intended word was guessed
        correctly — i.e. correct_guesses >= intended_count."""
        return self.correct_guesses >= self.intended_count

    def __str__(self) -> str:
        status = "SUCCESS" if self.was_fully_successful else "FAILED"
        return (
            f"[{status}] {self.team.value} - {self.clue} "
            f"-> guesses: {list(self.guesses)} "
            f"({self.correct_guesses}/{self.intended_count} correct)"
        )


@dataclass
class GameState:
    """Complete snapshot of the current game state.

    Attributes:
        board: All word cards on the board (including revealed ones).
        unrevealed_words: Words still face-down on the board.
        current_clue: The clue currently being processed.
        history: All previous turns in chronological order.
        our_team: The team the guessing agent is playing for.
    """
    board: list[BoardWord]
    unrevealed_words: list[str]
    current_clue: Clue
    history: list[HistoryTurn] = field(default_factory=list)
    our_team: Team = Team.BLUE
