"""
Codenames Guessing Agent — Main Entry Point

Loads a board from game_runs/game1.json, defines a sample clue and
history, then runs the full guessing pipeline and prints results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure the project root is on the Python path.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.guessing.guessing_agent import GuessingAgent
from config import GAME_RUNS_DIR
from models.game import BoardWord, Clue, HistoryTurn, Team, WordType


def load_board(filepath: Path) -> list[BoardWord]:
    """Load board words from a JSON file."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    return [
        BoardWord(word=item["word"], type=WordType(item["type"]))
        for item in data
    ]


def main() -> None:
    # ── Load Board ────────────────────────────────────────────────
    board_file = GAME_RUNS_DIR / "game1.json"
    board = load_board(board_file)

    print("============================================================")
    print("           CODENAMES GUESSING AGENT - DEMO RUN              ")
    print("============================================================")
    print(f"\nLoaded board with {len(board)} words from {board_file.name}")
    print("Board words:")
    for bw in board:
        print(f"  * {bw}")

    # All words are unrevealed in this demo.
    unrevealed = [bw.word for bw in board]

    # ── Define Sample Clue ────────────────────────────────────────
    # "royalty: 2" — should target king and queen (possibly sword/castle)
    clue = Clue(word="royalty", number=2)

    # ── Define Sample History ─────────────────────────────────────
    # Turn 1: Red team gave "technology: 2", got "computer" right
    #          but then guessed "mouse" (neutral) — NOT fully successful.
    # Turn 2: Blue team gave "vehicle: 2", got both "car" and "train"
    #          — fully successful, should be EXCLUDED.
    history = [
        HistoryTurn(
            team=Team.RED,
            clue=Clue(word="technology", number=2),
            guesses=("computer", "mouse"),
            intended_count=2,
            correct_guesses=1,  # Only "computer" was red
        ),
        HistoryTurn(
            team=Team.BLUE,
            clue=Clue(word="vehicle", number=2),
            guesses=("car", "train"),
            intended_count=2,
            correct_guesses=2,  # Both correct — fully successful
        ),
    ]

    print(f"\nClue: {clue}")
    print(f"History: {len(history)} turn(s)")
    for turn in history:
        print(f"  {turn}")

    # ── Run the Guessing Agent ────────────────────────────────────
    agent = GuessingAgent()
    result = agent.guess(
        board_words=unrevealed,
        clue=clue,
        history=history,
    )

    # ── Print Results ─────────────────────────────────────────────
    print("\n" + str(result))


if __name__ == "__main__":
    main()
