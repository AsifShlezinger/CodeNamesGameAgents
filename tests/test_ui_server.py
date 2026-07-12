from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main


def test_load_board_uses_game1_defaults() -> None:
    board = main.load_board(ROOT / "game_runs" / "game1.json")

    assert len(board) == 25
    assert board[0].word == "dog"
    assert board[0].type.value == "blue"


def test_render_page_contains_board_words() -> None:
    board = main.load_board(ROOT / "game_runs" / "game1.json")
    session = main.GameSession(board, ROOT / "game_runs" / "game1.json")

    html = main.render_game_page(session)

    assert "Blue team starts" in html
    assert "dog" in html
    assert "forest" in html
