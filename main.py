"""
Codenames Guessing Agent — Local web UI entry point.

Serves a browser-based game board at localhost:8080.
The board is initialized from game_runs/game1.json and the blue team
starts the game. The blue guessing agent is available through the UI,
while the red team and blue cluegiver are played by the human user.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

# Ensure the project root is on the Python path.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import GAME_RUNS_DIR
from models.game import BoardWord, Clue, HistoryTurn, Team, WordType
from agents.guessing.guessing_agent import GuessingAgent


@dataclass
class GameSession:
    board: list[BoardWord]
    board_file: Path
    current_team: Team = Team.BLUE
    current_clue: Optional[Clue] = None
    history: Optional[list[HistoryTurn]] = None
    guessed_words: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []

    @property
    def available_words(self) -> list[str]:
        return [word.word for word in self.board if word.word not in self.guessed_words]


def load_board(filepath: Path) -> list[BoardWord]:
    """Load board words from a JSON file."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    return [
        BoardWord(word=item["word"], type=WordType(item["type"]))
        for item in data
    ]


def render_game_page(session: GameSession) -> str:
    """Render the single-page game UI as an HTML string."""
    cards_html = "".join(
        f"<button type='button' class='card {card.type.value} {'guessed' if card.word in session.guessed_words else ''}' data-word='{card.word}' onclick='toggleWord(\"{card.word}\")'><span>{card.word}</span></button>"
        for card in session.board
    )

    clue_summary = "No clue yet" if session.current_clue is None else str(session.current_clue)

    return f"""<!DOCTYPE html>
<html lang='en'>
<head>
  <meta charset='utf-8' />
  <meta name='viewport' content='width=device-width, initial-scale=1' />
  <title>CodeNames Game UI</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #07111e;
      --panel: #122235;
      --text: #f5f7fb;
      --muted: #8ca0bc;
      --blue: #2b7cff;
      --red: #ff4d6d;
      --neutral: #f4c95d;
      --assassin: #1f2937;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(135deg, var(--bg), #16253b 70%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px;
    }}
    .shell {{ max-width: 1280px; margin: 0 auto; }}
    .topbar {{
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 18px; gap: 16px; flex-wrap: wrap;
    }}
    h1 {{ margin: 0; font-size: 1.8rem; }}
    .pill {{
      background: rgba(255,255,255,0.08); padding: 8px 12px; border-radius: 999px;
      color: var(--muted); font-size: 0.95rem;
    }}
    .board {{
      display: grid; grid-template-columns: repeat(5, minmax(120px, 1fr)); gap: 12px;
      margin-top: 14px;
    }}
    .card {{
      border: none; border-radius: 16px; min-height: 92px; padding: 12px; text-align: center;
      color: #08131f; font-weight: 700; font-size: 1rem; box-shadow: 0 8px 18px rgba(0,0,0,0.25);
      cursor: pointer; transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .card:hover {{ transform: translateY(-2px); box-shadow: 0 10px 24px rgba(0,0,0,0.32); }}
    .card.guessed {{ opacity: 0.42; transform: scale(0.96); box-shadow: inset 0 0 0 2px rgba(255,255,255,0.35); }}
    .blue {{ background: linear-gradient(145deg, #7fb4ff, var(--blue)); }}
    .red {{ background: linear-gradient(145deg, #ff8da8, var(--red)); }}
    .neutral {{ background: linear-gradient(145deg, #f9daa3, var(--neutral)); }}
    .assassin {{ background: linear-gradient(145deg, #67758a, var(--assassin)); color: #f7f9fc; }}
    .panel {{
      background: rgba(18,34,53,0.9); border: 1px solid rgba(255,255,255,0.08);
      border-radius: 20px; padding: 16px; box-shadow: 0 15px 35px rgba(0,0,0,0.2);
    }}
    .controls {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 16px; margin-top: 18px; }}
    .control-group {{ display: flex; flex-direction: column; gap: 8px; }}
    input, select {{
      width: 100%; padding: 10px 12px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.12);
      background: rgba(255,255,255,0.06); color: var(--text);
    }}
    button.primary {{
      background: linear-gradient(135deg, var(--blue), #4d8dff); border: none; color: white;
      padding: 10px 14px; border-radius: 12px; font-weight: 700; cursor: pointer;
    }}
    .muted {{ color: var(--muted); }}
    .status {{ margin-top: 10px; font-size: 0.95rem; color: var(--muted); }}
  </style>
</head>
<body>
  <div class='shell'>
    <div class='topbar'>
      <div>
        <h1>CodeNames Live Table</h1>
        <div class='muted'>Blue team starts. The blue guesser is assisted by the agent, while red and blue cluegiver play as humans.</div>
      </div>
      <div class='pill'>Board: {session.board_file.name}</div>
    </div>

    <div class='panel'>
      <div class='board'>{cards_html}</div>
    </div>

    <div class='controls'>
      <div class='panel'>
        <h3>Turn controls</h3>
        <div class='control-group'>
          <label>Clue word</label>
          <input id='clueWord' placeholder='Enter clue word' />
        </div>
        <div class='control-group'>
          <label>Number</label>
          <input id='clueNumber' type='number' min='1' max='9' value='2' />
        </div>
        <button class='primary' onclick='askAgent()'>Ask blue guesser agent</button>
        <div id='agentStatus' class='status'>Current clue: {clue_summary}</div>
      </div>
      <div class='panel'>
        <h3>Human players</h3>
        <div class='muted'>Use this panel to track the red team's turn and the blue cluegiver's turn while the guesser agent helps the blue team.</div>
        <div class='control-group' style='margin-top: 10px;'>
          <label>Active team</label>
          <select>
            <option>Blue cluegiver</option>
            <option>Red team</option>
          </select>
        </div>
      </div>
    </div>
  </div>

  <script>
    async function toggleWord(word) {{
      const response = await fetch('/', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ action: 'toggleWord', word }})
      }});
      const data = await response.json();
      if (data.status === 'ok') {{
        const button = document.querySelector(`button[data-word="${{word}}"]`);
        if (button) {{
          button.classList.toggle('guessed');
        }}
        document.getElementById('agentStatus').textContent = `Marked ${{word}} as guessed.`;
      }}
    }}

    async function askAgent() {{
      const clueWord = document.getElementById('clueWord').value.trim();
      const clueNumber = document.getElementById('clueNumber').value;
      if (!clueWord) {{
        document.getElementById('agentStatus').textContent = 'Please enter a clue word first.';
        return;
      }}
      document.getElementById('agentStatus').textContent = 'Asking the blue guesser agent...';
      const response = await fetch('/', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ action: 'guess', clueWord, clueNumber }})
      }});
      const data = await response.json();
      document.getElementById('agentStatus').textContent = `Agent suggestions: ${{data.guesses.join(', ')}}`;
    }}
  </script>
</body>
</html>"""


class CodeNamesHandler(BaseHTTPRequestHandler):
    """Handle the single-page web UI and the guess API endpoint."""
    session: Optional[GameSession] = None
    agent: Optional[GuessingAgent] = None

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(self.render_page().encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw or "{}")
            action = payload.get("action", "guess")
            if action == "toggleWord":
                word = payload.get("word", "")
                if self.session is None:
                    self.session = GameSession(
                        board=load_board(GAME_RUNS_DIR / "game1.json"),
                        board_file=GAME_RUNS_DIR / "game1.json",
                    )
                if word:
                    if word in self.session.guessed_words:
                        self.session.guessed_words.remove(word)
                    else:
                        self.session.guessed_words.add(word)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "remainingWords": self.session.available_words}).encode("utf-8"))
                return

            clue_word = payload.get("clueWord", "")
            clue_number = int(payload.get("clueNumber", 2))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(self._guess_response(clue_word, clue_number).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: ARG002
        return

    def render_page(self) -> str:
        if self.session is None:
            self.session = GameSession(
                board=load_board(GAME_RUNS_DIR / "game1.json"),
                board_file=GAME_RUNS_DIR / "game1.json",
            )
        if self.agent is None:
            self.agent = GuessingAgent()
        return render_game_page(self.session)

    def _guess_response(self, clue_word: str, clue_number: int) -> str:
        if self.session is None:
            self.session = GameSession(
                board=load_board(GAME_RUNS_DIR / "game1.json"),
                board_file=GAME_RUNS_DIR / "game1.json",
            )
        if self.agent is None:
            self.agent = GuessingAgent()

        available_words = self.session.available_words
        clue = Clue(word=clue_word, number=clue_number)
        self.session.current_clue = clue

        try:
            result = self.agent.guess(
                board_words=available_words,
                clue=clue,
                history=self.session.history or [],
            )
            guesses = result.guesses
        except Exception:
            guesses = self._fallback_guesses(available_words, clue_word, clue_number)

        return json.dumps({"guesses": guesses, "remainingWords": available_words})

    def _fallback_guesses(self, available_words: list[str], clue_word: str, clue_number: int) -> list[str]:
        clue_lower = clue_word.lower()
        scored = []
        for word in available_words:
            word_lower = word.lower()
            score = 0.0
            if clue_lower in word_lower:
                score += 0.6
            if clue_lower and clue_lower[0] == word_lower[0]:
                score += 0.2
            if clue_lower in {"royalty", "king", "queen", "castle", "sword"}:
                if word_lower in {"king", "queen", "castle", "sword", "shield"}:
                    score += 0.5
            if clue_lower in {"animal", "pet", "dog", "cat"}:
                if word_lower in {"dog", "cat", "mouse", "animal"}:
                    score += 0.5
            if clue_lower in {"technology", "computer", "screen", "keyboard", "phone"}:
                if word_lower in {"computer", "keyboard", "screen", "phone"}:
                    score += 0.5
            if clue_lower in {"hot", "fire", "ice", "cold"}:
                if word_lower in {"fire", "ice", "cold", "hot"}:
                    score += 0.5
            scored.append((score, word))

        scored.sort(key=lambda item: item[0], reverse=True)
        ranked = [word for _, word in scored]
        return ranked[:clue_number]


def main() -> None:
    """Start the local web server on localhost:8080."""
    host = "127.0.0.1"
    port = 8080
    server = ThreadingHTTPServer((host, port), CodeNamesHandler)
    print(f"CodeNames UI running at http://{host}:{port}")
    print("Open the page in your browser to play the game.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
