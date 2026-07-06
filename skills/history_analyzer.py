"""
History Analyzer skill — LLM-based counterfactual reasoning on
past game turns.

For each informative (non-fully-successful) historical turn, this
skill infers which remaining board words the spymaster likely
intended but failed to fully capture.  The output is danger scores
indicating how likely each word is to be an opponent's unresolved
target.
"""

from __future__ import annotations

from config import HISTORY_ANALYZER_PROMPT
from models.evidence import DangerEvidence
from models.game import HistoryTurn
from services import llm_service


def _load_prompt_template() -> str:
    """Load the history analyzer prompt template from disk."""
    return HISTORY_ANALYZER_PROMPT.read_text(encoding="utf-8")


def _format_history_turns(turns: list[HistoryTurn]) -> str:
    """Format history turns into a readable string for the prompt."""
    if not turns:
        return "(No informative historical turns)"

    lines: list[str] = []
    for i, turn in enumerate(turns, 1):
        lines.append(f"Turn {i}:")
        lines.append(f"  Team: {turn.team.value}")
        lines.append(f"  Clue: \"{turn.clue.word}\" for {turn.clue.number}")
        lines.append(f"  Guesses: {list(turn.guesses)}")
        lines.append(
            f"  Result: {turn.correct_guesses}/{turn.intended_count} correct"
        )
        lines.append("")
    return "\n".join(lines)


def analyze_history(
    informative_turns: list[HistoryTurn],
    board_words: list[str],
) -> list[DangerEvidence]:
    """Use the LLM to infer danger scores from unresolved historical turns.

    Args:
        informative_turns: Filtered list of turns that were NOT fully
            successful (from ``history_filter``).
        board_words: List of unrevealed words currently on the board.

    Returns:
        List of ``DangerEvidence``, one per board word.
        Words with no historical danger will have score 0.0.
    """
    if not informative_turns:
        # No history to analyze — return zero danger for all words.
        return [
            DangerEvidence(word=w.lower(), score=0.0, source_clue="", explanation="")
            for w in board_words
        ]

    template = _load_prompt_template()
    history_text = _format_history_turns(informative_turns)
    prompt = (
        template
        .replace("{history_turns}", history_text)
        .replace("{board_words}", str(board_words))
    )

    raw_result = llm_service.generate_json(prompt)

    # Build evidence from the LLM response.
    evidence: list[DangerEvidence] = []
    seen_words: set[str] = set()

    if isinstance(raw_result, list):
        for item in raw_result:
            word = item.get("word", "").strip().lower()
            if word and word not in seen_words:
                seen_words.add(word)
                evidence.append(
                    DangerEvidence(
                        word=word,
                        score=float(item.get("score", 0.0)),
                        source_clue=item.get("source_clue", ""),
                        explanation=item.get("explanation", ""),
                    )
                )

    # Ensure every board word has an entry.
    for bw in board_words:
        bw_lower = bw.strip().lower()
        if bw_lower not in seen_words:
            evidence.append(
                DangerEvidence(
                    word=bw_lower,
                    score=0.0,
                    source_clue="",
                    explanation="No connection to historical clues.",
                )
            )

    return evidence
