"""
Clue Interpreter skill — LLM-based detection of non-semantic
word associations.

This skill detects compound words, idioms, cultural references,
and lexical associations that embedding-based similarity cannot
capture (e.g., clue "hot" strongly relates to "dog" via "hot dog").
"""

from __future__ import annotations

from pathlib import Path

from config import CLUE_INTERPRETER_PROMPT
from models.evidence import AssociationEvidence
from services import llm_service


def _load_prompt_template() -> str:
    """Load the clue interpreter prompt template from disk."""
    return CLUE_INTERPRETER_PROMPT.read_text(encoding="utf-8")


def interpret_clue(
    clue: str,
    board_words: list[str],
) -> list[AssociationEvidence]:
    """Use the LLM to find non-semantic associations between the clue
    and each board word.

    Args:
        clue: The clue word given by the spymaster.
        board_words: List of unrevealed words on the board.

    Returns:
        List of ``AssociationEvidence``, one per board word.
        Words with no association will have score 0.0.
    """
    template = _load_prompt_template()
    prompt = template.replace("{clue}", clue).replace(
        "{board_words}", str(board_words)
    )

    raw_result = llm_service.generate_json(prompt)

    # Build evidence from the LLM response.
    evidence: list[AssociationEvidence] = []
    seen_words: set[str] = set()

    if isinstance(raw_result, list):
        for item in raw_result:
            word = item.get("word", "").strip().lower()
            if word and word not in seen_words:
                seen_words.add(word)
                evidence.append(
                    AssociationEvidence(
                        word=word,
                        score=float(item.get("score", 0.0)),
                        explanation=item.get("explanation", ""),
                    )
                )

    # Ensure every board word has an entry, even if the LLM missed it.
    for bw in board_words:
        bw_lower = bw.strip().lower()
        if bw_lower not in seen_words:
            evidence.append(
                AssociationEvidence(
                    word=bw_lower,
                    score=0.0,
                    explanation="No non-semantic association detected.",
                )
            )

    return evidence
