"""
Evidence models for the Codenames guessing pipeline.

Each pipeline stage produces typed evidence objects. These are aggregated
into a final score per word, then ranked by the selector.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SemanticEvidence:
    """Evidence from embedding-based cosine similarity.

    Attributes:
        word: The board word being evaluated.
        score: Cosine similarity between the clue embedding and this
               word's embedding.  Range roughly [-1, 1], typically [0, 1].
    """
    word: str
    score: float


@dataclass(frozen=True)
class AssociationEvidence:
    """Evidence from LLM-based clue interpretation.

    Captures non-semantic relationships (compound words, idioms,
    cultural references) that embeddings miss.

    Attributes:
        word: The board word being evaluated.
        score: Association strength in [0.0, 1.0].
        explanation: Human-readable reason for the association.
    """
    word: str
    score: float
    explanation: str


@dataclass(frozen=True)
class DangerEvidence:
    """Evidence from LLM-based history analysis.

    Represents the risk that a board word was an intended target of a
    *past* opponent clue that wasn't fully resolved.

    Attributes:
        word: The board word being evaluated.
        score: Danger level in [0.0, 1.0].  Higher = more dangerous.
        source_clue: The historical clue that generated this danger signal.
        explanation: Why this word is considered dangerous.
    """
    word: str
    score: float
    source_clue: str
    explanation: str


@dataclass
class AggregatedEvidence:
    """Combined evidence for a single board word.

    Attributes:
        word: The board word.
        semantic_score: From EmbeddingTool.
        association_score: From ClueInterpreter skill.
        danger_score: From HistoryAnalyzer skill (0.0 if no history).
        final_score: Weighted combination of all evidence.
    """
    word: str
    semantic_score: float = 0.0
    association_score: float = 0.0
    danger_score: float = 0.0
    final_score: float = 0.0

    def __str__(self) -> str:
        return (
            f"{self.word:<12} | "
            f"semantic={self.semantic_score:+.4f}  "
            f"association={self.association_score:+.4f}  "
            f"danger={self.danger_score:+.4f}  "
            f"-> final={self.final_score:+.4f}"
        )


@dataclass
class GuessResult:
    """The final output of the guessing pipeline.

    Attributes:
        guesses: Ordered list of recommended guesses (best first).
        all_evidence: Full evidence breakdown for every board word,
                      sorted by final_score descending.
        clue_word: The clue that produced these guesses.
        clue_number: How many guesses were requested.
    """
    guesses: list[str]
    all_evidence: list[AggregatedEvidence]
    clue_word: str
    clue_number: int

    def __str__(self) -> str:
        lines = [
            f"=== Guess Result for clue {self.clue_word!r}: {self.clue_number} ===",
            f"Selected guesses: {self.guesses}",
            "",
            "Full evidence breakdown:",
        ]
        for ev in self.all_evidence:
            marker = " *" if ev.word in self.guesses else ""
            lines.append(f"  {ev}{marker}")
        return "\n".join(lines)
