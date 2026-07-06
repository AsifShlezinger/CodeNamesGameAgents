"""
Embedding tool — computes semantic similarity scores between a clue
and every board word using embeddings + cosine similarity.

This is a deterministic tool: given the same inputs and model, the
output is always identical.
"""

from __future__ import annotations

from models.evidence import SemanticEvidence
from services import embedding_service
from tools.similarity_tool import cosine_similarity


def compute_semantic_scores(
    clue: str,
    board_words: list[str],
) -> list[SemanticEvidence]:
    """Score every board word by semantic similarity to the clue.

    Steps:
        1. Embed the clue word.
        2. Embed all board words in a single batch.
        3. Compute cosine similarity between the clue and each word.
        4. Return sorted results (highest similarity first).

    Args:
        clue: The clue word given by the spymaster.
        board_words: List of unrevealed words on the board.

    Returns:
        List of ``SemanticEvidence`` sorted by score descending.
    """
    # Get embeddings.
    clue_embedding = embedding_service.get_embedding(clue)
    word_embeddings = embedding_service.get_embeddings(board_words)

    # Compute similarity for each word.
    evidence: list[SemanticEvidence] = []
    for word, word_emb in zip(board_words, word_embeddings):
        score = cosine_similarity(clue_embedding, word_emb)
        evidence.append(SemanticEvidence(word=word, score=score))

    # Sort by score descending.
    evidence.sort(key=lambda e: e.score, reverse=True)
    return evidence
