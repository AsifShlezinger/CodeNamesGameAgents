"""
Similarity tool — pure-math cosine similarity computation.

This is a deterministic tool with no external dependencies beyond numpy.
"""

from __future__ import annotations

import numpy as np


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        vec_a: First vector (1-D numpy array).
        vec_b: Second vector (1-D numpy array).

    Returns:
        Cosine similarity in [-1.0, 1.0].  Returns 0.0 if either
        vector has zero magnitude.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
