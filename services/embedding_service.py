"""
Embedding service — wraps sentence-transformers for generating
text embeddings.

Uses the lightweight ``all-MiniLM-L6-v2`` model by default.
The model is loaded lazily and cached as a module-level singleton
so subsequent calls are fast.
"""

from __future__ import annotations

from typing import Optional
from sentence_transformers import SentenceTransformer

import numpy as np

from config import EMBEDDING_MODEL_NAME

# Module-level cache for the model instance.
_model_instance = None


def _get_model():
    """Lazy-load and cache the SentenceTransformer model."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model_instance


def get_embedding(text: str) -> np.ndarray:
    """Compute the embedding vector for a single text string.

    Args:
        text: The input text to embed.

    Returns:
        A 1-D numpy array representing the text embedding.
    """
    model = _get_model()
    return model.encode(text, convert_to_numpy=True)


def get_embeddings(texts: list[str]) -> list[np.ndarray]:
    """Compute embedding vectors for a batch of text strings.

    This is more efficient than calling ``get_embedding`` in a loop
    because the model can batch the computation.

    Args:
        texts: List of input texts to embed.

    Returns:
        List of 1-D numpy arrays, one per input text.
    """
    model = _get_model()
    embeddings = model.encode(texts, convert_to_numpy=True)
    return [embeddings[i] for i in range(len(texts))]
