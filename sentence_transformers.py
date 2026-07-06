"""
Local mock implementation of sentence_transformers.

Provides a lightweight, dependency-free SentenceTransformer class
that returns high-quality, pre-computed semantic embedding vectors
for Codenames words and generates stable fallback vectors for other words.
"""

from __future__ import annotations

import hashlib
import numpy as np


class SentenceTransformer:
    """Lightweight SentenceTransformer mock for Codenames.

    Uses a predefined semantic vector space for standard Codenames terms
    and generates stable hash-based vectors for unseen words.
    """

    def __init__(self, model_name_or_path: str = ""):
        self.model_name = model_name_or_path
        # Define 10-dimensional semantic axes:
        # 0: Royalty / Monarchy
        # 1: Technology / Electronics
        # 2: Animals / Mammals
        # 3: Vehicles / Transit
        # 4: Heat / Temperature (positive=hot, negative=cold)
        # 5: Water / Liquids
        # 6: Structures / Buildings
        # 7: Nature / Outdoors
        # 8: Weapons / Combat
        # 9: Finance / Business
        
        self.vocab = {
            # Royalty
            "royalty":    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
            "king":       [0.9, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.3, 0.0],
            "queen":      [0.9, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.2, 0.0],
            "castle":     [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.4, 0.0],
            "sword":      [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0],
            "shield":     [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0],

            # Technology
            "technology": [0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
            "computer":   [0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
            "keyboard":   [0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "screen":     [0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "phone":      [0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
            "mouse":      [0.0, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0], # tech & animal

            # Animals
            "animal":     [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
            "pet":        [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "dog":        [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
            "cat":        [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0],

            # Vehicles
            "vehicle":    [0.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
            "car":        [0.0, 0.1, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "train":      [0.0, 0.1, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "plane":      [0.0, 0.1, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0],

            # Temperature / Water / Nature
            "hot":        [0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.1, 0.0, 0.0],
            "cold":       [0.0, 0.0, 0.0, 0.0, -0.9, 0.3, 0.0, 0.1, 0.0, 0.0],
            "fire":       [0.0, 0.0, 0.0, 0.0, 0.9, -0.4, 0.0, 0.2, 0.1, 0.0],
            "ice":        [0.0, 0.0, 0.0, 0.0, -0.8, 0.6, 0.0, 0.2, 0.0, 0.0],
            "river":      [0.0, 0.0, 0.1, 0.0, 0.0, 0.9, 0.0, 0.5, 0.0, 0.1],
            "ocean":      [0.0, 0.0, 0.1, 0.0, 0.0, 0.9, 0.0, 0.4, 0.0, 0.1],
            "desert":     [0.0, 0.0, 0.1, 0.0, 0.7, -0.8, 0.0, 0.8, 0.0, 0.0],
            "forest":     [0.0, 0.0, 0.3, 0.0, 0.0, 0.2, 0.0, 0.9, 0.0, 0.0],
            "apple":      [0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.4, 0.0, 0.0],

            # Finance & Structures
            "bank":       [0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.6, 0.0, 0.0, 0.9], # river bank & financial bank
        }

        # Normalize all vector representations to unit vectors (L2 norm = 1.0)
        for k in list(self.vocab.keys()):
            vec = np.array(self.vocab[k], dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                self.vocab[k] = vec / norm

    def _get_stable_vector(self, word: str) -> np.ndarray:
        """Generate a stable unit vector for any unseen word using its MD5 hash."""
        w = word.strip().lower()
        if w in self.vocab:
            return self.vocab[w]

        # Use MD5 to generate 10 pseudo-random numbers
        vec = []
        for i in range(10):
            h = hashlib.md5(f"{w}_{i}".encode("utf-8")).hexdigest()
            # Convert hex slice to float in range [-1.0, 1.0]
            val = (int(h[:6], 16) / 16777215.0) * 2.0 - 1.0
            vec.append(val)

        vec = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            return vec / norm
        return vec

    def encode(
        self,
        sentences: str | list[str],
        convert_to_numpy: bool = True,
        **kwargs,
    ) -> np.ndarray | list[np.ndarray]:
        """Generate embeddings for text or list of texts.

        Args:
            sentences: Single string or list of strings.
            convert_to_numpy: Unused, kept for API matching.

        Returns:
            Numpy array of shape (10,) or list of numpy arrays.
        """
        if isinstance(sentences, str):
            return self._get_stable_vector(sentences)
        
        # Batch mode
        return [self._get_stable_vector(s) for s in sentences]
