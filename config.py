"""
Central configuration for the Codenames guessing agent.

All tunable parameters, model names, weights, and paths are defined here
so they can be adjusted without touching pipeline code.
"""

import os
from pathlib import Path

# ── Project Paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "skills" / "prompts"
GAME_RUNS_DIR = PROJECT_ROOT / "game_runs"

# ── Embedding Model ───────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ── LLM Configuration ────────────────────────────────────────────────
LLM_MODEL_NAME = "gemini-2.0-flash"
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")

# ── Evidence Aggregation Weights ──────────────────────────────────────
# These weights control how the three evidence sources are combined.
# Semantic has the highest weight since embeddings are the most reliable
# signal.  Association weight is also strong to capture compound words
# and idioms.  Danger weight is negative (subtracted) and intentionally
# lower so history doesn't dominate unless semantic signals are weak.
SEMANTIC_WEIGHT = 0.50
ASSOCIATION_WEIGHT = 0.35
DANGER_WEIGHT = 0.15   # Applied as a penalty (subtracted during aggregation)

# ── Prompt Templates ──────────────────────────────────────────────────
CLUE_INTERPRETER_PROMPT = PROMPTS_DIR / "clue_interpreter.md"
HISTORY_ANALYZER_PROMPT = PROMPTS_DIR / "history_analyzer.md"
