"""
Guessing pipeline — orchestrates the 5-step evidence-aggregation
pipeline for the Codenames guessing agent.

Pipeline steps:
    1. Semantic scoring    (EmbeddingTool — deterministic)
    2. Clue interpretation (ClueInterpreter — LLM skill)
    3. History filtering   (HistoryFilter — deterministic)
    4. History analysis    (HistoryAnalyzer — LLM skill)
    5. Evidence aggregation + selection (deterministic)
"""

from __future__ import annotations

from config import ASSOCIATION_WEIGHT, DANGER_WEIGHT, SEMANTIC_WEIGHT
from models.evidence import AggregatedEvidence, GuessResult
from models.game import Clue, HistoryTurn
from skills import clue_interpreter, history_analyzer
from tools import embedding_tool, history_filter, selector_tool


def run_pipeline(
    board_words: list[str],
    clue: Clue,
    history: list[HistoryTurn],
) -> GuessResult:
    """Execute the full guessing pipeline.

    Args:
        board_words: Unrevealed words currently on the board.
        clue: The current clue (word + number).
        history: Full game history (all previous turns).

    Returns:
        A ``GuessResult`` containing ranked guesses and full
        evidence breakdown.
    """
    # ── Step 1: Semantic Scoring ──────────────────────────────────
    print(f"  [1/5] Computing semantic similarity for clue '{clue.word}'...")
    semantic_evidence = embedding_tool.compute_semantic_scores(
        clue.word, board_words
    )
    semantic_map = {e.word.lower(): e.score for e in semantic_evidence}

    # ── Step 2: Clue Interpretation (LLM) ─────────────────────────
    print(f"  [2/5] Interpreting non-semantic associations via LLM...")
    association_evidence = clue_interpreter.interpret_clue(
        clue.word, board_words
    )
    association_map = {e.word.lower(): e.score for e in association_evidence}

    # ── Step 3: History Filtering ─────────────────────────────────
    print(f"  [3/5] Filtering {len(history)} history turns...")
    informative_turns = history_filter.filter_informative_turns(history)
    print(
        f"        -> {len(informative_turns)} informative turn(s) "
        f"(excluded {len(history) - len(informative_turns)} successful)"
    )

    # -- Step 4: History Analysis (LLM) ----------------------------
    if informative_turns:
        print(f"  [4/5] Analyzing {len(informative_turns)} informative turn(s) via LLM...")
        danger_evidence = history_analyzer.analyze_history(
            informative_turns, board_words
        )
    else:
        print(f"  [4/5] No informative history - skipping danger analysis.")
        danger_evidence = history_analyzer.analyze_history([], board_words)
    danger_map = {e.word.lower(): e.score for e in danger_evidence}

    # ── Step 5: Aggregate Evidence ────────────────────────────────
    print(f"  [5/5] Aggregating evidence (weights: "
          f"semantic={SEMANTIC_WEIGHT}, "
          f"association={ASSOCIATION_WEIGHT}, "
          f"danger=-{DANGER_WEIGHT})...")

    aggregated: list[AggregatedEvidence] = []
    for word in board_words:
        w = word.lower()
        sem = semantic_map.get(w, 0.0)
        assoc = association_map.get(w, 0.0)
        danger = danger_map.get(w, 0.0)

        # Weighted combination: danger is subtracted as a penalty.
        final = (
            SEMANTIC_WEIGHT * sem
            + ASSOCIATION_WEIGHT * assoc
            - DANGER_WEIGHT * danger
        )

        aggregated.append(
            AggregatedEvidence(
                word=word,
                semantic_score=sem,
                association_score=assoc,
                danger_score=danger,
                final_score=final,
            )
        )

    # ── Select top N ──────────────────────────────────────────────
    top_n = selector_tool.select_top_n(aggregated, clue.number)
    guesses = [e.word for e in top_n]

    # Sort all evidence by final score for the full breakdown.
    all_sorted = sorted(
        aggregated, key=lambda e: e.final_score, reverse=True
    )

    return GuessResult(
        guesses=guesses,
        all_evidence=all_sorted,
        clue_word=clue.word,
        clue_number=clue.number,
    )
