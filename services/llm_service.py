"""
LLM service — wraps the Google GenAI (Gemini) API for
text generation and structured JSON output.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from config import GOOGLE_API_KEY, LLM_MODEL_NAME

# ── Initialization and Client Setup ───────────────────────────────────
_client = None
_use_fallback = False


def _get_client() -> Any:
    """Lazy-initialize and return the GenAI client.

    If GOOGLE_API_KEY is not set, prints a warning and enables mock fallback.
    """
    global _client, _use_fallback
    if _client is None and not _use_fallback:
        api_key = GOOGLE_API_KEY or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print(
                "\n[WARNING] GOOGLE_API_KEY or GEMINI_API_KEY is not set in environment.\n"
                "          Running with local mock/heuristic LLM fallback for demonstration.\n"
            )
            _use_fallback = True
            return None

        try:
            from google import genai
            _client = genai.Client(api_key=api_key)
        except Exception as e:
            print(
                f"\n[WARNING] Failed to initialize Google GenAI Client: {e}\n"
                "          Running with local mock/heuristic LLM fallback for demonstration.\n"
            )
            _use_fallback = True

    return _client


# ── Smart Mock Fallback Generator ─────────────────────────────────────

def _generate_mock_response(prompt: str) -> str:
    """Generates a realistic mock response for demo purposes when LLM is unavailable."""
    prompt_lower = prompt.lower()

    # 1. Clue Interpreter Skill
    if "clue interpreter" in prompt_lower or "non-semantic association" in prompt_lower:
        # Extract clue from prompt
        clue = "royalty"
        clue_match = re.search(r"-\s*\*\*clue\*\*:\s*\"?(\w+)\"?", prompt_lower)
        if clue_match:
            clue = clue_match.group(1)

        # Extract words list
        words = []
        words_match = re.search(r"-\s*\*\*board words\*\*:\s*\[(.*?)\]", prompt_lower)
        if words_match:
            words = [w.strip().strip("'\"").lower() for w in words_match.group(1).split(",")]

        mock_data = []
        for word in words:
            word_clean = word.strip()
            score = 0.0
            explanation = "No notable non-semantic association"

            if clue == "royalty":
                if word_clean == "king":
                    score = 0.95
                    explanation = "Direct male royal title."
                elif word_clean == "queen":
                    score = 0.95
                    explanation = "Direct female royal title."
                elif word_clean == "castle":
                    score = 0.70
                    explanation = "A castle is a fortified residence for royalty."
                elif word_clean == "sword":
                    score = 0.40
                    explanation = "Swords are weapons associated with royal knights."
                elif word_clean == "shield":
                    score = 0.40
                    explanation = "Shields are armor pieces associated with royal knights."
            elif clue == "hot":
                if word_clean == "dog":
                    score = 0.95
                    explanation = "Forms the common compound word 'hot dog'."
                elif word_clean == "fire":
                    score = 0.85
                    explanation = "Fire is physically hot."
                elif word_clean == "ice":
                    score = 0.10
                    explanation = "Opposite antonym collocation."
                elif word_clean == "cold":
                    score = 0.10
                    explanation = "Opposite antonym collocation."

            mock_data.append({
                "word": word_clean,
                "score": score,
                "explanation": explanation
            })
        return json.dumps(mock_data)

    # 2. History Analyzer Skill
    elif "history analyzer" in prompt_lower or "counterfactual" in prompt_lower:
        # Extract board words
        words = []
        # Find remaining words array
        words_match = re.findall(r"\[([^\]]+)\]", prompt)
        if words_match:
            # The last match is usually board_words
            words = [w.strip().strip("'\"").lower() for w in words_match[-1].split(",")]

        mock_data = []
        for word in words:
            word_clean = word.strip()
            score = 0.0
            source_clue = ""
            explanation = "No connection to unresolved historical clues."

            if "technology" in prompt_lower:
                if word_clean in ("keyboard", "screen"):
                    score = 0.80
                    source_clue = "technology"
                    explanation = "Unresolved computer peripheral from technology clue."
                elif word_clean == "phone":
                    score = 0.70
                    source_clue = "technology"
                    explanation = "Unresolved electronic device from technology clue."

            mock_data.append({
                "word": word_clean,
                "score": score,
                "source_clue": source_clue,
                "explanation": explanation
            })
        return json.dumps(mock_data)

    # Default fallback JSON
    return "[]"


# ── Public API ────────────────────────────────────────────────────────

def generate(prompt: str) -> str:
    """Send a prompt to the LLM and return the raw text response.

    Args:
        prompt: The full prompt string.

    Returns:
        The model's text response.
    """
    client = _get_client()
    if _use_fallback or client is None:
        return _generate_mock_response(prompt)

    try:
        response = client.models.generate_content(
            model=LLM_MODEL_NAME,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        print(f"\n[WARNING] Gemini API call failed: {e}. Falling back to mock generator.\n")
        return _generate_mock_response(prompt)


def generate_json(prompt: str) -> Any:
    """Send a prompt to the LLM and parse the response as JSON.

    The function extracts JSON from the response even if the model
    wraps it in markdown code fences.

    Args:
        prompt: The prompt string.

    Returns:
        The parsed JSON object.
    """
    raw = generate(prompt)
    return _extract_json(raw)


def _extract_json(text: str) -> Any:
    """Extract and parse JSON from a response."""
    # Try direct parse
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting markdown fences
    pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Find [ or {
    for start_char, end_char in [("[", "]"), ("{", "}")]:
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise ValueError(
        f"Could not extract valid JSON from LLM response:\n{text[:500]}"
    )
