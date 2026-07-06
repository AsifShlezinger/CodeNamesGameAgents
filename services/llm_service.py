"""
LLM service — wraps the Google Generative AI (Gemini) API for
text generation and structured JSON output.
"""

from __future__ import annotations

import json
import re
from typing import Any

import google.generativeai as genai

from config import GOOGLE_API_KEY, LLM_MODEL_NAME

# ── Initialization ────────────────────────────────────────────────────
_configured = False


def _ensure_configured() -> None:
    """Configure the Gemini API key once."""
    global _configured
    if not _configured:
        if not GOOGLE_API_KEY:
            raise RuntimeError(
                "GOOGLE_API_KEY environment variable is not set. "
                "Please set it before running the pipeline."
            )
        genai.configure(api_key=GOOGLE_API_KEY)
        _configured = True


# ── Public API ────────────────────────────────────────────────────────

def generate(prompt: str) -> str:
    """Send a prompt to the LLM and return the raw text response.

    Args:
        prompt: The full prompt string.

    Returns:
        The model's text response.
    """
    _ensure_configured()
    model = genai.GenerativeModel(LLM_MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text


def generate_json(prompt: str) -> Any:
    """Send a prompt to the LLM and parse the response as JSON.

    The function extracts JSON from the response even if the model
    wraps it in markdown code fences (```json ... ```).

    Args:
        prompt: The full prompt string.  Should instruct the model
                to respond with valid JSON.

    Returns:
        The parsed JSON object (typically a list or dict).

    Raises:
        ValueError: If the response cannot be parsed as JSON.
    """
    raw = generate(prompt)
    return _extract_json(raw)


def _extract_json(text: str) -> Any:
    """Extract and parse JSON from a potentially markdown-wrapped response.

    Handles three cases:
    1. Raw JSON string
    2. JSON wrapped in ```json ... ``` fences
    3. JSON wrapped in ``` ... ``` fences (no language tag)
    """
    # Try direct parse first.
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code fences.
    pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Last resort: find the first [ or { and try to parse from there.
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
