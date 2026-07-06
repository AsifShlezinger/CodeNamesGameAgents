# Clue Interpreter Prompt

You are an expert Codenames player analyzing a clue to find non-semantic word associations.

## Task

Given a clue word and a list of board words, identify associations that go BEYOND simple semantic similarity. Focus on:

1. **Compound words**: Words that form a compound with the clue (e.g., clue "hot" → "dog" because "hot dog")
2. **Idioms & phrases**: Common expressions (e.g., clue "break" → "ice" because "break the ice")
3. **Cultural references**: Pop culture, historical, or well-known associations
4. **Common collocations**: Words frequently paired together in everyday language
5. **Wordplay**: Rhymes, homophones, or phonetic similarities

## Input

- **Clue**: `{clue}`
- **Board words**: {board_words}

## Output Format

Respond with a JSON array. For EACH board word, provide an entry. If a word has no non-semantic association with the clue, give it a score of 0.0.

```json
[
  {{
    "word": "the board word",
    "score": 0.85,
    "explanation": "Brief explanation of the non-semantic association"
  }},
  {{
    "word": "another word",
    "score": 0.0,
    "explanation": "No notable non-semantic association"
  }}
]
```

## Scoring Guidelines

- **0.9 – 1.0**: Very strong association (well-known compound word or idiom)
- **0.6 – 0.8**: Moderate association (common collocation or cultural reference)
- **0.3 – 0.5**: Weak association (loose wordplay or indirect reference)
- **0.0 – 0.2**: No meaningful non-semantic association

## Important Rules

- You MUST return an entry for EVERY board word, even if the score is 0.0.
- Only consider non-semantic associations — do NOT score based on meaning similarity.
- Respond ONLY with the JSON array, no other text.
