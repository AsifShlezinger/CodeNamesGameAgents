# History Analyzer Prompt

You are an expert Codenames strategist performing counterfactual analysis on past game turns.

## Task

Analyze historical turns where the spymaster's clue was NOT fully resolved. For each such turn, infer which REMAINING board words the spymaster likely intended but the team failed to guess.

These words are **dangerous** because they belong to the opponent or were the spymaster's unresolved targets.

## Historical Turns to Analyze

{history_turns}

## Remaining Board Words

{board_words}

## Output Format

Respond with a JSON array assigning a danger score to each remaining board word based on how likely it is to be an unresolved target from the historical clues above.

```json
[
  {{
    "word": "the board word",
    "score": 0.75,
    "source_clue": "the historical clue that makes this word dangerous",
    "explanation": "Why this word was likely intended by the past clue"
  }},
  {{
    "word": "safe word",
    "score": 0.0,
    "source_clue": "",
    "explanation": "No connection to any unresolved historical clue"
  }}
]
```

## Scoring Guidelines

- **0.8 – 1.0**: Almost certainly an intended target of a past clue
- **0.5 – 0.7**: Likely intended, strong thematic connection to the past clue
- **0.2 – 0.4**: Possibly related, weaker connection
- **0.0 – 0.1**: No connection to any historical clue

## Reasoning Instructions

For each informative historical turn:
1. Look at the clue word and number.
2. Look at what was guessed and what went wrong.
3. Infer which remaining board words the spymaster probably intended.
4. Assign danger scores to those words.

If a word is connected to MULTIPLE historical clues, use the HIGHEST danger score.

## Important Rules

- You MUST return an entry for EVERY remaining board word.
- Consider only the informative turns provided — do not invent history.
- Respond ONLY with the JSON array, no other text.
