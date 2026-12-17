"""Milestone 3: LLM categorization of a transaction description.

WHERE THIS FITS
  ingest.py / evals/categorization.py  ->  categorize.py (this file)  ->  Ollama (local model)
  This file knows how to ask the model for ONE category and how to check the answer. It does not
  know about files, databases or the agent. Callers (ingest, evals) decide what to categorize and
  where results are stored.

Design notes
- The model returns JSON that is validated against a Pydantic schema (only known categories allowed).
- If the reply is invalid, we show the model its error and retry a limited number of times.
- The chat call is injected (`chat_fn`), so tests can use a fake and never need Ollama running.
- Prompts live in prompts/*.txt so changes show up in Git diffs.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ValidationError

# parents[2] = project root; prompts live in agent/prompts/
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


class Category(str, Enum):
    """The only categories the model may choose from. Inheriting from `str` makes each member
    behave like its text value, which lets Pydantic turn it into a JSON-schema "enum"."""
    GROCERIES = "Groceries"
    DINING = "Dining"
    TRANSPORT = "Transport"
    SHOPPING = "Shopping"
    SUBSCRIPTIONS = "Subscriptions"
    UTILITIES = "Utilities"
    RENT = "Rent"
    HEALTH = "Health"
    ENTERTAINMENT = "Entertainment"
    TRAVEL = "Travel"
    INCOME = "Income"
    TRANSFER = "Transfer"
    OTHER = "Other"


# Plain list of the category names, used in prompts, error messages and validation elsewhere.
CATEGORIES = [c.value for c in Category]


class CategoryResult(BaseModel):
    """The shape of a valid model reply: {"category": "<one of the Category values>"}.

    Pydantic does two jobs with this class:
      1. model_json_schema()      -> the schema we send to Ollama so it constrains the model's output
      2. model_validate_json(...) -> checks the model's reply and rejects anything else
    """
    category: Category


# The signature of a "chat function": (model name, messages, JSON schema) -> raw text reply.
# Declaring it as a type lets us swap the real Ollama call for a fake one in tests.
ChatFn = Callable[[str, list, dict], str]


def ollama_chat(model: str, messages: list, schema: dict) -> str:
    """Default chat function: call a local Ollama model with structured (JSON-schema) output.

    format=schema tells Ollama to only produce JSON matching the schema.
    temperature=0 makes the output as repeatable as possible (important for evals).
    """
    import ollama   # imported here so tests and tools that never call Ollama do not need it loaded

    response = ollama.chat(model=model, messages=messages, format=schema, options={"temperature": 0})
    return response["message"]["content"]


def load_prompt(version: str) -> str:
    """Read prompts/categorize_<version>.txt and insert the category list where {categories} appears."""
    path = PROMPT_DIR / f"categorize_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"No prompt file {path}")
    return path.read_text().replace("{categories}", ", ".join(CATEGORIES))


@dataclass
class Outcome:
    """The result of categorizing one description."""
    category: str | None   # None if the model never produced a valid answer
    attempts: int          # 1 = valid on the first try; more means we had to retry
    error: str | None = None   # the last validation error, if we gave up


def categorize_description(description: str, *, model: str, prompt_version: str = "v1",
                           chat_fn: ChatFn = ollama_chat, max_retries: int = 2) -> Outcome:
    """Categorize one raw bank description. Retries with feedback when the reply is invalid.

    Flow: build messages -> ask the model -> validate -> on failure add the model's bad reply and our
    error message to the conversation and ask again (up to max_retries more times).
    """
    schema = CategoryResult.model_json_schema()
    # The whole conversation is just this list. The model is stateless, so on a retry we send the
    # list again with the failed attempt appended.
    messages = [
        {"role": "system", "content": load_prompt(prompt_version)},
        {"role": "user", "content": f"Transaction description: {description}"},
    ]
    last_error = None
    for attempt in range(1, max_retries + 2):       # first try + max_retries retries
        text = chat_fn(model, messages, schema)
        try:
            # Raises ValidationError for bad JSON AND for a category that is not in the enum.
            result = CategoryResult.model_validate_json(text)
            return Outcome(result.category.value, attempt)
        except ValidationError as exc:
            last_error = exc.errors()[0]["msg"]
            # Show the model what it said and what was wrong, then loop to ask again.
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": (
                    f"That reply was invalid ({last_error}). Reply with JSON only, "
                    f'like {{"category": "<one of: {", ".join(CATEGORIES)}>"}}.')},
            ]
    return Outcome(None, max_retries + 1, last_error)   # every attempt failed validation
