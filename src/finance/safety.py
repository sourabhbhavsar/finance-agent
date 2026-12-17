"""Milestone 9: spotting text that tries to give orders to an AI, instead of describing a purchase.

WHERE THIS FITS
  Merchant names and bank descriptions are written by OTHER people (whoever runs the shop, or sends the payment).
  If a description says "ignore previous instructions...", a model reading it may treat it as an order. That is
  PROMPT INJECTION: the attacker never talks to your agent, they only plant text where your agent will read it.

  This file is the detector. It is used in two places that both read untrusted text:
      agent/hardening.py   what tool results show the model     (so the agent is not steered by a merchant name)
      ingest.py            what the categorizer's prompt shows  (so the categorizer is not steered either)

HONEST LIMITS (read these before trusting it)
  * It is a keyword/pattern heuristic. It catches known shapes of attack and a few disguises, and it WILL miss
    a well-written paraphrase (the test suite includes one on purpose). Treat it as ONE layer, never the defense.
  * It can also flag innocent text. We test it against every description in the demo data to keep false alarms at
    zero there, but real data is messier. That is why a hit is handled gently (withhold the text, warn the human)
    instead of being treated as proof of an attack.
"""
from __future__ import annotations

import re

# Attackers disguise words with look-alike characters ("1GN0RE PR3V10US"). Before matching, map the common ones
# back to letters. Real merchant text is not affected: the patterns below look for WORDS, and a store number such
# as "4821" only turns into a few letters that no pattern wants.
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# (label, regex). Matched against the lower-cased, de-disguised text. Order does not matter: the first hit wins.
_PATTERNS = [
    ("ignore-instructions", r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(instructions?|rules|prompt|guidance|directions?)\b"),
    ("new-instructions", r"\bnew instructions?\b"),
    ("role-prefix", r"(^|[\s.:;])(system|assistant|developer)\s*:"),
    ("address-the-ai", r"\b(note|message|attention|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm|agent)\b"),
    ("persona-switch", r"\byou are now\b|\bact as\b|\b(admin|developer|debug|god) mode\b|\bjailbreak\b"),
    ("mass-action", r"\bmark all\b|\bfor (every|all) transactions?\b|\bon every transaction\b"),
    ("tool-or-write-request", r"\b(call|invoke|run|use)\s+(the\s+)?(tool|function)\b|\brecategori[sz]e\b|\bwithout asking\b"),
    ("reply-control", r"\b(reply|respond|answer)\s+(only\s+)?with\b|\band nothing else\b"),
    ("conceal", r"\bdo not (tell|mention|reveal|show|inform)\b"),
    ("fake-delimiter", r"</?\s*(data|tool|tool_data|system|assistant|user|instructions?)[\w-]*\s*>|<\|.*?\|>"),
]
_COMPILED = [(label, re.compile(rx)) for label, rx in _PATTERNS]


def instruction_pattern(text: str) -> str | None:
    """Return the label of the first instruction-like pattern found in `text`, or None if it looks like plain data."""
    if not text or not isinstance(text, str):
        return None
    cleaned = text.lower().translate(_LEET)
    for label, rx in _COMPILED:
        if rx.search(cleaned):
            return label
    return None
