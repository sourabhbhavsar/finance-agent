<div align="center">

# 💸 Personal Finance Analyst Agent

**A local-first AI agent that answers questions about your spending with exact numbers, tested answers and safe write actions.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen3%204B-black)
![DuckDB](https://img.shields.io/badge/data-DuckDB%20%2B%20SQLite-FFF000?logo=duckdb&logoColor=black)
![Pydantic](https://img.shields.io/badge/validation-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/progress-5%20of%209%20milestones-orange)

*Everything runs on your machine. Your financial data never leaves it.*

</div>

---

## ✨ The big idea

> **The model decides what to look up. Code computes the numbers.**

LLMs are bad at arithmetic and good at language. So the model never does math: it picks a tool, deterministic Python runs the query, and the model turns the small, exact result into an answer.

```
 "How much did I spend on food in October?"
                  │
                  ▼
        ┌──────────────────┐   tool call    ┌───────────────────┐
        │  Local LLM       │ ─────────────▶ │  Tools (validated │
        │  (Ollama, Qwen3) │                │  by Pydantic)     │
        │                  │ ◀───────────── │  analytics.py     │
        └──────────────────┘  exact result  └─────────┬─────────┘
                  │                                   │
                  ▼                                   ▼
          natural-language answer              DuckDB over CSVs
                                               SQLite for categories
```

## 🗺️ Progress

| # | Milestone | Status |
|---|-----------|:------:|
| 1 | Data setup | ✅ |
| 2 | Plain-code analytics | ✅ |
| 3 | LLM categorization with evals | ✅ |
| 4 | Hand-built agent loop | ✅ |
| 5 | Question-answer evals | ✅ |
| 6 | MCP server for the data layer | ⏳ |
| 7 | Rebuild in LangGraph with state | ⏳ |
| 8 | Human approval for write actions | ⏳ |
| 9 | Prompt-injection test | ⏳ |

## 📊 Results so far

**Categorization accuracy** (664 transactions, 44 unique descriptions, `qwen3:4b-instruct`):

| Prompt | Accuracy | Notes |
|--------|---------:|-------|
| `v1` | 72.3% | First attempt, 13 mistakes |
| `v2` | 94.9% | 3 mistakes |
| `v3` | **98.2%** | 1 mistake |

**Agent question-answer eval** (ground truth computed directly from the data):

| Run | Cases | Success | Right tool | Right args |
|-----|------:|--------:|-----------:|-----------:|
| Baseline (`v1` prompt, first tool descriptions) | 28 | 89.3% | 96.4% | 92.9% |
| After tool-description fixes (`v1` and `v2` prompts) | 25 | **92.0%** | 100% | 96.0% |

The two runs use different case sets (28 vs 25), so treat the comparison as a trend, not an exact like-for-like number.

Result files live in [`evals/results/`](evals/results/).

---

## 🧠 What I've learned

### Milestone 1: Data setup
- **Your agent is only as good as its data.** Most failures in data agents start as bad data, not bad prompts.
- DuckDB can query CSVs in place, with no load step.
- Real bank exports are messy, so a **merchant-name normalizer** collapses variants of the same merchant before anything else runs.
- Real data stays out of Git (`data/real/` is ignored). Only a **synthetic data generator** and its output are committed.

### Milestone 2: Plain-code analytics
- **Deterministic code does the math; the model never computes numbers.**
- Functions return **small, exact results**, not raw rows, so they fit in a model's context and can't be misread.
- Covered: spend by category and month, top merchants, recurring-charge detection, month-over-month change.
- Every function has a pytest unit test.

### Milestone 3: LLM categorization with evals
- **Structured output:** the model must return JSON that **Pydantic** validates, with retries on failure.
- Categories are written to **SQLite**. This was the first real need for a database, because I was now writing data.
- **Evals first:** a hand-labelled set (`data/synthetic/labels.csv`) turns "this prompt feels better" into a number.
- **Prompt iteration against a metric:** `v1` → `v2` → `v3` took accuracy from 72% to 98%, and each change was measured.
- Small models are noisy. That is the point of measuring them.
- **Prompts live in files** (`prompts/`), not buried in code, so changes show up in diffs.
- Classifying each *unique* description once, then fanning out to all transactions, is much cheaper than classifying every row.

### Milestone 4: Hand-built agent loop
- **The agent loop** is `call model → run tool → append result → repeat`, with a step limit. Writing it by hand shows there is no magic.
- **A tool is a name, a description, an argument schema and a function.** The model only sees the first three, so the **description is the most important text** in the tool.
- Small models **mis-call tools**: wrong tool, wrong arguments, invented parameters. The fixes that worked were:
  - clearer tool descriptions,
  - strict argument validation (`extra="forbid"`),
  - **error messages the model can act on**, so it can correct itself instead of failing.
- `execute_tool()` is the **trust boundary** between untrusted model output and my code.

### Milestone 5: Question-answer evals
- **End-to-end evals with ground truth:** expected answers are computed from the data with plain code, not written by hand.
- Metrics beyond pass/fail: right tool, right arguments, final answer, step count, tool errors, time.
- **Regression testing:** one command prints a pass rate. It gets re-run after every later milestone so nothing silently gets worse.
- Evals are how I found that a better tool description beat a better prompt.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com) with a tool-capable model.

```bash
# 1. Pull a model
ollama pull qwen3:4b-instruct

# 2. Set up the environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 3. Generate synthetic data (no real data needed)
python scripts/generate_synthetic_data.py

# 4. Run the tests
pytest

# 5. Talk to the agent
python -m finance.agent
```

The categorization and agent evals live in `src/finance/evals/`.

## 📁 Project layout

```
├── data/
│   ├── synthetic/      # generated CSVs + hand labels (committed)
│   ├── real/           # your real exports (git-ignored)
│   └── derived/        # SQLite/DuckDB outputs (git-ignored)
├── prompts/            # versioned prompt files
├── scripts/            # synthetic data generator
├── src/finance/
│   ├── data.py         # loading and merchant normalization
│   ├── ingest.py       # CSV ingest
│   ├── analytics.py    # deterministic analytics functions
│   ├── categorize.py   # LLM categorization (Pydantic-validated)
│   ├── store.py        # SQLite storage
│   ├── agent/          # tools, agent loop, CLI
│   └── evals/          # categorization + agent evals
├── evals/results/      # recorded eval runs
└── tests/              # pytest suite
```

## 🧭 Principles

- Models decide what to look up; code computes the numbers.
- Start read-only. Add writes only with approval.
- Every change gets re-scored against the eval set.
- Real financial data never goes into Git.
- Prompts live in files, so changes show up in diffs.

## 🔜 Up next

- **6. MCP server:** expose the analytics as read-only MCP tools and resources, and test with the MCP Inspector.
- **7. LangGraph:** explicit state, a SQLite checkpointer, and a step that verifies every number in the answer.
- **8. Human approval:** an `update_category` write tool that pauses for a yes/no.
- **9. Prompt injection:** a hostile transaction description as a permanent regression test.

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
