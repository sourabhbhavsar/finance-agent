<div align="center">

# 💸 Personal Finance Analyst Agent

**A local-first AI agent that answers questions about your spending with exact numbers, tested answers and safe write actions.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen3%204B-black)
![DuckDB](https://img.shields.io/badge/data-DuckDB%20%2B%20SQLite-FFF000?logo=duckdb&logoColor=black)
![Pydantic](https://img.shields.io/badge/validation-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)
![MCP](https://img.shields.io/badge/protocol-MCP-6E56CF)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1C3C3C)
![Status](https://img.shields.io/badge/progress-8%20of%209%20milestones-orange)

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
| 6 | MCP server and client | ✅ (resources to add) |
| 7 | LangGraph with state | 🚧 (verify step to add) |
| 8 | Human approval for writes | ✅ |
| 9 | Prompt-injection test | ⏳ |

## 📊 Results

**Categorization** (664 transactions, 44 unique descriptions): prompt `v1` **72.3%** → `v2` **94.9%** → `v3` **98.2%**.

**Question-answer eval** (ground truth computed from the data). Milestones 6 and 7 were rebuilds, so the goal was *no change*, and the numbers show it:

| Run | Cases | Success | Right tool | Right args | Avg time |
|-----|------:|--------:|-----------:|-----------:|---------:|
| First baseline (`v1`) | 28 | 89.3% | 96.4% | 92.9% | 1.77 s |
| After tool-description fixes | 25 | 92.0% | 100% | 96.0% | 1.43 s |
| In-process tools (`v2`) | 28 | 89.3% | 100% | 96.4% | 1.86 s |
| Tools via MCP (`v2`) | 28 | 89.3% | 100% | 96.4% | 1.94 s |
| LangGraph loop (`v2`) | 28 | 89.3% | 100% | 96.4% | 1.86 s |

The 25-case row used a different case set, so compare it as a trend. Pass rates for the two write cases (milestone 8) are not recorded yet. Result files are in [`evals/results/`](evals/results/).

---

## 🧠 Milestone by milestone

Each section lists the **files added**, the **files changed**, the **major change**, and what I **learned**, so the project can be read in order.

### 1. Data setup
**Added:** `src/finance/data.py`, `scripts/generate_synthetic_data.py`, `data/synthetic/{checking,credit_card}.csv`, `.gitignore`
**Major change:** two differently formatted CSVs become one unified `transactions` view in DuckDB, with a merchant-name normalizer.

- Your agent is only as good as its data. Most failures in data agents start as bad data, not bad prompts.
- DuckDB queries CSVs in place, with no load step.
- Real data stays out of Git (`data/real/` is ignored). Only synthetic data is committed.

### 2. Plain-code analytics
**Added:** `src/finance/analytics.py`, `tests/test_analytics.py`
**Major change:** the maths now lives in tested Python functions (spend by category/month, top merchants, recurring charges, month-over-month).

- Deterministic code does the math; the model never computes numbers.
- Functions return small, exact results, not raw rows.

### 3. LLM categorization with evals
**Added:** `src/finance/categorize.py`, `store.py`, `ingest.py`, `evals/categorization.py`, `prompts/categorize_v1-v3.txt`, `data/synthetic/labels.csv`, tests for categorize and ingest
**Changed:** `data.py` now reads stored categories into the `transactions` view.
**Major change:** the first LLM call, with Pydantic-validated output, retries, SQLite storage and a hand-labelled eval set.

- **Structured output:** the reply must validate against a schema, and errors are shown to the model on retry.
- **Evals turn "feels better" into a number.** Three prompt versions took accuracy from 72% to 98%.
- **Prompts live in files**, so changes show up in diffs.
- Classify each *unique* description once, then fan out to all transactions.

### 4. Hand-built agent loop
**Added:** `src/finance/agent/tools.py`, `loop.py`, `cli.py`, `__main__.py`, `prompts/agent_v1-v2.txt`, `tests/test_agent.py`
**Major change:** the loop `call model → run tool → append result → repeat`, written by hand, with the analytics wrapped as tools.

- A tool is a name, a description, an argument schema and a function. **The description is the most important text.**
- Small models mis-call tools. What helped: clearer descriptions, strict validation (`extra="forbid"`) and **error messages the model can act on**.
- `execute_tool()` is the trust boundary between model output and my code.

### 5. Question-answer evals
**Added:** `src/finance/evals/agent_eval.py`
**Major change:** 28 questions whose expected answers are computed from the data, scored for tool, arguments, order and answer.

- Ground truth is computed by plain code, not written by hand.
- One command prints a pass rate. It is re-run after every later milestone as a regression check.
- A better tool description beat a better prompt.

### 6. MCP server and client
**Added:** `src/finance/mcp_server/` (`server.py`, `__main__.py`), `src/finance/agent/sources.py`, `tests/test_mcp_server.py`, `docs/images/`
**Changed:** `loop.py` takes a *tool source* instead of a connection. `cli.py` and `agent_eval.py` gain `--mcp`. `pyproject.toml` adds `mcp`.
**Major change:** the tools moved into a separate MCP server process, and the agent became an MCP client. Behaviour stayed identical (see the results table).

```
 Before:  agent ──▶ execute_tool() ──▶ analytics ──▶ DuckDB
 Now:     agent (MCP client) ◀── JSON-RPC over stdin/stdout ──▶ server ──▶ execute_tool() ──▶ DuckDB
```

- **The server is a thin adapter.** It only answers `tools/list` and `tools/call`; all validation stays in `execute_tool()`.
- **stdio rule:** never `print()` to stdout, because it is the protocol channel. Logs go to stderr.
- **A failed call is not a crash.** The server replies with `isError=true`, so the model can read it and retry.
- **A "tool source" seam.** `LocalTools` and `McpTools` offer the same three methods, so the loop doesn't know which it has. That is what made the parity check possible.
- **Sync agent, async SDK:** the client runs the async session on a background thread, and `with McpTools()` spawns the server and shuts it down.
- **Test with the Inspector first.** It separates "is my server right?" from "is my model right?"

<details>
<summary><b>🔍 See the tools in the MCP Inspector</b> (<code>npx @modelcontextprotocol/inspector python -m finance.mcp_server --rules-only</code>)</summary>

| Connected over STDIO | The 9 tools |
|:---:|:---:|
| ![Server connected](docs/images/mcp-inspector-server-connected.png) | ![Tool list](docs/images/mcp-inspector-tools-list.png) |

| A tool contract (what the model sees) | A tool call result |
|:---:|:---:|
| ![merchant_total schema](docs/images/mcp-inspector-merchant-total.png) | ![find_duplicates result](docs/images/mcp-inspector-find-duplicates.png) |

`find_duplicates` found one double charge: two identical Amazon charges of $64.20 on the same day.
</details>

**To do:** add MCP *resources* (the schema and the category list).

### 7. LangGraph with state
**Added:** `src/finance/agent/graph.py`, `tests/test_graph.py`
**Changed:** `cli.py` and `agent_eval.py` can run the graph. `pyproject.toml` adds `langgraph` and the SQLite checkpointer.
**Major change:** the loop became a graph of nodes and edges over a typed state, saved to SQLite after every step. `loop.py` stays as the reference it must match.

```
   START ──▶ call_model ──tool calls──▶ run_tools ──▶ back to call_model
                 │                          │
          no tool calls               step limit
                 ▼                          ▼
                END                        END
```

| Hand-written loop | LangGraph |
|-------------------|-----------|
| local variables `messages`, `steps` | **State**, one typed dict |
| body of the `for` loop | **Nodes** returning partial updates |
| `if` / `continue` | **Conditional edges** |
| nothing saved | a **checkpointer** saves state after every node |

- **State is plain data**, so it can be saved. Lists with a reducer (`operator.add`) are appended to; other keys are replaced.
- **Closures keep state small:** `tools`, `model` and `max_steps` are captured by the nodes, not stored in state.
- **Checkpoints let you inspect a run** afterwards, step by step (`--verbose`).
- `run_agent_graph()` is a drop-in for `run_agent()`, so the CLI and evals run either.

**To do:** a *verify* node that checks every number in the answer against tool output, and a kill-and-resume demo.

### 8. Human approval for write actions
**Added:** `src/finance/agent/actions.py`, `tests/test_approval.py`, `test_mcp_writes.py`, `test_write_eval.py`, `test_cli.py`
**Changed:** `graph.py` (approval node), `mcp_server/server.py` and `__main__.py` (read-only by default, tool annotations), `sources.py` (`needs_approval`, `preview`), `loop.py` (refuses gated tools), `cli.py` (flag-free run, `--resume`), `agent_eval.py` (`--setup`, two write cases)
**Major change:** the first tool that changes data, `recategorize_transaction`, can never run without a person saying yes.

```
   call_model ──reads──▶ run_tools
        │
        └──a WRITE──▶ approval   (pauses with interrupt() until you answer y/N)
```

- **Least privilege, in layers.** The server doesn't list the write tool unless started with `--allow-writes`, the model only sees it when writes are on, and the graph won't run it without approval. The server also **re-validates the write itself**, because it can't assume every client has an approval step.
- **A hard gate in code, not a prompt rule.** The router sends every gated call to the `approval` node, and nothing else can run it.
- **The gate knows no tool names.** It asks `needs_approval(name)`, true for any tool *not declared read-only* (MCP's `readOnlyHint`). Unknown means ask.
- **Dry run, then commit.** A read-only preview twin shows the real effect first, including how many transactions change, because corrections apply to every row with the same description.
- **`interrupt()` is a pause button.** State is saved to SQLite, so a paused run survives a restart. `invoke(Command(resume=...))` continues from that exact point, and `--resume <thread id>` does it from the terminal.
- **Default deny.** Only an explicit `True` approves. A rejected request is a normal outcome: nothing is written and the model is told.
- **Bad requests never reach a human.** An unknown transaction or category comes back to the model as a readable error.
- **Write evals check the database**, not just the answer text.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) and (for the Inspector) Node.js.

```bash
ollama pull qwen3:4b-instruct
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/generate_synthetic_data.py     # synthetic data, no real data needed
pytest                                        # 175 tests, no Ollama needed
```

**Run the agent.** By default: LangGraph loop, MCP tools, a checkpoint after every step, and the write action always behind a `y/N` prompt.

```bash
python -m finance.agent "How much did I spend on food in October?"
python -m finance.agent "Put my Marriott charge in the Travel category"   # asks before changing anything
python -m finance.agent --resume <thread id>                              # finish a paused run
```

Flags: `--model`, `--resume`, `--read-only` (no write tool), `--local` (tools in-process), `--verbose` (server logs and checkpoints). Rare settings are environment variables: `FINANCE_PROMPT`, `FINANCE_MAX_STEPS`, `FINANCE_RULES_ONLY=1`, `FINANCE_CHECKPOINT_DB`.

**Run the evals.** `--setup` is the one choice that decides how the agent is wired; each setup saves its own result file.

```bash
python -m finance.evals.agent_eval                         # graph loop + MCP tools (default)
python -m finance.evals.agent_eval --setup baseline        # the original loop, for comparison
python -m finance.evals.agent_eval --setup writes-approve  # adds the 2 write cases, approving each
python -m finance.evals.agent_eval --setup writes-reject   # ...and declining each
```

## 📁 Project layout

```
├── data/synthetic/     # generated CSVs + hand labels (committed); real/ and derived/ are git-ignored
├── prompts/            # versioned prompt files
├── scripts/            # synthetic data generator
├── src/finance/
│   ├── data.py, ingest.py, analytics.py, categorize.py, store.py
│   ├── agent/          # tools, actions (writes), loop, graph, sources, cli
│   ├── mcp_server/     # MCP server over stdio
│   └── evals/          # categorization + agent evals
├── evals/results/      # recorded eval runs
├── docs/images/        # Inspector screenshots
└── tests/              # pytest suite
```

## 🧭 Principles

- Models decide what to look up; code computes the numbers.
- Start read-only. Add writes only with approval.
- Every change gets re-scored against the eval set.
- Real financial data never goes into Git.
- Prompts live in files, so changes show up in diffs.

## 🔜 Up next

- **6:** MCP resources (schema, category list).
- **7:** a verify node for numbers in answers, and a kill-and-resume demo.
- **8:** record the pass rate for the two write cases.
- **9:** a hostile transaction description as a permanent regression test.

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
