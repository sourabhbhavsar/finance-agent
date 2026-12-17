<div align="center">

# 💸 Personal Finance Analyst Agent

**A local-first AI agent that answers questions about your spending with exact numbers, tested answers and safe write actions.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen3%204B-black)
![DuckDB](https://img.shields.io/badge/data-DuckDB%20%2B%20SQLite-FFF000?logo=duckdb&logoColor=black)
![Pydantic](https://img.shields.io/badge/validation-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![MCP](https://img.shields.io/badge/protocol-MCP-6E56CF)
![Status](https://img.shields.io/badge/progress-6%20of%209%20milestones-orange)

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
| 6 | MCP server for the data layer | ✅ (resources still to add) |
| 7 | Rebuild in LangGraph with state | 🚧 graph, state, checkpoints and pause/resume done; verify step to do |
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

**Moving the tools behind MCP changed nothing.** The same 28 cases, `v2` prompt and model were run twice:

| Tools served | Success | Right tool | Right args | Right order | Avg time / question |
|--------------|--------:|-----------:|-----------:|------------:|--------------------:|
| In-process (`tools-v4`) | 89.3% | 100% | 96.4% | 100% | 1.86 s |
| Via MCP server (`mcp-v1`) | **89.3%** | 100% | 96.4% | 100% | 1.94 s |

The pass rate is identical and the MCP round trip adds about 0.08 s per question, which was the "done when" bar for the milestone.

**Rebuilding the loop as a LangGraph graph also changed nothing.** Same 28 cases, same model and prompt:

| Loop | Success | Right tool | Right args | Right order | Avg time / question |
|------|--------:|-----------:|-----------:|------------:|--------------------:|
| Hand-written loop (`tools-v4`) | 89.3% | 100% | 96.4% | 100% | 1.86 s |
| LangGraph graph (`graph-v1`) | **89.3%** | 100% | 96.4% | 100% | 1.86 s |

That is the point of a rebuild: identical behaviour first, new abilities (saved state, pause, resume) on top.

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

### Milestone 6: MCP server for the data layer

Until now the tools lived inside the agent's own process. **MCP (Model Context Protocol)** moves them behind a standard interface, so any MCP client can use the same server: my agent, the MCP Inspector, or a desktop app.

**Architecture: host, client, server**
```
 Before:  agent process ──▶ execute_tool() ──▶ analytics ──▶ DuckDB

 Now:     agent / Inspector            finance-analyst server
          (MCP client)  ◀── JSON-RPC over stdin/stdout ──▶  execute_tool() ──▶ analytics ──▶ DuckDB
```

**What I learned**
- **A server is a thin adapter, not new logic.** It answers two questions every client asks: `tools/list` (what can you do?) and `tools/call` (run this). All validation and error messages stay in `execute_tool()`, so behaviour matches what the agent had before.
- **Tool contract vs. internal function.** The model and the client only see a name, a description and a JSON Schema. The Python behind it can change freely.
- **stdio transport.** The client launches the server as a subprocess and talks JSON-RPC over stdin/stdout. So **never `print()` to stdout**: it is the protocol channel and stray text corrupts it. Logs go to stderr.
- **The handshake.** Every session starts with `initialize`, then `notifications/initialized`, then `tools/list`. All three are visible in the Inspector's message log.
- **A failed tool call is not a crash.** The server returns a normal reply flagged `isError=true`, so the model can read the message and retry, as in milestone 4.
- **Low-level `Server` instead of `FastMCP`.** It lets me publish my own hand-tuned schemas (simplified for small models) instead of schemas generated from function signatures.
- **Let one layer validate.** SDK input validation is switched off so Pydantic's model-friendly errors ("Valid parameters: ...") are what the model sees.
- **Test with the Inspector before wiring up an agent.** It separates "is my server right?" from "is my model right?".

**The other half: the agent as an MCP client**

The agent now gets its tools from the server instead of importing them.

- **A "tool source" seam.** `run_agent()` needs only three things: `schemas()`, `call(name, args)` and `data_range()`. `LocalTools` (in-process) and `McpTools` (talks to the server) both provide them, so the loop doesn't know or care which it has. The same agent, prompts and evals run against either, which is what let me prove that moving to MCP changed nothing.
- **The client lifecycle.** Entering `with McpTools() as tools:` spawns `python -m finance.mcp_server` as a child process, does the `initialize` handshake and calls `tools/list` once. Leaving the block closes the pipe, the server sees end-of-input and exits.
- **Sync agent, async SDK.** The MCP client SDK is `asyncio`; my agent loop is plain synchronous code. Rather than rewrite the loop, the client runs on a background thread with its own event loop, and `call()` hands each request across and waits. One long-lived task owns the whole connection because the SDK requires the task that opened it to close it.
- **One server per eval run, not per question.** The `with` wraps the whole eval loop, so one server process serves all 28 cases.
- **Failure must not hang.** If the server can't start, `__enter__` raises a clear error instead of waiting forever, and a call after shutdown returns "The MCP server is not connected."
- **The server shouldn't see more than it needs.** The client passes only `PYTHONPATH` to the child process, and the server's log lines go to stderr, hidden by default and shown with `--server-logs`.
- **Tests prove parity.** The MCP tools are checked against the local ones for the same tool names, the same data range and identical results, plus an end-to-end agent run with a scripted fake model, so no Ollama is needed in tests (104 tests passing).

Still to do for this milestone: add MCP **resources** (the schema and the category list), which are read-only context rather than callable tools.

#### 🔍 Seeing the tools in the browser

```bash
npx @modelcontextprotocol/inspector python -m finance.mcp_server --rules-only
```

`--rules-only` ignores stored LLM categories and uses only rule-based ones. The command opens the Inspector in the browser.

**1. Connect.** The server shows as `finance-analyst` over STDIO, with the protocol version negotiated.

![Inspector: server connected over STDIO](docs/images/mcp-inspector-server-connected.png)

**2. List the tools.** `tools/list` returns the 9 tools the agent already used.

![Inspector: the 9 tools](docs/images/mcp-inspector-tools-list.png)

**3. Read a tool contract.** This is exactly what a model sees: a description and a typed, documented parameter list. Note how the description says *when* to use the tool and how `month` says to set it *only* if the user named a month. That wording came from milestone 4.

![Inspector: merchant_total schema](docs/images/mcp-inspector-merchant-total.png)

**4. Call a tool.** `find_duplicates` returns a small, exact result in 53 ms. Here it found one double charge (two identical Amazon charges of $64.20 on the same day). The right-hand log shows the full `tools/call` round trip.

![Inspector: find_duplicates result](docs/images/mcp-inspector-find-duplicates.png)

### Milestone 7: Rebuild in LangGraph with state *(in progress)*

The agent loop from milestone 4 is now also a **LangGraph graph**. The old loop stays in `loop.py` as the reference the graph must match. The graph is in `src/finance/agent/graph.py`.

**The loop, as a graph**
```
              ┌────────────┐  tool calls requested   ┌───────────┐
   START ───▶ │ call_model │ ──────────────────────▶ │ run_tools │
              └────────────┘                         └───────────┘
                   ▲  │                                    │
                   │  └─ no tool calls ─▶ END              │
                   └──────── more steps allowed ───────────┘
                                 (step limit reached ─▶ END)
```

**How each idea in the old loop maps to LangGraph**

| Hand-written loop | LangGraph |
|-------------------|-----------|
| local variables `messages`, `steps` | **State**: one typed dict the graph carries around |
| the body of the `for` loop | **Nodes**: functions that take the state and return updates |
| `if not calls: return` / `continue` | **Edges**: which node runs next (conditional edges decide) |
| nothing saved between iterations | a **checkpointer** saves the state after every node |

**What I learned**
- **State is data.** Everything a run knows (`messages`, `steps`, `pending_calls`, `model_calls`, `answer`, `stopped_reason`) lives in one `AgentState`. Because it is plain JSON-like values, it can be saved without custom serialization. That is why `run_tools` round-trips every result through JSON.
- **Nodes return partial updates.** A node returns only the keys it changes. Keys declared with a **reducer** (`Annotated[list, operator.add]`) are *appended to*; other keys are *replaced*. So `messages` and `steps` grow, while `pending_calls` is overwritten each time.
- **Edges hold the control flow.** The `if`/`continue` logic became two conditional edges: after `call_model`, go to `run_tools` if the model asked for tools, otherwise end; after `run_tools`, go back to the model unless the step limit was hit.
- **Closures keep the state small.** `tools`, `model`, `chat_fn` and `max_steps` are captured by the node functions instead of being stored in state. State should hold only what changes during a run.
- **The step limit is still mine.** `max_steps` counts *model* calls, exactly as in the old loop. LangGraph's own `recursion_limit` is just a backstop.
- **Checkpointing = progress you can inspect.** After every node, the state is written to SQLite (`data/derived/checkpoints.sqlite`, git-ignored), keyed by a `thread_id`. Afterwards I can list every saved step of a run (`--show-history`) and see which node ran, what was next, and how much state existed.
- **Interrupts are the basis of human approval.** The graph can be compiled to pause *before* a node (`interrupt_before=["run_tools"]`) and be resumed later. Tests show a run paused before tools can be resumed, even through a brand-new graph object, because the state is in the database, not in memory. This is what milestone 8 (approval for write actions) will be built on.
- **Same inputs, same outputs.** `run_agent_graph()` is a drop-in for `run_agent()` and returns the same `AgentRun`, so the CLI and the evals can run either one, with local or MCP tools.
- **Tests compare graph to loop.** Eight tests check that the graph behaves like the loop on a tool-then-answer run, error feedback, the step limit and a direct answer, plus that every node is checkpointed and a paused run can be resumed (112 tests passing).

**Try it**
```bash
# Run the graph and list the saved checkpoints afterwards
python -m finance.agent "How much did I spend on food in October?" --graph --show-history

# Graph + MCP tools together
python -m finance.agent "Top 3 merchants?" --graph --mcp --rules-only

# Score the graph against the same 28 cases
python -m finance.evals.agent_eval --prompt v2 --graph --tag graph-v1
```

**Still to do for this milestone:** add the **verify node** that checks every number in the answer against the tool output (the guardrail against invented numbers), and show a run being resumed after killing the process.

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
python -m finance.agent "How much did I spend on food in October?"
```

The categorization and agent evals live in `src/finance/evals/`.

**Ask the agent a question, with tools served over MCP:**

```bash
python -m finance.agent "How much did I spend on food in October?" --mcp --rules-only
```

**Run the eval against the MCP server** (one server for the whole run):

```bash
python -m finance.evals.agent_eval --prompt v2 --mcp --tag mcp-v1
```

**Inspect the MCP server** (needs Node.js):

```bash
npx @modelcontextprotocol/inspector python -m finance.mcp_server --rules-only
```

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
│   ├── agent/          # tools, plain loop, LangGraph graph, tool sources (local or MCP client), CLI
│   ├── mcp_server/     # MCP server exposing the tools over stdio
│   └── evals/          # categorization + agent evals
├── evals/results/      # recorded eval runs
├── docs/images/        # Inspector screenshots used in this README
└── tests/              # pytest suite
```

## 🧭 Principles

- Models decide what to look up; code computes the numbers.
- Start read-only. Add writes only with approval.
- Every change gets re-scored against the eval set.
- Real financial data never goes into Git.
- Prompts live in files, so changes show up in diffs.

## 🔜 Up next

- **6. MCP (finish):** add resources (schema, category list) to the server.
- **7. LangGraph (finish):** a verify node that checks every number in the answer against tool output, and a kill-and-resume demo.
- **8. Human approval:** an `update_category` write tool that pauses for a yes/no.
- **9. Prompt injection:** a hostile transaction description as a permanent regression test.

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
