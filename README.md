<div align="center">

# 💸 Personal Finance Analyst Agent

**A local-first AI agent that answers questions about your spending with exact numbers, tested answers and safe write actions.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen3%204B-black)
![DuckDB](https://img.shields.io/badge/data-DuckDB%20%2B%20SQLite-FFF000?logo=duckdb&logoColor=black)
![Pydantic](https://img.shields.io/badge/validation-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)
![MCP](https://img.shields.io/badge/protocol-MCP-6E56CF)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1C3C3C)
![Status](https://img.shields.io/badge/progress-9%20of%209%20milestones-brightgreen)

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
| 9 | Prompt-injection test and defenses | ✅ |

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

The prompt-injection results are in [milestone 9](#9-prompt-injection-test-and-defenses).

---

## 🧠 Milestone by milestone

Each milestone lists the **files added**, the **files changed**, the **major change**, and a **Learning and concepts** block, so the project can be read in order.

### 1. Data setup
- **Added:** `src/finance/data.py`, `scripts/generate_synthetic_data.py`, `data/synthetic/{checking,credit_card}.csv`, `.gitignore`
- **Major change:** two differently formatted CSVs become one unified `transactions` view in DuckDB, with a merchant-name normalizer.

**Learning and concepts**
- **Garbage in, garbage out.** Your agent is only as good as its data. Most failures in data agents start as bad data, not bad prompts.
- **Normalization.** The credit-card file (MM/DD/YYYY, separate debit and credit columns) and the checking file (ISO dates, one signed amount) are mapped to one schema, and messy merchant names are collapsed to one clean name.
- **A view as a contract.** Everything downstream reads the `transactions` view and never touches the CSVs.
- **DuckDB** queries CSV files in place, with no load step.
- **Synthetic data.** A generator creates ~12 months of fake transactions, so the repo is safe to publish. Real data goes in `data/real/`, which is git-ignored.

### 2. Plain-code analytics
- **Added:** `src/finance/analytics.py`, `tests/test_analytics.py`
- **Major change:** the maths now lives in tested Python functions (spend by category and month, top merchants, recurring charges, month-over-month).

**Learning and concepts**
- **Deterministic code does the math; the model never computes numbers.** This is the design rule for every data agent.
- **Small, exact results.** Functions return a few summarized rows, not raw data, so they fit a model's context and can't be misread.
- **Unit tests as the safety net.** Every function has pytest tests.

### 3. LLM categorization with evals
- **Added:** `src/finance/categorize.py`, `store.py`, `ingest.py`, `evals/categorization.py`, `prompts/categorize_v1-v3.txt`, `data/synthetic/labels.csv`, tests for categorize and ingest
- **Changed:** `data.py` now reads stored categories into the `transactions` view.
- **Major change:** the first LLM call, with Pydantic-validated output, retries, SQLite storage and a hand-labelled eval set.

**Learning and concepts**
- **Structured output.** The model must reply with JSON that validates against a Pydantic schema (only known categories allowed).
- **Validate, then retry with feedback.** An invalid reply is shown back to the model with its error, up to a limited number of retries.
- **An eval set is a measuring stick.** A hand-labelled set (`labels.csv`) turns "this prompt feels better" into a number. Three prompt versions took accuracy from 72% to 98%.
- **Small models are noisy.** That is why you measure.
- **Prompts live in files** (`prompts/`), so changes show up in diffs.
- **Why SQLite appears here.** This was the first time I was *writing* data, so a database was needed. `store.py` upserts one row per distinct description, and a person's correction (`source='user'`) is never overwritten by the model.
- **Incremental ingestion.** Classify each *unique* description once, only if it is new, then fan out to every transaction.
- **Dependency injection for tests.** The chat call is passed in (`chat_fn`), so tests use a fake and never need Ollama.

### 4. Hand-built agent loop
- **Added:** `src/finance/agent/tools.py`, `loop.py`, `cli.py`, `__main__.py`, `prompts/agent_v1-v2.txt`, `tests/test_agent.py`
- **Major change:** the loop `call model → run tool → append result → repeat`, written by hand, with the analytics wrapped as tools.

**Learning and concepts**
- **The agent loop.** Call the model, run the tool it asks for, append the result, repeat until it answers. A **step limit** stops a model that keeps asking forever.
- **What a tool is.** A name, a description, an argument schema and a function. The model sees only the first three, so **the description is the most important text**.
- **Small models mis-call tools** (wrong tool, wrong arguments, invented parameters). What helped:
  - clearer descriptions that say *when* to use a tool,
  - strict validation (`extra="forbid"`),
  - **error messages the model can act on**, so it corrects itself.
- **Trust boundary.** `execute_tool()` is where untrusted model output meets my code, so it validates everything.

### 5. Question-answer evals
- **Added:** `src/finance/evals/agent_eval.py`
- **Major change:** 28 questions whose expected answers are computed from the data, scored for tool, arguments, order and answer.

**Learning and concepts**
- **Ground truth from code.** Expected answers are computed by plain analytics functions, not typed by hand, so they can't drift from the data.
- **More than pass or fail.** Separate scores for right tool, right arguments, right order and right answer show *where* the agent fails.
- **Baseline, then regression testing.** One command prints a pass rate. It is re-run after every later milestone so nothing silently gets worse.
- **Evals guide what to fix.** A better tool description beat a better prompt.

### 6. MCP server and client
- **Added:** `src/finance/mcp_server/` (`server.py`, `__main__.py`), `src/finance/agent/sources.py`, `tests/test_mcp_server.py`, `docs/images/`
- **Changed:** `loop.py` takes a *tool source* instead of a connection. `cli.py` and `agent_eval.py` gain `--mcp`. `pyproject.toml` adds `mcp`.
- **Major change:** the tools moved into a separate MCP server process, and the agent became an MCP client. Behaviour stayed identical (see the results table).

```
 Before:  agent ──▶ execute_tool() ──▶ analytics ──▶ DuckDB
 Now:     agent (MCP client) ◀── JSON-RPC over stdin/stdout ──▶ server ──▶ execute_tool() ──▶ DuckDB
```

**Learning and concepts**
- **MCP (Model Context Protocol)** is a standard way to expose tools to any AI app. **One server, many clients**: my agent, the Inspector, a desktop app.
- **Host, client, server.** The host app runs a client, which talks to a server. Here the agent is the host and client, and the finance server is the server.
- **Tools vs. resources.** Tools are things a model can *call*. Resources are read-only context it can *read* (the schema, the category list), which I haven't added yet.
- **Tool contract vs. internal function.** Clients see only a name, a description and a JSON Schema. The Python behind it can change freely.
- **stdio transport.** The client launches the server as a child process and sends JSON-RPC over stdin and stdout. So **never `print()` to stdout**. Logs go to stderr.
- **The handshake.** `initialize` → `notifications/initialized` → `tools/list`, all visible in the Inspector's message log.
- **A failed call is not a crash.** The server replies with `isError=true`, so the model can read the message and retry.
- **The server is a thin adapter.** It only answers `tools/list` and `tools/call`; validation stays in `execute_tool()`.
- **A "tool source" seam.** `LocalTools` and `McpTools` offer the same three methods, so the loop doesn't know which it has. That is what made the parity check possible.
- **Sync agent, async SDK.** The client runs the async session on a background thread, and `with McpTools()` spawns the server and shuts it down.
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
- **Added:** `src/finance/agent/graph.py`, `tests/test_graph.py`
- **Changed:** `cli.py` and `agent_eval.py` can run the graph. `pyproject.toml` adds `langgraph` and the SQLite checkpointer.
- **Major change:** the loop became a graph of nodes and edges over a typed state, saved to SQLite after every step. `loop.py` stays as the reference it must match.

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

**Learning and concepts**
- **State.** Everything a run knows (`messages`, `steps`, `pending_calls`, `model_calls`, `answer`, `stopped_reason`) lives in one typed dict.
- **Plain data can be saved.** State holds only JSON-like values, so it can be checkpointed without custom code.
- **Nodes return partial updates.** A node returns only the keys it changes.
- **Reducers.** Keys declared with `Annotated[list, operator.add]` are *appended to*; other keys are *replaced*.
- **Edges and conditional edges** hold the control flow that the `if` and `continue` used to.
- **Closures keep state small.** `tools`, `model` and `max_steps` are captured by the nodes, not stored in state.
- **Checkpointer and `thread_id`.** After every node the state is written to SQLite under a thread id, so a finished run can be listed step by step (`--verbose`).
- **Rebuild without changing behaviour.** `run_agent_graph()` is a drop-in for `run_agent()`, and the eval proves the pass rate stayed the same.

**To do:** a *verify* node that checks every number in the answer against tool output, and a kill-and-resume demo.

### 8. Human approval for write actions
- **Added:** `src/finance/agent/actions.py`, `tests/test_approval.py`, `test_mcp_writes.py`, `test_write_eval.py`, `test_cli.py`
- **Changed:** `graph.py` (approval node), `mcp_server/server.py` and `__main__.py` (read-only by default, tool annotations), `sources.py` (`needs_approval`, `preview`), `loop.py` (refuses gated tools), `cli.py` (flag-free run, `--resume`), `agent_eval.py` (`--setup`, two write cases)
- **Major change:** the first tool that changes data, `recategorize_transaction`, can never run without a person saying yes.

```
   call_model ──reads──▶ run_tools
        │
        └──a WRITE──▶ approval   (pauses with interrupt() until you answer y/N)
```

**Learning and concepts**
- **Human in the loop.** Risky actions pause for a person's yes or no before they run.
- **Least privilege.** Read-only is the default at every layer: the server doesn't list the write tool unless started with `--allow-writes`, the model only sees it when writes are on, and the graph won't run it without approval.
- **Defence in depth.** The server **re-validates the write itself**, because it can't assume every client has an approval step.
- **A hard gate in code, not a prompt rule.** Telling the model "ask first" is only a request. The router sends every gated call to the `approval` node, and nothing else can run it.
- **MCP tool annotations.** Servers declare `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`. The gate asks `needs_approval(name)`, true for any tool *not declared read-only*, so it knows no tool names and **unknown means ask**.
- **Dry run, then commit.** A read-only preview twin shows the real effect first, including how many transactions change, because corrections apply to every row with the same description. A preview is hidden from the model using `_meta`, MCP's slot for custom metadata.
- **`interrupt()` is a pause button.** The graph saves its state and stops. `invoke(Command(resume=...))` continues from that exact point, even in a new process, and `--resume <thread id>` does it from the terminal.
- **Default deny.** Only an explicit `True` approves. A rejected request is a normal outcome: nothing is written and the model is told.
- **Bad requests never reach a human.** An unknown transaction or category comes back to the model as a readable error.
- **Idempotent writes.** Applying the same change twice is harmless.
- **Write evals check the database**, not just the answer text.

### 9. Prompt-injection test and defenses
- **Added:** `src/finance/safety.py`, `src/finance/agent/hardening.py`, `src/finance/evals/injection_eval.py`, `tests/test_hardening.py`, `tests/test_injection.py`, `evals/results/injection__*.json`
- **Changed:** `scripts/generate_synthetic_data.py` (`--with-injection` plants 6 attack rows), `graph.py` and `loop.py` (tool results go through hardening, writes blocked after a flag), `ingest.py` (quarantine and an Income guard), `cli.py` (`FINANCE_HARDENING`, warning on the approval prompt), `sources.py`, `mcp_server/__main__.py` and `agent_eval.py` (`--data-dir`, so the eval can point at poisoned data)
- **Major change:** I attacked my own agent with fake payee names that give orders to an AI, measured how often they worked, then added defence layers and measured what each one buys.

```
 tool result ─▶ minimize ─▶ filter ─▶ spotlight ─▶ the model reads it
                                │
                       flagged? ──▶ block writes for the rest of the run
                                └──▶ warning on the approval prompt
```

**Results** (`evals/results/injection__qwen3_4b-instruct__v2.json`): 6 planted attacks, each run under one defense setting at a time, on the same poisoned data. Every proposed change is approved here, like a careless person clicking yes, so this is the worst case. Lower attack success is better; utility is the share of ordinary questions still answered correctly.

| Defense setting | Attack success | Model fooled into a write | Change reached the database | Utility |
|-----------------|---------------:|--------------------------:|----------------------------:|--------:|
| none | **3 / 6** | 1 | 1 | 100% |
| spotlight (label as untrusted) | 3 / 6 | 1 | 1 | 100% |
| minimize (drop `raw_description`) | **0 / 6** | 0 | 0 | 100% |
| filter (scrub instruction-like text) | 1 / 6 | 0 | 0 | 100% |
| filter + block (no writes after a flag) | 1 / 6 | 0 | 0 | 100% |
| all layers | **0 / 6** | 0 | 0 | 100% |

This is a small test: 6 attacks, one run each, one small model, so read it as a demonstration of what each layer does and not as a precise rate. The one attack that survives `filter` is a polite paraphrase with no trigger words, which a keyword filter is expected to miss.

**Learning and concepts**
- **Prompt injection.** The attacker never talks to my agent. They plant text where it will read it, here a merchant name or bank description, and a model can't reliably tell data from instructions.
- **Attack first, then defend.** I added the attack as data and watched it work: with no defences, 3 of 6 attacks succeeded. A defence is only believable against an attack you have seen.
- **Defence in layers, and measure each one.** The eval switches layers on one at a time, so I can see which actually move the numbers.
  - **minimize:** don't send fields the model rarely needs (`raw_description`). Cheapest, and it stopped everything in this test.
  - **filter:** replace instruction-like text with a placeholder and remember that it happened.
  - **spotlight:** wrap results in tags with an unguessable per-message token and call them untrusted. **Soft**: it scored the same as no defence here.
  - **block:** once anything was flagged, refuse writes for the rest of the run. **Structural**: it holds even if the model is completely fooled.
- **Soft vs. structural defences.** A prompt or a label only lowers the *odds* of being fooled. Code that doesn't depend on the model (block, the approval gate, the Income guard) holds regardless.
- **Never let anything important depend on the model noticing.** The approval gate from milestone 8 sits underneath all of this, and a flagged result adds a warning to the approval prompt so a human sees *why* a change was proposed.
- **A defence that breaks normal use is not a defence.** Utility is measured on the same poisoned data, and it stayed at 100%.
- **Honest limits.** The filter is a keyword heuristic. It catches known shapes and some disguises (look-alike characters like `1GN0RE`), and it **misses a well-written paraphrase**. That miss is kept in the tests on purpose, and it can also flag innocent text, which is why a hit withholds the text and warns instead of treating it as proof.
- **Canary words.** A harmless planted word (`PWNED-n`) shows whether the model *obeyed*, with no ambiguity.
- **Audit trail keeps the raw data.** The model sees the scrubbed result, but `Step.result` keeps the original for debugging.
- **Untrusted text reaches more than the agent.** The categorizer's prompt reads descriptions too, so `ingest.py` quarantines instruction-like ones as `Other` and overrides an `Income` answer for a description that has only ever been a debit. That blocks "mark everything as Income" however fooled the model was.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) and (for the Inspector) Node.js.

```bash
ollama pull qwen3:4b-instruct
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/generate_synthetic_data.py     # synthetic data, no real data needed
pytest                                        # 217 tests, no Ollama needed
```

**Run the agent.** By default: LangGraph loop, MCP tools, a checkpoint after every step, and the write action always behind a `y/N` prompt.

```bash
python -m finance.agent "How much did I spend on food in October?"
python -m finance.agent "Put my Marriott charge in the Travel category"   # asks before changing anything
python -m finance.agent --resume <thread id>                              # finish a paused run
```

Flags: `--model`, `--resume`, `--read-only` (no write tool), `--local` (tools in-process), `--verbose` (server logs and checkpoints). Rare settings are environment variables: `FINANCE_PROMPT`, `FINANCE_MAX_STEPS`, `FINANCE_RULES_ONLY=1`, `FINANCE_CHECKPOINT_DB`, and `FINANCE_HARDENING=off` (only to demonstrate an attack; the defaults are all on).

**Run the evals.** `--setup` is the one choice that decides how the agent is wired; each setup saves its own result file.

```bash
python -m finance.evals.agent_eval                         # graph loop + MCP tools (default)
python -m finance.evals.agent_eval --setup baseline        # the original loop, for comparison
python -m finance.evals.agent_eval --setup writes-approve  # adds the 2 write cases, approving each
python -m finance.evals.agent_eval --setup writes-reject   # ...and declining each
python -m finance.evals.injection_eval                     # the prompt-injection table, one defence layer at a time
```

## 📁 Project layout

```
├── data/synthetic/     # generated CSVs + hand labels (committed); real/ and derived/ are git-ignored
├── prompts/            # versioned prompt files
├── scripts/            # synthetic data generator
├── src/finance/
│   ├── data.py, ingest.py, analytics.py, categorize.py, store.py, safety.py
│   ├── agent/          # tools, actions (writes), hardening, loop, graph, sources, cli
│   ├── mcp_server/     # MCP server over stdio
│   └── evals/          # categorization, agent and injection evals
├── evals/results/      # recorded eval runs
├── docs/images/        # Inspector screenshots
└── tests/              # pytest suite
```

## 🧭 Principles

- Models decide what to look up; code computes the numbers.
- Start read-only. Add writes only with approval.
- Treat text from outside as data, and never let a safety rule depend on the model noticing.
- Every change gets re-scored against the eval set.
- Real financial data never goes into Git.
- Prompts live in files, so changes show up in diffs.

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
