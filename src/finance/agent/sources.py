"""Milestone 6, step 3: where the agent gets its tools from.

WHERE THIS FITS
  The agent loops need only these things from "the tools":
      schemas()                  the tool list to show the model (preview tools are NOT in it)
      call(name, args)           run one tool, get back (result, error)
      data_range()               first and last month in the data (for the system prompt)
      needs_approval(name)       True if a person must approve this tool before it runs (Milestone 8)
      preview(name, args)        what the tool WOULD do, for the approval prompt (Milestone 8)
  Anything with those methods is a "tool source". There are two:

      LocalTools(con)   calls tools.execute_tool() in this process      (what we had before Milestone 6)
      McpTools(...)     talks to the finance MCP server, a child process (Milestone 6)

  The loop does not know or care which one it has. That is the whole point of the seam: the same agent,
  the same prompts and the same evals can run against either, so we can check that moving the tools
  behind MCP changed nothing.

WHICH TOOLS NEED APPROVAL (Milestone 8)
  A tool needs approval unless it is DECLARED read-only. For MCP that declaration is the tool's `readOnlyHint`
  annotation, read from tools/list. A tool with no annotation counts as "may change things", so the safe
  default is to ask. The preview for a write tool comes from its dry-run twin, found through the twin's
  `_meta {"preview_of": ...}`; the twin is hidden from the model.

THE MCP CLIENT, STEP BY STEP (McpTools)
  with McpTools() as tools:        <- __enter__: spawn `python -m finance.mcp_server` as a child process,
                                      connect to its stdin/stdout, do the `initialize` handshake,
                                      then ask it `tools/list` once and keep the answer.
      tools.call("top_merchants", {...})   <- sends `tools/call` down the pipe, waits for the reply
  (leaving the block)              <- __exit__: close the pipe; the server sees end-of-input and exits.

  WHY A BACKGROUND THREAD: the MCP SDK client is async (asyncio), while our agent loop is plain synchronous
  code. Rather than rewrite the loop, McpTools runs the async session on its own thread with its own event
  loop, and `call()` hands each request to that loop and waits for the answer. One long-lived task owns the
  whole connection (spawn, handshake, and shutdown all happen inside it) because the SDK's connection
  must be closed by the same task that opened it.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from finance.agent.actions import SPECS, WRITE_TOOL_NAMES, WriteActions
from finance.agent.tools import REGISTRY, execute_tool, tool_schemas

# parents[2] = the `src` folder: this file is src/finance/agent/sources.py. The server process needs it on
# its import path to find the `finance` package when the project was not installed with pip.
SRC_DIR = str(Path(__file__).resolve().parents[2])


class LocalTools:
    """Tools that run inside this process: a thin wrapper over tools.py. Same behavior as before.

    writes  optional WriteActions. When given, the write tool joins the tool list. It is in-process here, but
            the interface is identical to the MCP version, so the agent cannot tell the difference.
    """

    def __init__(self, con, writes: WriteActions | None = None) -> None:
        self.con = con
        self.writes = writes

    def schemas(self) -> list[dict]:
        out = tool_schemas()
        if self.writes is not None:
            out += [{"type": "function", "function": {"name": s.name, "description": s.description,
                                                       "parameters": s.input_schema()}}
                    for s in SPECS if s.preview_of is None]       # the dry-run twin is not for the model
        return out

    def call(self, name: str, arguments: Any) -> tuple[Any, str | None]:
        if name in WRITE_TOOL_NAMES:
            if self.writes is None:
                return None, f"Unknown tool '{name}'. Available tools: {', '.join(REGISTRY)}."
            return self.writes.call(name, arguments)
        result, error, _ = execute_tool(self.con, name, arguments)
        return result, error

    def needs_approval(self, name: str) -> bool:
        """Only an enabled write tool needs approval. Unknown names do not: they just fail with 'Unknown tool'."""
        return self.writes is not None and any(s.name == name and not s.read_only for s in SPECS)

    def preview(self, name: str, arguments: Any) -> tuple[dict, str | None]:
        """What `name` would do, via its dry-run twin. Returns (details, error); details is {} if there is no twin."""
        twin = next((s.name for s in SPECS if s.preview_of == name), None)
        if twin is None:
            return {}, None
        result, error = self.writes.call(twin, arguments)
        return (result or {}), error

    def data_range(self) -> tuple[str, str]:
        """(first month, last month) present in the data, as 'YYYY-MM' strings."""
        first, last = self.con.execute(
            "SELECT strftime(MIN(txn_date), '%Y-%m'), strftime(MAX(txn_date), '%Y-%m') FROM transactions").fetchone()
        return first, last


def as_tool_source(obj):
    """Accept either a ready-made tool source or a bare DuckDB connection (which is wrapped in LocalTools).

    This keeps older call sites like run_agent(question, con, ...) working unchanged.
    """
    return obj if hasattr(obj, "call") and hasattr(obj, "schemas") else LocalTools(obj)


class McpTools:
    """Tools served by the finance MCP server, reached over stdio. Use as a context manager (see module doc)."""

    def __init__(self, *, rules_only: bool = False, allow_writes: bool = False, db_path: str | Path | None = None,
                 data_dir: str | Path | None = None, server_logs: bool = False, timeout: float = 60.0) -> None:
        # Which CSVs the server reads: the argument, else $FINANCE_DATA_DIR (the child process does not inherit our
        # environment, so we pass it on explicitly), else the server's own default.
        self.data_dir = data_dir or os.environ.get("FINANCE_DATA_DIR") or None
        self.rules_only = rules_only        # pass --rules-only to the server (ignore stored LLM categories)
        self.allow_writes = allow_writes    # start the server with --allow-writes (it then offers the write tool)
        self.db_path = db_path              # the categories file the server reads and writes (None = its default)
        self.server_logs = server_logs      # show the server's stderr (its log lines) in our terminal
        self.timeout = timeout              # seconds to wait for any single request
        self._schemas: list[dict] = []      # what the MODEL is shown (dry-run tools excluded)
        self._read_only: dict[str, bool] = {}   # tool name -> declared read-only? (from the readOnlyHint annotation)
        self._previews: dict[str, str] = {}     # write tool name -> its dry-run twin (from the twin's _meta)
        self._session = None                # the MCP ClientSession, owned by the background task
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()     # set when the handshake is done (or has failed)
        self._error: BaseException | None = None

    # ---- lifecycle -------------------------------------------------------------------------------
    def __enter__(self) -> "McpTools":
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="mcp-client", daemon=True)
        self._thread.start()
        self._ready.wait()                  # block until the server is up and the handshake is done
        if self._error is not None:
            raise RuntimeError(f"Could not start the MCP server: {self._error!r}") from self._error
        return self

    def __exit__(self, *exc) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)    # ask the session task to finish
        if self._thread:
            self._thread.join(timeout=10)                       # it closes the pipe; the server exits

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._session_task())

    async def _session_task(self) -> None:
        """Owns the connection for its whole life: open, handshake, wait until told to stop, close."""
        # Imported here so code that never uses MCP (and the plain-agent tests) does not need the SDK loaded.
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        args = ["-m", "finance.mcp_server"] + (["--rules-only"] if self.rules_only else [])
        args += ["--allow-writes"] if self.allow_writes else []
        args += ["--db", str(self.db_path)] if self.db_path else []
        args += ["--data-dir", str(self.data_dir)] if self.data_dir else []
        params = StdioServerParameters(command=sys.executable, args=args, env={"PYTHONPATH": SRC_DIR})
        self._stop = asyncio.Event()
        # The server writes its log lines to stderr. By default we discard them so the CLI output stays clean.
        errlog = sys.stderr if self.server_logs else open(os.devnull, "w")
        if self.server_logs:
            try:
                sys.stderr.fileno()                 # the child process needs a real file to write to
            except (AttributeError, OSError, ValueError):
                errlog = open(os.devnull, "w")      # stderr is captured or redirected to something without one: stay quiet
        try:
            async with stdio_client(params, errlog=errlog) as (read, write):      # 1. spawn the child process
                async with ClientSession(read, write) as session:                 #    and wrap its pipes
                    await session.initialize()                                    # 2. the handshake
                    listed = (await session.list_tools()).tools                   # 3. tools/list, once
                    for t in listed:
                        # Annotations tell us what each tool does. Only an explicit readOnlyHint=True counts as
                        # read-only: a missing annotation means "unknown", and unknown is treated as "may change things".
                        self._read_only[t.name] = bool(t.annotations and t.annotations.readOnlyHint is True)
                        twin_of = (t.meta or {}).get("preview_of")
                        if twin_of:
                            self._previews[twin_of] = t.name          # a dry-run twin: remember it, hide it from the model
                        else:
                            self._schemas.append({"type": "function",
                                                  "function": {"name": t.name, "description": t.description or "",
                                                               "parameters": t.inputSchema}})
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()                                       # serve calls until __exit__
        except BaseException as exc:                                              # noqa: BLE001
            self._error = exc
        finally:
            self._session = None
            self._ready.set()               # never leave __enter__ waiting, even on failure
            if errlog is not sys.stderr:
                errlog.close()

    # ---- the tool-source interface ---------------------------------------------------------------
    def schemas(self) -> list[dict]:
        return self._schemas

    def call(self, name: str, arguments: Any) -> tuple[Any, str | None]:
        if self._session is None:
            return None, "The MCP server is not connected."
        # Run the async call on the client's event loop and wait for it from this (synchronous) thread.
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(name, arguments or {}), self._loop)
        try:
            reply = future.result(timeout=self.timeout)
        except Exception as exc:                                                   # noqa: BLE001
            return None, f"MCP call to {name} failed: {exc!r}"
        # A tool result is a list of content blocks; ours is always one text block holding JSON.
        text = "".join(block.text for block in reply.content if getattr(block, "type", "") == "text")
        if reply.isError:
            return None, text                # the server's readable error message, for the model to act on
        return json.loads(text), None

    def needs_approval(self, name: str) -> bool:
        """True for a tool the server did NOT declare read-only. Unknown names do not need approval: they just
        come back as 'Unknown tool' errors."""
        return name in self._read_only and not self._read_only[name]

    def preview(self, name: str, arguments: Any) -> tuple[dict, str | None]:
        """What `name` would do, via its dry-run twin. Returns (details, error); details is {} if there is no twin."""
        twin = self._previews.get(name)
        if twin is None:
            return {}, None
        result, error = self.call(twin, arguments)
        return (result or {}), error

    def data_range(self) -> tuple[str, str]:
        """Ask the server (via monthly_spend) which months exist: this process has no access to the data itself."""
        rows, error = self.call("monthly_spend", {})
        if error or not rows:
            raise RuntimeError(f"Could not read the data range from the MCP server: {error}")
        return rows[0]["month"], rows[-1]["month"]
