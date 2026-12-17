"""Milestone 6 + 8: the finance tools as an MCP server.

WHERE THIS FITS
  Before: agent process  ->  execute_tool()  ->  analytics  ->  DuckDB          (all in one process)
  Now:    agent process  <--JSON-RPC over stdin/stdout-->  THIS SERVER  ->  execute_tool()  ->  analytics

  The server adds no tool logic. It is a thin adapter that answers the two questions every MCP client asks:
    1. tools/list  "what tools do you have?"   -> we answer from tools.TOOLS (+ actions.SPECS when writes are on)
    2. tools/call  "run this tool with these arguments" -> we hand it to execute_tool() (or WriteActions)
  So validation, the empty-result hint and all error messages are exactly what the agent had before.

HOW THE SDK FITS (the official `mcp` package, low-level Server)
  * Server("name")                  an object that holds our handlers and speaks the protocol.
  * @server.list_tools()            registers the function that answers tools/list.
  * @server.call_tool()             registers the function that answers tools/call.
  * stdio_server()                  opens stdin/stdout as a pair of streams of JSON-RPC messages.
  * server.run(read, write, ...)    the loop: wait for a message, dispatch to a handler, send the reply.
                                    It also performs the `initialize` handshake before any tool call, and returns
                                    when the client closes stdin (that is how the server "terminates").
  We use the low-level Server (not FastMCP) because it lets us publish OUR schemas, including the
  simplifications made for small models, instead of schemas generated from function signatures.

READ-ONLY BY DEFAULT, WRITES BY EXPLICIT CHOICE (Milestone 8)
  * Without --allow-writes the write tools are not even listed, and calling one is an error. This is the
    SERVER enforcing its own permissions: it cannot assume every client has an approval step.
  * With --allow-writes the server also publishes the write tool and its dry-run twin. Every tool carries MCP
    ANNOTATIONS that tell clients what it does: readOnlyHint (does it change anything?), destructiveHint,
    idempotentHint, openWorldHint. Our agent asks a person before running any tool that is not declared read-only.
  * The server is the only process that reads AND writes the data, so a write is visible to the very next read.

RULES FOR A STDIO SERVER
  * Never print() to stdout: stdout is the protocol channel, and stray text corrupts it. Log to stderr.
  * A failed tool call is not a crash. The handler raises, and the SDK turns that into a normal reply
    flagged isError=true, which the model can read and react to (same idea as our error strings before).
"""
from __future__ import annotations

import json
import logging
import sys

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from finance.agent.actions import SPECS, WRITE_TOOL_NAMES, WriteActions
from finance.agent.tools import TOOLS, _simplify, execute_tool

# Logging goes to stderr. stdout belongs to the protocol.
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[finance-mcp] %(message)s")
log = logging.getLogger("finance-mcp")

# Every read tool is safe to call freely: it changes nothing, repeating it is harmless, and it touches no outside system.
READ_ONLY_ANNOTATIONS = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                              openWorldHint=False)


def build_server(con, *, writes: WriteActions | None = None) -> Server:
    """Create the MCP server around an open DuckDB connection.

    Taking `con` as a parameter (rather than opening it inside) lets tests hand in the synthetic-data
    connection, and keeps this module free of any file-path decisions.

    writes  the write toolset, or None for a strictly read-only server (the default).
    """
    server = Server("finance-analyst")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        # MCP's tool shape: name, description, inputSchema (a JSON Schema), plus annotations.
        tools = [types.Tool(name=t.name, description=t.description,
                            inputSchema=_simplify(t.args_model.model_json_schema()),
                            annotations=READ_ONLY_ANNOTATIONS)
                 for t in TOOLS]
        if writes is not None:
            for spec in SPECS:
                tools.append(types.Tool(
                    name=spec.name, description=spec.description, inputSchema=spec.input_schema(),
                    annotations=types.ToolAnnotations(readOnlyHint=spec.read_only, destructiveHint=spec.destructive,
                                                      idempotentHint=spec.idempotent, openWorldHint=False),
                    # _meta is MCP's slot for custom metadata. We mark a preview tool with the write tool it
                    # describes, so a client can hide it from the model and use it to build approval requests.
                    _meta={"preview_of": spec.preview_of} if spec.preview_of else None))
        return tools

    # validate_input=False: the SDK would otherwise check arguments against the schema itself and reply
    # with its own generic message. Our own code validates with Pydantic and writes errors the model can
    # act on ("Valid parameters: ..."), so we let it do that job.
    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
        if name in WRITE_TOOL_NAMES:
            if writes is None:
                # The same wording the model would get for any tool that does not exist here.
                log.info("refused %s: server is read-only", name)
                raise ValueError(f"Unknown tool '{name}'. This server is read-only (started without --allow-writes).")
            result, error = writes.call(name, arguments or {})
        else:
            result, error, _ = execute_tool(con, name, arguments or {})
        log.info("call %s(%s) -> %s", name, json.dumps(arguments or {}), "error" if error else "ok")
        if error:
            raise ValueError(error)    # the SDK converts this into a result with isError=true
        # Tool results travel as a list of content blocks. Ours is always one block of JSON text.
        return [types.TextContent(type="text", text=json.dumps(result, default=str))]

    return server


async def serve(con, *, writes: WriteActions | None = None) -> None:
    """Run the server over stdio until the client disconnects."""
    server = build_server(con, writes=writes)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
