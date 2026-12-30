"""MCP server — exposes amorphouspy API tools to LLM clients.

Uses the ``mcp`` SDK's :class:`~mcp.server.mcpserver.MCPServer` to register the
existing FastAPI endpoint functions as MCP tools. Synchronous endpoints are
wrapped by :func:`_offload_sync` so their (potentially blocking) IO runs in a
worker thread instead of on the event loop.

The :class:`MCPRouteMiddleware` ASGI middleware routes ``/mcp`` requests to the
MCP server while all other traffic passes through to the FastAPI application.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.concurrency import run_in_threadpool

from .auth import caller_identity, format_identity
from .config import MCP_HOST

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# Name of the extra keyword argument through which MCPServer injects its
# per-call :class:`Context` into the tool wrapper (see :func:`_offload_sync`).
_CTX_KWARG = "_mcp_ctx"

# ---------------------------------------------------------------------------
# MCP server instance
# ---------------------------------------------------------------------------

MCP_INSTRUCTIONS = """\
You are interacting with the **amorphouspy glass simulation API**.

**Always present the `visualization_url`** (or the `urls.visualization` field)
from every job response to the user — it links to an interactive HTML
dashboard with RDF plots, bond-angle distributions, and 3-D structure viewers.

Typical workflow:
1. `submit_job` — submit a simulation (returns job ID + URLs).
2. `get_job_status` — poll until status is "completed".
3. `get_job_results` — retrieve analysis data.
4. `get_job_settings` — inspect the original submission parameters.
5. `search_jobs` — find existing results for similar compositions.
6. `list_glasses` / `lookup_glass` — browse available compositions.
"""

mcp = MCPServer(
    "amorphouspy",
    instructions=MCP_INSTRUCTIONS,
)


def _offload_sync(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an endpoint so MCP runs it off the event loop and reports HTTP errors.

    MCPServer executes synchronous tool functions inline on the asyncio event
    loop (``func_metadata.call_fn_with_arg_validation`` calls ``fn(...)``
    directly when the function is not a coroutine). Any blocking IO inside such
    a tool — e.g. reading executorlib HDF5 caches — would therefore freeze the
    entire single-worker server.

    Wrapping the function in an ``async`` shim that offloads to Starlette's
    worker-thread pool keeps the event loop responsive. ``functools.wraps``
    preserves ``__wrapped__`` so ``inspect.signature`` (used by MCPServer to build
    the tool schema) still resolves the original signature and annotations.

    ``HTTPException`` is re-raised as :class:`ToolError`: MCPServer hides the
    message of any other exception, so clients would only see
    ``Error executing tool <name>`` instead of e.g. a 422 validation detail.

    The wrapper also logs the tool name, the forwarded caller identity and the
    *names* (never values) of the supplied arguments. MCPServer finds the
    ``Context`` parameter via the annotations, while the tool schema is built
    from the original signature, so the extra parameter stays invisible to
    clients.
    """

    @functools.wraps(fn)
    async def _async_tool(**kwargs: object) -> object:
        ctx = kwargs.pop(_CTX_KWARG, None)
        _log_tool_call(_async_tool.__name__, ctx, kwargs)
        try:
            if inspect.iscoroutinefunction(fn):
                return await fn(**kwargs)
            return await run_in_threadpool(fn, **kwargs)
        except HTTPException as exc:
            msg = f"HTTP {exc.status_code}: {exc.detail}"
            raise ToolError(msg) from exc

    _async_tool.__annotations__ = {**fn.__annotations__, _CTX_KWARG: Context}
    return _async_tool


def _log_tool_call(name: str, ctx: object, kwargs: dict[str, object]) -> None:
    """Log an MCP tool call with the caller identity and supplied argument names."""
    try:
        headers = ctx.headers if isinstance(ctx, Context) else None
    except ValueError:  # Context outside of a request
        headers = None
    args = ",".join(k for k, v in kwargs.items() if v is not None)
    logger.info("MCP %s(%s) by %s", name, args, format_identity(caller_identity(headers)))


def register_tools() -> None:
    """Register FastAPI endpoint functions as MCP tools.

    Called from ``app.py`` after routers are loaded to avoid circular imports.
    Only data-returning endpoints are registered — human-facing HTML
    (``visualize_job``) and raw file downloads (``get_structure``) are excluded.
    """
    from amorphouspy_api.routers.glasses import list_glasses, lookup_glass
    from amorphouspy_api.routers.jobs import (
        cancel_job,
        get_job_results,
        get_job_settings,
        get_job_status,
        get_single_result,
        search_jobs,
        submit_job,
    )

    for fn in [
        submit_job,
        search_jobs,
        get_job_status,
        cancel_job,
        get_job_settings,
        get_job_results,
        get_single_result,
        list_glasses,
        lookup_glass,
    ]:
        mcp.add_tool(_offload_sync(fn))

    for tool in mcp._tool_manager._tools.values():
        _compact_schema(tool.parameters)


# ---------------------------------------------------------------------------
# Schema helpers — reduce MCP tool token cost
# ---------------------------------------------------------------------------

# Expert settings with sensible server defaults. They are hidden from the
# model-facing MCP schema only; the REST API and argument validation still
# accept them.
MCP_HIDDEN_FIELDS = frozenset(
    {
        "cores",
        "n_jobs",
        "timestep",
        "n_dump",
        "n_print_thermo",
        "melt_quench_trajectory_storage_mode",
        "structural_analysis_trajectory_storage_mode",
    }
)


def _compact_schema(schema: dict) -> None:
    """Shrink a tool input schema in-place without changing accepted arguments."""
    _strip_titles(schema)
    _hide_fields(schema)
    _collapse_nullable(schema)
    for definition in schema.get("$defs", {}).values():
        _shorten_docstring(definition)
    _prune_unused_defs(schema)


def _hide_fields(obj: dict | list) -> None:
    """Remove :data:`MCP_HIDDEN_FIELDS` from every ``properties`` mapping."""
    if isinstance(obj, dict):
        props = obj.get("properties")
        if isinstance(props, dict):
            for name in MCP_HIDDEN_FIELDS & props.keys():
                del props[name]
            if "required" in obj:
                obj["required"] = [r for r in obj["required"] if r not in MCP_HIDDEN_FIELDS]
        for v in obj.values():
            _hide_fields(v)
    elif isinstance(obj, list):
        for v in obj:
            _hide_fields(v)


def _collapse_nullable(obj: dict | list) -> None:
    """Replace ``anyOf: [X, null], default: null`` by plain ``X``.

    Only applied when the default is ``null`` so omitting the field keeps the
    same meaning. Fields whose ``None`` differs from their default keep the
    explicit null branch.
    """
    if isinstance(obj, dict):
        any_of = obj.get("anyOf")
        if isinstance(any_of, list) and {"type": "null"} in any_of and obj.get("default", None) is None:
            rest = [s for s in any_of if s != {"type": "null"}]
            obj.pop("default", None)
            if len(rest) == 1 and not (rest[0].keys() & obj.keys() - {"anyOf"}):
                del obj["anyOf"]
                obj.update(rest[0])
            else:
                obj["anyOf"] = rest
        for v in obj.values():
            _collapse_nullable(v)
    elif isinstance(obj, list):
        for v in obj:
            _collapse_nullable(v)


def _shorten_docstring(definition: dict) -> None:
    """Keep only the summary paragraph of a model docstring used as description."""
    desc = definition.get("description")
    if isinstance(desc, str):
        definition["description"] = desc.split("\n\n", 1)[0].replace("\n", " ").strip()


def _prune_unused_defs(schema: dict) -> None:
    """Drop ``$defs`` entries that are no longer referenced (e.g. hidden enums)."""
    defs = schema.get("$defs")
    if not defs:
        return
    while True:
        text = json.dumps({k: v for k, v in schema.items() if k != "$defs"}) + json.dumps(defs)
        unused = [name for name in defs if f'"#/$defs/{name}"' not in text]
        if not unused:
            break
        for name in unused:
            del defs[name]
    if not defs:
        del schema["$defs"]


def _strip_titles(obj: dict | list) -> None:
    """Remove ``title`` keys from a JSON schema dict in-place (recursive)."""
    if isinstance(obj, dict):
        obj.pop("title", None)
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _strip_titles(v)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _strip_titles(v)


# ---------------------------------------------------------------------------
# ASGI middleware for routing /mcp -> MCP server
# ---------------------------------------------------------------------------


class MCPRouteMiddleware:
    """ASGI middleware that routes ``/mcp`` requests to the MCP server.

    All other requests are passed through to the wrapped application.
    """

    def __init__(self, app) -> None:  # noqa: D107
        self.app = app
        self.mcp_app = mcp.streamable_http_app(stateless_http=True, host=MCP_HOST)

    async def __call__(self, scope, receive, send) -> None:
        """Route ``/mcp`` to the MCP app, everything else to the wrapped app."""
        if scope["type"] == "http" and scope["path"].rstrip("/") == "/mcp":
            # MCP app routes at /mcp already
            await self.mcp_app(scope, receive, send)
        else:
            await self.app(scope, receive, send)
