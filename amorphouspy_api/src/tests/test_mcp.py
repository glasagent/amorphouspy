from __future__ import annotations

import asyncio

import pytest
from amorphouspy_api.app import app
from amorphouspy_api.mcp_server import MCP_INSTRUCTIONS, mcp
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

# ---------------------------------------------------------------------------
# MCP server configuration
# ---------------------------------------------------------------------------


def test_mcp_instructions_set() -> None:
    """The MCP server must have instructions for LLM clients."""
    assert MCP_INSTRUCTIONS
    assert "visualization" in MCP_INSTRUCTIONS.lower()


def test_mcp_exposes_expected_tools() -> None:
    """Key API endpoints should be exposed as MCP tools."""
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert len(tools) > 0, "MCP server has no tools registered"
    # Core workflow tools should be present
    assert "submit_job" in tool_names
    assert "search_jobs" in tool_names
    assert "get_job_status" in tool_names
    assert "get_job_results" in tool_names


def test_mcp_excludes_human_facing_endpoints() -> None:
    """HTML visualization and raw structure download should not be MCP tools."""
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert not any("visualize" in n for n in tool_names), (
        f"visualize endpoint should not be an MCP tool, found: {[n for n in tool_names if 'visualize' in n]}"
    )
    assert not any("structure" in n and "characterization" not in n for n in tool_names), (
        f"structure download endpoint should not be an MCP tool, found: "
        f"{[n for n in tool_names if 'structure' in n and 'characterization' not in n]}"
    )


def test_mcp_tools_are_all_async() -> None:
    """Every registered MCP tool must run asynchronously.

    MCPServer executes synchronous tool functions inline on the event loop, so a
    blocking call inside one would freeze the whole single-worker server. The
    ``_offload_sync`` wrapper converts our synchronous FastAPI endpoints into
    coroutines that run in a worker thread. This test fails if any tool is
    registered as a plain synchronous function (i.e. the wrapper was bypassed).
    """
    registered = mcp._tool_manager._tools
    assert registered, "MCP server has no tools registered"
    sync_tools = [name for name, tool in registered.items() if not tool.is_async]
    assert not sync_tools, (
        f"These MCP tools are synchronous and would block the event loop: {sync_tools}. "
        "Wrap them with _offload_sync (or define them as 'async def')."
    )


def test_mcp_submit_job_schema_is_compact() -> None:
    """submit_job schema drops null wrappers, expert fields and docstring bodies."""
    schema = mcp._tool_manager._tools["submit_job"].parameters
    defs = schema["$defs"]
    melt_quench = defs["MeltQuenchParams"]["properties"]
    assert melt_quench["melt_temperature"] == {
        "description": melt_quench["melt_temperature"]["description"],
        "type": "number",
    }
    assert "cores" not in melt_quench
    assert "melt_quench_trajectory_storage_mode" not in melt_quench
    assert "MeltQuenchTrajectoryStorageMode" not in defs
    assert "timestep" not in defs["VdosAnalysis"]["properties"]
    # A None that differs from the default must stay expressible.
    assert {"type": "null"} in defs["ViscosityAnalysis"]["properties"]["max_lag"]["anyOf"]
    assert defs["Composition"]["description"] == "Oxide glass composition (mol%)."


def test_mcp_submit_job_accepts_hidden_fields() -> None:
    """Fields hidden from the schema are still validated and accepted."""
    tool = mcp._tool_manager._tools["submit_job"]
    model = tool.fn_metadata.arg_model.model_validate(
        {"submission": {"composition": {"SiO2": 100}, "simulation": {"cores": 4}}}
    )
    assert model.submission.simulation.cores == 4


def test_mcp_tool_reports_http_error_detail() -> None:
    """HTTPException details must reach the MCP client instead of a generic error."""
    args = {"submission": {"composition": {"SiO2": 70, "Na2O": 20, "H2O": 10}, "potential": "grace"}}
    with pytest.raises(ToolError, match=r"HTTP 422: .*target_density"):
        asyncio.run(mcp.call_tool("submit_job", args))


# ---------------------------------------------------------------------------
# MCP HTTP transport
# ---------------------------------------------------------------------------


def test_mcp_endpoint_reachable() -> None:
    """The /mcp endpoint should respond (not 404) and handle JSON-RPC POSTs."""
    with TestClient(app, raise_server_exceptions=False) as c:
        # Plain GET should not be 404 (proves the middleware works)
        resp = c.get("/mcp")
        assert resp.status_code != 404

        # JSON-RPC POST should also not be 404
        resp = c.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "clientInfo": {"name": "test", "version": "0.1"},
                    "capabilities": {},
                },
                "id": 1,
            },
        )
        assert resp.status_code != 404


def test_mcp_tool_call_logs_caller_identity(caplog: pytest.LogCaptureFixture) -> None:
    """Tool calls log the forwarded identity and argument names, never argument values."""
    from types import SimpleNamespace

    import jwt
    from mcp.server.mcpserver import Context

    token = jwt.encode(
        {"preferred_username": "a@example.com", "oid": "oid-1"}, "unknown-signing-key-of-the-token-issuer"
    )
    request = SimpleNamespace(headers={"x-forwarded-authorization": f"Bearer {token}"})
    ctx = Context(request_context=SimpleNamespace(request=request), mcp_server=mcp)
    with caplog.at_level("INFO", logger="amorphouspy_api.mcp_server"):
        asyncio.run(mcp.call_tool("list_glasses", {"tag": "secret-tag"}, context=ctx))
    records = [r.getMessage() for r in caplog.records if r.name == "amorphouspy_api.mcp_server"]
    assert records == ["MCP list_glasses(tag) by email=a@example.com oid=oid-1"]
    assert "secret-tag" not in caplog.text
