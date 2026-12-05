# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""Ways to reach the server: a real stdio subprocess (what a host does) or in memory (tests)."""

from __future__ import annotations

import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from mcp import Client, StdioServerParameters

from sim_tools_mcp.server import build_server
from sim_tools_mcp.tools import ToolBox


def stdio_params(int8: bool = False) -> StdioServerParameters:
    args = ["-m", "sim_tools_mcp"] + (["--int8-for-testing"] if int8 else [])
    return StdioServerParameters(command=sys.executable, args=args)


@asynccontextmanager
async def connect(transport: str = "stdio", int8: bool = False) -> AsyncIterator[Any]:
    target = stdio_params(int8) if transport == "stdio" else build_server(ToolBox.load(int8=int8))
    async with Client(target) as client:
        await client.list_tools()
        yield client


@dataclass
class Reply:
    envelope: dict[str, Any]
    is_error: bool
    chars: int
    client_ms: float


async def call(client: Any, tool: str, args: Any) -> Reply:
    start = time.perf_counter()
    result = await client.call_tool(tool, args)
    ms = 1000.0 * (time.perf_counter() - start)
    return Reply(result.structured_content, result.is_error, len(result.content[0].text), ms)
