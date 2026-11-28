from __future__ import annotations

import pytest

from sim_tools_mcp.tools import ToolBox


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
def toolbox() -> ToolBox:
    return ToolBox.load()
