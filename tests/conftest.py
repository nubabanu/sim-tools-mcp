# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

from __future__ import annotations

import pytest

import bench  # noqa: F401  # before torch loads: one MKL thread in every thread (bench/__init__.py)
from sim_tools_mcp.tools import ToolBox


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
def toolbox() -> ToolBox:
    return ToolBox.load()
