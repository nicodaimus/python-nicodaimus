"""Shared fixtures for nicodAImus client tests."""

from __future__ import annotations

import aiohttp
import pytest
from aioresponses import aioresponses


@pytest.fixture
def mock_aiohttp() -> aioresponses:  # type: ignore[misc]
    """Provide aioresponses mock for HTTP calls."""
    with aioresponses() as m:
        yield m


@pytest.fixture
async def session() -> aiohttp.ClientSession:  # type: ignore[misc]
    """Provide an aiohttp client session."""
    async with aiohttp.ClientSession() as s:
        yield s
