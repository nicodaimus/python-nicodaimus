"""Async Python client for the nicodAImus API."""

from __future__ import annotations

from .client import DEFAULT_BASE_URL, NicodaimusClient
from .exceptions import (
    NicodaimusAuthError,
    NicodaimusConnectionError,
    NicodaimusError,
    NicodaimusRateLimitError,
)
from .models import (
    ChatChoice,
    ChatChunk,
    ChatResponse,
    ChunkChoice,
    ChunkDelta,
    FunctionCall,
    Message,
    ToolCall,
    ToolCallDelta,
    Usage,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BASE_URL",
    "ChatChoice",
    "ChatChunk",
    "ChatResponse",
    "ChunkChoice",
    "ChunkDelta",
    "FunctionCall",
    "Message",
    "NicodaimusAuthError",
    "NicodaimusClient",
    "NicodaimusConnectionError",
    "NicodaimusError",
    "NicodaimusRateLimitError",
    "ToolCall",
    "ToolCallDelta",
    "Usage",
]
