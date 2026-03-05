"""Typed response models for the nicodAImus API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class FunctionCall:
    """A function call within a tool call."""

    name: str
    arguments: str  # JSON-encoded string


@dataclass(slots=True)
class ToolCall:
    """A tool call from the model."""

    id: str
    type: str  # "function"
    function: FunctionCall


@dataclass(slots=True)
class Message:
    """A chat message."""

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


@dataclass(slots=True)
class Usage:
    """Token usage statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class ChatChoice:
    """A single choice in a chat completion response."""

    index: int
    message: Message
    finish_reason: str | None = None


@dataclass(slots=True)
class ChatResponse:
    """A non-streaming chat completion response."""

    id: str
    model: str
    choices: list[ChatChoice]
    usage: Usage | None = None
    created: int = 0
    object: str = "chat.completion"


@dataclass(slots=True)
class ToolCallDelta:
    """A partial tool call delta in a streaming chunk."""

    index: int
    id: str | None = None
    type: str | None = None
    function: FunctionCall | None = None


@dataclass(slots=True)
class ChunkDelta:
    """A delta within a streaming chunk choice."""

    role: str | None = None
    content: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


@dataclass(slots=True)
class ChunkChoice:
    """A single choice in a streaming chunk."""

    index: int
    delta: ChunkDelta
    finish_reason: str | None = None


@dataclass(slots=True)
class ChatChunk:
    """A streaming chat completion chunk."""

    id: str
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None
    created: int = 0
    object: str = "chat.completion.chunk"


def parse_chat_response(data: dict[str, Any]) -> ChatResponse:
    """Parse a JSON dict into a ChatResponse."""
    choices = []
    for c in data.get("choices", []):
        msg_data = c.get("message", {})
        tool_calls = None
        if raw_tcs := msg_data.get("tool_calls"):
            tool_calls = [
                ToolCall(
                    id=tc["id"],
                    type=tc.get("type", "function"),
                    function=FunctionCall(
                        name=tc["function"]["name"],
                        arguments=tc["function"]["arguments"],
                    ),
                )
                for tc in raw_tcs
            ]
        choices.append(
            ChatChoice(
                index=c.get("index", 0),
                message=Message(
                    role=msg_data.get("role", "assistant"),
                    content=msg_data.get("content"),
                    tool_calls=tool_calls,
                ),
                finish_reason=c.get("finish_reason"),
            )
        )

    usage = None
    if raw_usage := data.get("usage"):
        usage = Usage(
            prompt_tokens=raw_usage.get("prompt_tokens", 0),
            completion_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
        )

    return ChatResponse(
        id=data.get("id", ""),
        model=data.get("model", ""),
        choices=choices,
        usage=usage,
        created=data.get("created", 0),
        object=data.get("object", "chat.completion"),
    )


def parse_chat_chunk(data: dict[str, Any]) -> ChatChunk:
    """Parse a JSON dict into a ChatChunk."""
    choices = []
    for c in data.get("choices", []):
        delta_data = c.get("delta", {})
        tool_calls = None
        if raw_tcs := delta_data.get("tool_calls"):
            tool_calls = [
                ToolCallDelta(
                    index=tc.get("index", 0),
                    id=tc.get("id"),
                    type=tc.get("type"),
                    function=FunctionCall(
                        name=tc["function"].get("name", ""),
                        arguments=tc["function"].get("arguments", ""),
                    )
                    if tc.get("function")
                    else None,
                )
                for tc in raw_tcs
            ]
        choices.append(
            ChunkChoice(
                index=c.get("index", 0),
                delta=ChunkDelta(
                    role=delta_data.get("role"),
                    content=delta_data.get("content"),
                    tool_calls=tool_calls,
                ),
                finish_reason=c.get("finish_reason"),
            )
        )

    usage = None
    if raw_usage := data.get("usage"):
        usage = Usage(
            prompt_tokens=raw_usage.get("prompt_tokens", 0),
            completion_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
        )

    return ChatChunk(
        id=data.get("id", ""),
        model=data.get("model", ""),
        choices=choices,
        usage=usage,
        created=data.get("created", 0),
        object=data.get("object", "chat.completion.chunk"),
    )
