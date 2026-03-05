"""Tests for the nicodAImus API client."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import aiohttp
import pytest

from nicodaimus import (
    NicodaimusAuthError,
    NicodaimusClient,
    NicodaimusConnectionError,
    NicodaimusError,
    NicodaimusRateLimitError,
)

if TYPE_CHECKING:
    from aioresponses import aioresponses

BASE_URL = "https://test.nicodaimus.com/v1"
API_KEY = "sk-test-key-123456"
COMPLETIONS_URL = f"{BASE_URL}/chat/completions"


# -- Fixtures --


def _make_client(session: aiohttp.ClientSession) -> NicodaimusClient:
    return NicodaimusClient(api_key=API_KEY, session=session, base_url=BASE_URL)


def _chat_response(
    content: str = "Hello!",
    model: str = "auto",
    tool_calls: list[dict] | None = None,
) -> dict:
    """Build a non-streaming chat completion response."""
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test123",
        "object": "chat.completion",
        "created": 1741234567,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


def _sse_chunks(
    chunks: list[dict],
    include_done: bool = True,
) -> str:
    """Build SSE response body from chunk dicts."""
    lines = []
    for chunk in chunks:
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    if include_done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines)


def _text_chunk(content: str, chunk_id: str = "chatcmpl-test123") -> dict:
    """Build a streaming text content chunk."""
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1741234567,
        "model": "auto",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }
        ],
    }


def _role_chunk(chunk_id: str = "chatcmpl-test123") -> dict:
    """Build the initial role assignment chunk."""
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1741234567,
        "model": "auto",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": None,
            }
        ],
    }


def _tool_call_chunk(
    index: int,
    tc_id: str | None,
    name: str | None,
    arguments: str,
    chunk_id: str = "chatcmpl-test123",
) -> dict:
    """Build a streaming tool call delta chunk."""
    tc: dict = {"index": index, "function": {"arguments": arguments}}
    if tc_id:
        tc["id"] = tc_id
        tc["type"] = "function"
    if name:
        tc["function"]["name"] = name
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1741234567,
        "model": "auto",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [tc]},
                "finish_reason": None,
            }
        ],
    }


def _finish_chunk(
    finish_reason: str = "stop",
    chunk_id: str = "chatcmpl-test123",
) -> dict:
    """Build the finish chunk."""
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1741234567,
        "model": "auto",
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }
        ],
    }


# -- validate_connection tests --


async def test_validate_connection_success(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test successful API key validation."""
    mock_aiohttp.post(COMPLETIONS_URL, payload=_chat_response("hi"))
    client = _make_client(session)
    result = await client.validate_connection()
    assert result is True


async def test_validate_connection_invalid_auth(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test validation with invalid API key."""
    mock_aiohttp.post(
        COMPLETIONS_URL,
        status=401,
        payload={
            "error": {"message": "Invalid API key", "type": "invalid_api_key_error"}
        },
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusAuthError, match="Invalid API key"):
        await client.validate_connection()


async def test_validate_connection_revoked_key(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test validation with revoked API key."""
    mock_aiohttp.post(
        COMPLETIONS_URL,
        status=403,
        payload={
            "error": {
                "message": "API key has been revoked",
                "type": "revoked_api_key_error",
            }
        },
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusAuthError, match="revoked"):
        await client.validate_connection()


async def test_validate_connection_unreachable(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test validation when API is unreachable."""
    mock_aiohttp.post(
        COMPLETIONS_URL, exception=aiohttp.ClientError("Connection refused")
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusConnectionError, match="Cannot connect"):
        await client.validate_connection()


async def test_validate_connection_timeout(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test validation when API times out."""
    mock_aiohttp.post(COMPLETIONS_URL, exception=TimeoutError())
    client = _make_client(session)
    with pytest.raises(NicodaimusConnectionError, match="timed out"):
        await client.validate_connection()


# -- chat_completion tests --


async def test_chat_completion_simple(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test a simple non-streaming chat completion."""
    mock_aiohttp.post(COMPLETIONS_URL, payload=_chat_response("Hello!"))
    client = _make_client(session)

    result = await client.chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert result.id == "chatcmpl-test123"
    assert result.model == "auto"
    assert len(result.choices) == 1
    assert result.choices[0].message.role == "assistant"
    assert result.choices[0].message.content == "Hello!"
    assert result.choices[0].finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.total_tokens == 15


async def test_chat_completion_with_tool_calls(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test non-streaming response with tool calls."""
    tool_calls = [
        {
            "id": "call_abc123",
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "arguments": '{"entity_id": "light.living_room"}',
            },
        }
    ]
    mock_aiohttp.post(
        COMPLETIONS_URL,
        payload=_chat_response(content="", tool_calls=tool_calls),
    )
    client = _make_client(session)

    result = await client.chat_completion(
        messages=[{"role": "user", "content": "Turn on the living room light"}],
        tools=[{"type": "function", "function": {"name": "HassTurnOn"}}],
    )

    assert result.choices[0].message.tool_calls is not None
    tc = result.choices[0].message.tool_calls[0]
    assert tc.id == "call_abc123"
    assert tc.function.name == "HassTurnOn"
    assert tc.function.arguments == '{"entity_id": "light.living_room"}'


async def test_chat_completion_auth_error(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test non-streaming auth error."""
    mock_aiohttp.post(
        COMPLETIONS_URL,
        status=401,
        payload={"error": {"message": "Invalid API key"}},
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusAuthError):
        await client.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
        )


async def test_chat_completion_rate_limit(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test non-streaming rate limit error with retry-after."""
    mock_aiohttp.post(
        COMPLETIONS_URL,
        status=429,
        headers={"Retry-After": "86400"},
        payload={"error": {"message": "Rate limit exceeded"}},
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusRateLimitError) as exc_info:
        await client.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
        )
    assert exc_info.value.retry_after == 86400


async def test_chat_completion_server_error(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test non-streaming server error."""
    mock_aiohttp.post(
        COMPLETIONS_URL,
        status=502,
        payload={"error": {"message": "Upstream service error"}},
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusError, match="502"):
        await client.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
        )


# -- chat_completion_stream tests --


async def test_stream_simple_text(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test streaming a simple text response."""
    body = _sse_chunks(
        [
            _role_chunk(),
            _text_chunk("Hello"),
            _text_chunk(" world!"),
            _finish_chunk(),
        ]
    )
    mock_aiohttp.post(COMPLETIONS_URL, body=body, content_type="text/event-stream")
    client = _make_client(session)

    chunks = []
    async for chunk in client.chat_completion_stream(
        messages=[{"role": "user", "content": "Hi"}],
    ):
        chunks.append(chunk)

    assert len(chunks) == 4
    # First chunk: role
    assert chunks[0].choices[0].delta.role == "assistant"
    # Middle chunks: text
    assert chunks[1].choices[0].delta.content == "Hello"
    assert chunks[2].choices[0].delta.content == " world!"
    # Last chunk: finish
    assert chunks[3].choices[0].finish_reason == "stop"


async def test_stream_tool_calls(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test streaming with tool call deltas."""
    body = _sse_chunks(
        [
            _role_chunk(),
            _tool_call_chunk(0, "call_abc", "HassTurnOn", '{"entity'),
            _tool_call_chunk(0, None, None, '_id": "light.lr"}'),
            _finish_chunk("tool_calls"),
        ]
    )
    mock_aiohttp.post(COMPLETIONS_URL, body=body, content_type="text/event-stream")
    client = _make_client(session)

    chunks = []
    async for chunk in client.chat_completion_stream(
        messages=[{"role": "user", "content": "Turn on living room"}],
        tools=[{"type": "function", "function": {"name": "HassTurnOn"}}],
    ):
        chunks.append(chunk)

    assert len(chunks) == 4
    # First tool call chunk has id and name
    tc1 = chunks[1].choices[0].delta.tool_calls
    assert tc1 is not None
    assert tc1[0].id == "call_abc"
    assert tc1[0].function is not None
    assert tc1[0].function.name == "HassTurnOn"
    # Second tool call chunk has arguments continuation
    tc2 = chunks[2].choices[0].delta.tool_calls
    assert tc2 is not None
    assert tc2[0].function is not None
    assert tc2[0].function.arguments == '_id": "light.lr"}'


async def test_stream_auth_error(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test streaming auth error."""
    mock_aiohttp.post(
        COMPLETIONS_URL,
        status=401,
        payload={"error": {"message": "Invalid API key"}},
    )
    client = _make_client(session)
    with pytest.raises(NicodaimusAuthError):
        async for _ in client.chat_completion_stream(
            messages=[{"role": "user", "content": "Hi"}],
        ):
            pass


async def test_stream_malformed_sse_skipped(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test that malformed SSE lines are skipped gracefully."""
    body = (
        "data: {bad json}\n\n"
        f"data: {json.dumps(_text_chunk('Hello'))}\n\n"
        ": comment line\n\n"
        "data: [DONE]\n\n"
    )
    mock_aiohttp.post(COMPLETIONS_URL, body=body, content_type="text/event-stream")
    client = _make_client(session)

    chunks = []
    async for chunk in client.chat_completion_stream(
        messages=[{"role": "user", "content": "Hi"}],
    ):
        chunks.append(chunk)

    # Only the valid chunk should be yielded
    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.content == "Hello"


async def test_stream_empty_lines_ignored(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test that empty lines in SSE stream are ignored."""
    body = f"\n\ndata: {json.dumps(_text_chunk('Hello'))}\n\n\ndata: [DONE]\n\n"
    mock_aiohttp.post(COMPLETIONS_URL, body=body, content_type="text/event-stream")
    client = _make_client(session)

    chunks = []
    async for chunk in client.chat_completion_stream(
        messages=[{"role": "user", "content": "Hi"}],
    ):
        chunks.append(chunk)

    assert len(chunks) == 1


# -- Model parsing tests --


async def test_chat_response_without_usage(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test parsing response without usage field."""
    response = _chat_response("Hello!")
    del response["usage"]
    mock_aiohttp.post(COMPLETIONS_URL, payload=response)
    client = _make_client(session)

    result = await client.chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
    )
    assert result.usage is None


async def test_base_url_trailing_slash_stripped(
    session: aiohttp.ClientSession,
) -> None:
    """Test that trailing slash is stripped from base URL."""
    client = NicodaimusClient(
        api_key="sk-test",
        session=session,
        base_url="https://test.com/v1/",
    )
    assert client.base_url == "https://test.com/v1"


async def test_stream_with_usage_chunk(
    mock_aiohttp: aioresponses,
    session: aiohttp.ClientSession,
) -> None:
    """Test streaming response with usage data in final chunk."""
    usage_chunk = _finish_chunk()
    usage_chunk["usage"] = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    body = _sse_chunks(
        [
            _role_chunk(),
            _text_chunk("Hi"),
            usage_chunk,
        ]
    )
    mock_aiohttp.post(COMPLETIONS_URL, body=body, content_type="text/event-stream")
    client = _make_client(session)

    chunks = []
    async for chunk in client.chat_completion_stream(
        messages=[{"role": "user", "content": "Hi"}],
    ):
        chunks.append(chunk)

    assert len(chunks) == 3
    assert chunks[2].usage is not None
    assert chunks[2].usage.total_tokens == 15
