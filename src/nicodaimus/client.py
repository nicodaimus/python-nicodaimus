"""Async client for the nicodAImus API."""

from __future__ import annotations

import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any

import aiohttp

from .exceptions import (
    NicodaimusAuthError,
    NicodaimusConnectionError,
    NicodaimusError,
    NicodaimusRateLimitError,
)
from .models import ChatChunk, ChatResponse, parse_chat_chunk, parse_chat_response

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://chat.nicodaimus.com/v1"
DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=60)
VALIDATION_TIMEOUT = aiohttp.ClientTimeout(total=15)


class NicodaimusClient:
    """Async client for the nicodAImus API.

    The client does not own the aiohttp session - the caller is responsible
    for session lifecycle. This supports Home Assistant's managed session
    pattern (inject-websession quality scale rule).
    """

    def __init__(
        self,
        api_key: str,
        session: aiohttp.ClientSession,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self._api_key = api_key
        self._session = session
        self._base_url = base_url.rstrip("/")

    @property
    def base_url(self) -> str:
        """Return the API base URL."""
        return self._base_url

    def _headers(self) -> dict[str, str]:
        """Build request headers."""
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def _handle_error_response(self, resp: aiohttp.ClientResponse) -> None:
        """Raise appropriate exception for non-200 responses."""
        try:
            body = await resp.json()
            err_data = body.get("error", {})
            message = err_data.get("message", resp.reason or "Unknown error")
        except (json.JSONDecodeError, aiohttp.ContentTypeError):
            message = await resp.text() or resp.reason or "Unknown error"

        if resp.status in (401, 403):
            raise NicodaimusAuthError(message)
        if resp.status == 429:
            retry_after = None
            if raw := resp.headers.get("Retry-After"):
                with contextlib.suppress(ValueError):
                    retry_after = int(raw)
            raise NicodaimusRateLimitError(message, retry_after=retry_after)
        raise NicodaimusError(f"API error ({resp.status}): {message}")

    async def validate_connection(self) -> bool:
        """Test API key validity with a minimal chat completion.

        Returns True on success. Raises NicodaimusAuthError if the key
        is invalid/revoked, NicodaimusConnectionError if unreachable.
        """
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stream": False,
        }
        try:
            async with self._session.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=VALIDATION_TIMEOUT,
            ) as resp:
                if resp.ok:
                    return True
                await self._handle_error_response(resp)
        except NicodaimusError:
            raise
        except aiohttp.ClientError as err:
            raise NicodaimusConnectionError(
                f"Cannot connect to nicodAImus API: {err}"
            ) from err
        except TimeoutError as err:
            raise NicodaimusConnectionError(
                "Connection to nicodAImus API timed out"
            ) from err
        return False  # unreachable, but satisfies mypy

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "auto",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> ChatResponse:
        """Send a non-streaming chat completion request.

        Returns a parsed ChatResponse.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        try:
            async with self._session.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=DEFAULT_TIMEOUT,
            ) as resp:
                if not resp.ok:
                    await self._handle_error_response(resp)
                data = await resp.json()
                return parse_chat_response(data)
        except NicodaimusError:
            raise
        except aiohttp.ClientError as err:
            raise NicodaimusConnectionError(
                f"Cannot connect to nicodAImus API: {err}"
            ) from err
        except TimeoutError as err:
            raise NicodaimusConnectionError(
                "Connection to nicodAImus API timed out"
            ) from err

    async def chat_completion_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "auto",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> AsyncIterator[ChatChunk]:
        """Send a streaming chat completion request.

        Yields ChatChunk objects as they arrive via SSE.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        try:
            async with self._session.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=DEFAULT_TIMEOUT,
            ) as resp:
                if not resp.ok:
                    await self._handle_error_response(resp)

                async for line_bytes in resp.content:
                    line = line_bytes.decode("utf-8").strip()
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:]  # Strip "data: " prefix
                    if data_str == "[DONE]":
                        break

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        _LOGGER.debug("Skipping malformed SSE chunk: %s", data_str)
                        continue

                    yield parse_chat_chunk(data)

        except NicodaimusError:
            raise
        except aiohttp.ClientError as err:
            raise NicodaimusConnectionError(
                f"Cannot connect to nicodAImus API: {err}"
            ) from err
        except TimeoutError as err:
            raise NicodaimusConnectionError(
                "Connection to nicodAImus API timed out"
            ) from err
