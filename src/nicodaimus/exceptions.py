"""Exceptions for the nicodAImus API client."""

from __future__ import annotations


class NicodaimusError(Exception):
    """Base exception for nicodAImus API errors."""


class NicodaimusAuthError(NicodaimusError):
    """Raised when the API key is invalid or revoked (HTTP 401/403)."""


class NicodaimusConnectionError(NicodaimusError):
    """Raised when the API is unreachable or times out."""


class NicodaimusRateLimitError(NicodaimusError):
    """Raised when the API rate limit is exceeded (HTTP 429)."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
