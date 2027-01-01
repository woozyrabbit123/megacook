"""Errors for the jarvis consult tool, carrying the CLI exit code they map to."""
from __future__ import annotations

from . import EXIT_REFUSED, EXIT_TRANSPORT, EXIT_USAGE


class ConsultError(Exception):
    """Base error.  ``exit_code`` is what the CLI returns after printing the message."""

    exit_code = EXIT_USAGE

    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class UsageError(ConsultError):
    exit_code = EXIT_USAGE


class PolicyRefusal(ConsultError):
    """Hard limit hit before anything was sent: privacy guard, size cap or rate limit."""

    exit_code = EXIT_REFUSED


class TransportError(ConsultError):
    """No CDP endpoint, no usable seat, or the browser could not be driven."""

    exit_code = EXIT_TRANSPORT
