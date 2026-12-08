"""Request-scoped user ownership context for isolating private workspace data."""

from __future__ import annotations

from contextvars import ContextVar, Token

DEFAULT_OWNER = "__local__"

CURRENT_USER_ID: ContextVar[str] = ContextVar("current_user_id", default=DEFAULT_OWNER)


def current_owner() -> str:
    """Return the active user ID namespace, or '__local__' for unauthenticated/local context."""
    value = CURRENT_USER_ID.get()
    return value if value else DEFAULT_OWNER


def set_current_owner(user_id: str | None) -> Token[str]:
    """Bind the active user ID to the current async execution context."""
    return CURRENT_USER_ID.set(user_id if user_id else DEFAULT_OWNER)


def reset_current_owner(token: Token[str]) -> None:
    """Restore the previous user ID context."""
    CURRENT_USER_ID.reset(token)
