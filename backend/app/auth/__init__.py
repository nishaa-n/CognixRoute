"""Modular, self-contained authentication package for CognixRoute / NeuroRoute."""

from .context import CURRENT_USER_ID, DEFAULT_OWNER, current_owner, reset_current_owner, set_current_owner
from .router import resolve_request_user, router as auth_router
from .service import (
    AuthError,
    authenticate_user,
    create_session,
    ensure_tables,
    get_user_by_token,
    google_oauth_status,
    register_user,
    revoke_session,
    upsert_google_user,
)

__all__ = [
    "AuthError",
    "CURRENT_USER_ID",
    "DEFAULT_OWNER",
    "auth_router",
    "authenticate_user",
    "create_session",
    "current_owner",
    "ensure_tables",
    "get_user_by_token",
    "google_oauth_status",
    "register_user",
    "reset_current_owner",
    "resolve_request_user",
    "revoke_session",
    "set_current_owner",
    "upsert_google_user",
]
