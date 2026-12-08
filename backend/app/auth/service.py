"""Self-contained SQLite + PBKDF2 + Google OAuth authentication service."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from typing import Any

from .. import storage

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PBKDF2_ITERATIONS = 310_000
SESSION_TTL_SECONDS = 24 * 3600
REMEMBER_TTL_SECONDS = 30 * 24 * 3600
OAUTH_STATE_TTL_SECONDS = 600
GOOGLE_ONLY_PASSWORD_SENTINEL = "!google-oauth-only"

_READY_DATABASES=set()

_PROCESS_STATE_SECRET = secrets.token_hex(32)


class AuthError(Exception):
    """Domain error mapped cleanly to HTTP status codes by the router."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def ensure_tables() -> None:
    """Idempotently create auth tables and migrate user-isolation columns."""
    database=str(storage.DB)
    if database in _READY_DATABASES and storage.DB.exists():return
    with storage.db() as conn:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS auth_users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'local',
                google_sub TEXT,
                avatar_url TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_auth_users_email ON auth_users(email);
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                remember_me INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                FOREIGN KEY(user_id) REFERENCES auth_users(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
            """
        )

        # Safe additive migration for existing auth_users tables created before Google OAuth
        user_cols = {r[1] for r in conn.execute("PRAGMA table_info(auth_users)")}
        if "google_sub" not in user_cols:
            conn.execute("ALTER TABLE auth_users ADD COLUMN google_sub TEXT")
        if "avatar_url" not in user_cols:
            conn.execute("ALTER TABLE auth_users ADD COLUMN avatar_url TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_auth_users_google_sub ON auth_users(google_sub) WHERE google_sub IS NOT NULL"
        )

        # Safe additive migration for per-user private workspace isolation
        for table_name in ("traces", "documents", "attachments", "activity_events"):
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            ).fetchone()
            if not exists:
                continue
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table_name})")}
            if "owner_id" not in cols:
                conn.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN owner_id TEXT NOT NULL DEFAULT '__local__'"
                )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_name}_owner ON {table_name}(owner_id)"
            )


    _READY_DATABASES.add(database)

def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or len(cleaned) > 254 or not EMAIL_RE.match(cleaned):
        raise AuthError("Enter a valid email address.", status_code=422)
    return cleaned


def validate_full_name(full_name: str) -> str:
    cleaned = " ".join((full_name or "").strip().split())
    if not cleaned or len(cleaned) > 120:
        raise AuthError("Full name must be between 1 and 120 characters.", status_code=422)
    return cleaned


def validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("Password must be at least 8 characters long.", status_code=422)
    if len(password) > 128:
        raise AuthError("Password must not exceed 128 characters.", status_code=422)
    if not password.strip():
        raise AuthError("Password cannot be blank spaces.", status_code=422)
    return password


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    if not encoded or encoded.startswith("!"):
        return False
    try:
        scheme, iter_str, salt_hex, hash_hex = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except (ValueError, TypeError):
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _public_user(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "is_guest": row["id"].startswith("guest_"),
        "email": row["email"],
        "full_name": row["full_name"],
        "provider": row["provider"],
        "avatar_url": row["avatar_url"] if "avatar_url" in row.keys() else None,
        "created_at": row["created_at"],
    }


def register_user(full_name: str, email: str, password: str) -> dict[str, Any]:
    ensure_tables()
    norm_name = validate_full_name(full_name)
    norm_email = normalize_email(email)
    valid_password = validate_password(password)
    now = time.time()
    user_id = uuid.uuid4().hex
    pw_hash = hash_password(valid_password)

    with storage.db() as conn:
        existing = conn.execute(
            "SELECT id FROM auth_users WHERE email = ?",
            (norm_email,),
        ).fetchone()
        if existing:
            raise AuthError("An account with this email already exists.", status_code=409)
        conn.execute(
            """
            INSERT INTO auth_users (id, email, full_name, password_hash, provider, google_sub, avatar_url, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'local', NULL, NULL, ?, ?)
            """,
            (user_id, norm_email, norm_name, pw_hash, now, now),
        )
        row = conn.execute(
            "SELECT id, email, full_name, provider, avatar_url, created_at FROM auth_users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return _public_user(row)


def authenticate_user(email: str, password: str) -> dict[str, Any]:
    ensure_tables()
    norm_email = normalize_email(email)
    if not password:
        raise AuthError("Password is required.", status_code=422)

    with storage.db() as conn:
        row = conn.execute(
            "SELECT id, email, full_name, password_hash, provider, avatar_url, created_at FROM auth_users WHERE email = ?",
            (norm_email,),
        ).fetchone()

    if not row or not verify_password(password, row["password_hash"]):
        raise AuthError("Invalid email or password.", status_code=401)
    return _public_user(row)


def upsert_google_user(
    google_sub: str,
    email: str,
    full_name: str,
    avatar_url: str | None = None,
    authenticated_user_id: str | None = None,
) -> dict[str, Any]:
    """Sign in an existing user (by google_sub or verified email) or create a new account."""
    ensure_tables()
    sub = (google_sub or "").strip()
    if not sub:
        raise AuthError("Google account identifier missing.", status_code=400)
    norm_email = normalize_email(email)
    fallback_name = norm_email.split("@", 1)[0]
    norm_name = " ".join((full_name or "").strip().split())[:120] or fallback_name
    clean_avatar = (avatar_url or "").strip()[:500] or None
    now = time.time()

    with storage.db() as conn:
        row = conn.execute(
            "SELECT id, email, full_name, provider, avatar_url, created_at, google_sub FROM auth_users WHERE google_sub = ?",
            (sub,),
        ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT id, email, full_name, provider, avatar_url, created_at, google_sub FROM auth_users WHERE email = ?",
                (norm_email,),
            ).fetchone()

        if row:
            if row['google_sub'] and row['google_sub']!=sub:raise AuthError("Google identity does not match the linked account.",409)
            if not row['google_sub'] and row['id']!=authenticated_user_id:
                raise AuthError("Sign in with your password first, then connect Google from this browser.",409)
            next_provider = row["provider"] if row["provider"] == "google" else "local+google"
            conn.execute(
                """
                UPDATE auth_users
                SET google_sub = COALESCE(google_sub, ?),
                    avatar_url = COALESCE(?, avatar_url),
                    provider = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (sub, clean_avatar, next_provider, now, row["id"]),
            )
            updated = conn.execute(
                "SELECT id, email, full_name, provider, avatar_url, created_at FROM auth_users WHERE id = ?",
                (row["id"],),
            ).fetchone()
            return _public_user(updated)

        user_id = uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO auth_users (id, email, full_name, password_hash, provider, google_sub, avatar_url, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'google', ?, ?, ?, ?)
            """,
            (user_id, norm_email, norm_name, GOOGLE_ONLY_PASSWORD_SENTINEL, sub, clean_avatar, now, now),
        )
        created = conn.execute(
            "SELECT id, email, full_name, provider, avatar_url, created_at FROM auth_users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return _public_user(created)


def create_session(user_id: str, remember_me: bool = True) -> dict[str, Any]:
    ensure_tables()
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    now = time.time()
    ttl = REMEMBER_TTL_SECONDS if remember_me else SESSION_TTL_SECONDS
    expires_at = now + ttl

    with storage.db() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            """
            INSERT INTO auth_sessions (token_hash, user_id, remember_me, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (token_hash, user_id, 1 if remember_me else 0, now, expires_at),
        )
    return {
        "token": raw_token,
        "expires_at": expires_at,
        "remember_me": bool(remember_me),
    }


def get_user_by_token(raw_token: str) -> dict[str, Any] | None:
    if not raw_token or not raw_token.strip():
        return None
    ensure_tables()
    token_hash = _hash_token(raw_token.strip())
    now = time.time()

    with storage.db() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        row = conn.execute(
            """
            SELECT u.id, u.email, u.full_name, u.provider, u.avatar_url, u.created_at, s.expires_at, s.remember_me
            FROM auth_sessions s
            JOIN auth_users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?
            """,
            (token_hash, now),
        ).fetchone()

    if not row:
        return None
    user = _public_user(row)
    user["expires_at"] = row["expires_at"]
    user["remember_me"] = bool(row["remember_me"])
    return user


def revoke_session(raw_token: str) -> bool:
    if not raw_token or not raw_token.strip():
        return False
    ensure_tables()
    token_hash = _hash_token(raw_token.strip())
    with storage.db() as conn:
        cur = conn.execute(
            "DELETE FROM auth_sessions WHERE token_hash = ?",
            (token_hash,),
        )
    return cur.rowcount > 0


def _state_signing_key() -> bytes:
    env_secret = (os.getenv("AUTH_SESSION_SECRET") or "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    try:
        stored = storage.config("auth_state_secret")
        if not stored:
            stored = secrets.token_hex(32)
            storage.set_config("auth_state_secret", stored)
        return str(stored).encode("utf-8")
    except Exception:
        return _PROCESS_STATE_SECRET.encode("utf-8")


def sign_oauth_state(payload: dict[str, Any]) -> str:
    data = {
        **payload,
        "nonce": secrets.token_urlsafe(16),
        "ts": time.time(),
    }
    raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_state_signing_key(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_oauth_state(token: str, cookie_token: str | None) -> dict[str, Any]:
    if not token or not cookie_token or not hmac.compare_digest(token, cookie_token):
        raise AuthError("Invalid or missing OAuth state.", status_code=400)
    try:
        b64, sig = token.split(".", 1)
    except ValueError as exc:
        raise AuthError("Malformed OAuth state.", status_code=400) from exc
    expected_sig = hmac.new(_state_signing_key(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise AuthError("Invalid OAuth state signature.", status_code=400)
    padded = b64 + "=" * (-len(b64) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    except Exception as exc:
        raise AuthError("Corrupted OAuth state.", status_code=400) from exc
    ts = float(data.get("ts") or 0)
    if time.time() - ts > OAUTH_STATE_TTL_SECONDS:
        raise AuthError("OAuth login session expired. Please try again.", status_code=400)
    return data


def google_oauth_config() -> dict[str, str]:
    # Read only OAuth settings from the same project .env on sign-in/status requests.
    # Credentials added after startup must not require restarting the inference engine.
    from dotenv import dotenv_values
    from ..configuration import env_path
    path=env_path()
    values=dotenv_values(path) if path.is_file() else {}
    def value(name):
        return (values.get(name) or os.getenv(name) or "").strip()
    return {
        "client_id": value("GOOGLE_OAUTH_CLIENT_ID"),
        "client_secret": value("GOOGLE_OAUTH_CLIENT_SECRET"),
        "redirect_uri": value("GOOGLE_OAUTH_REDIRECT_URI"),
    }


def google_oauth_status() -> dict[str, Any]:
    cfg = google_oauth_config()
    configured = bool(cfg["client_id"] and cfg["client_secret"])
    return {
        "configured": configured,
        "provider": "google",
        "login_url": "/api/auth/google/login",
        "redirect_uri": cfg["redirect_uri"] or None,
        "message": (
            "Google OAuth is configured on this server."
            if configured
            else "Google OAuth is not configured on this local server. Set GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET in .env."
        ),
    }
