"""FastAPI router for modular CognixRoute authentication and Google OAuth 2.0."""

from __future__ import annotations

import os
import secrets
import hashlib
import base64
import time
from urllib.parse import urlencode, urlparse

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from . import service

router = APIRouter(prefix="/api/auth", tags=["auth"])

SESSION_COOKIE_NAME = "cr_session"
OAUTH_STATE_COOKIE = "cr_oauth_state"
OAUTH_PKCE_COOKIE = "cr_oauth_pkce"

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


class RegisterBody(BaseModel):
    full_name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    remember_me: bool = True


class LoginBody(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)
    remember_me: bool = True


class ForgotPasswordBody(BaseModel):
    email: str = Field(min_length=3, max_length=254)


def extract_session_token(
    request: Request | None = None,
    authorization: str | None = None,
    x_auth_token: str | None = None,
) -> str | None:
    if request is not None:
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        if cookie_val and cookie_val.strip():
            return cookie_val.strip()
    return None


def resolve_request_user(request: Request) -> dict | None:
    token = extract_session_token(
        request=request,
        authorization=request.headers.get("Authorization"),
        x_auth_token=request.headers.get("X-Auth-Token"),
    )
    user=service.get_user_by_token(token or "")
    request.state.auth_user=user
    return user


def _is_https(request: Request) -> bool:
    proto = request.url.scheme
    return proto.lower() == "https"


def _set_session_cookie(
    response: Response,
    request: Request,
    token: str,
    expires_at: float,
) -> None:
    max_age = max(60, int(expires_at - time.time()))
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def _safe_origin(raw_origin: str | None) -> str | None:
    if not raw_origin:
        return None
    parsed = urlparse(raw_origin.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    origin = f"{parsed.scheme}://{parsed.netloc}"
    allowed = {
        o.strip().rstrip("/")
        for o in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if o.strip()
    }
    if origin in allowed:
        return origin
    return None


def _resolved_redirect_uri(request: Request, client_origin: str | None = None) -> str:
    configured = service.google_oauth_config()["redirect_uri"]
    if configured:
        return configured
    safe_origin = _safe_origin(client_origin)
    if safe_origin:
        return f"{safe_origin}/api/auth/google/callback"
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
    )
    return f"{scheme}://{host}/api/auth/google/callback"


def _safe_return_to(raw_next: str | None) -> str:
    if not raw_next:
        return "/"
    value = raw_next.strip()
    if "\\" in value or any(ord(c)<32 for c in value):return "/"
    if value.startswith("/") and not value.startswith("//"):
        return value
    if _safe_origin(value):
        return value
    return "/"


def _error_redirect(return_to: str, message: str) -> RedirectResponse:
    sep = "&" if "?" in return_to else "?"
    target = f"{return_to}{sep}{urlencode({'auth_error': message})}"
    res = RedirectResponse(url=target, status_code=302)
    res.delete_cookie(key=OAUTH_STATE_COOKIE, path="/")
    res.delete_cookie(key=OAUTH_PKCE_COOKIE,path="/")
    return res


@router.post("/register", status_code=201)
def register(body: RegisterBody, request: Request, response: Response):
    try:
        user = service.register_user(body.full_name, body.email, body.password)
        session = service.create_session(user["id"], remember_me=body.remember_me)
        _set_session_cookie(response, request, session["token"], session["expires_at"])
        return {"user": user, "expires_at":session["expires_at"], "remember_me":session["remember_me"]}
    except service.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/demo")
def demo_session(request: Request, response: Response):
    """Create an isolated guest session for Explore Demo Workspace (Sandbox only)."""
    import uuid
    from .. import storage
    existing=resolve_request_user(request)
    if existing:
        if existing.get('is_guest'):
            return {'user':existing,'expires_at':existing['expires_at'],'remember_me':False}
        raise HTTPException(409,'Sign out before opening an isolated demo workspace')
    guest_id = 'guest_'+uuid.uuid4().hex
    now=time.time()
    service.ensure_tables()
    with storage.db() as c:
        c.execute('INSERT INTO auth_users(id,email,full_name,password_hash,provider,created_at,updated_at) VALUES(?,?,?,?,?,?,?)',
                  (guest_id,guest_id+'@demo.local','Demo Guest','','demo',now,now))
    sess=service.create_session(guest_id,remember_me=False)
    _set_session_cookie(response,request,sess['token'],sess['expires_at'])
    return {'user':{'id':guest_id,'email':guest_id+'@demo.local','full_name':'Demo Guest','provider':'demo','is_guest':True},'expires_at':sess['expires_at'],'remember_me':False}


@router.post("/login")
def login(body: LoginBody, request: Request, response: Response):
    try:
        user = service.authenticate_user(body.email, body.password)
        session = service.create_session(user["id"], remember_me=body.remember_me)
        _set_session_cookie(response, request, session["token"], session["expires_at"])
        return {"user": user, "expires_at":session["expires_at"], "remember_me":session["remember_me"]}
    except service.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/me")
def me(
    request: Request,
    authorization: str | None = Header(default=None),
    x_auth_token: str | None = Header(default=None),
):
    token = extract_session_token(request, authorization, x_auth_token)
    user = getattr(request.state,"auth_user",None) or service.get_user_by_token(token or "")
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"authenticated": True, "user": user}


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    authorization: str | None = Header(default=None),
    x_auth_token: str | None = Header(default=None),
):
    token = extract_session_token(request, authorization, x_auth_token)
    revoked = service.revoke_session(token or "")
    _clear_session_cookie(response)
    return {"ok": True, "revoked": revoked}


@router.post("/forgot-password")
def forgot_password(body: ForgotPasswordBody):
    try:
        service.normalize_email(body.email)
    except service.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return {
        "ok": True,
        "delivery": "local_only",
        "message": (
            "No outbound email server is configured in this local workspace. "
            "If you forgot your password, ask your workspace administrator to reset local credentials or sign in with Google."
        ),
    }


@router.get("/google/status")
def google_status():
    return service.google_oauth_status()


@router.get("/google/login")
def google_login(
    request: Request,
    remember_me: bool = Query(default=True),
    next: str | None = Query(default="/"),
    origin: str | None = Query(default=None),
):
    cfg = service.google_oauth_config()
    safe_origin = _safe_origin(origin)
    return_to = _safe_return_to(next)
    if not cfg["client_id"] or not cfg["client_secret"]:
        return _error_redirect(
            return_to,
            "Google OAuth is not configured on this server. Set GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET in .env.",
        )

    redirect_uri = _resolved_redirect_uri(request, client_origin=safe_origin)
    # If redirect_uri uses a different host/port than safe_origin, redirect back to safe_origin after callback
    if safe_origin and urlparse(redirect_uri).netloc != urlparse(safe_origin).netloc and return_to.startswith("/"):
        final_return = f"{safe_origin}{return_to}"
    else:
        final_return = return_to
    code_verifier=secrets.token_urlsafe(48)
    challenge=base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode()).digest()).decode().rstrip("=")
    state_token = service.sign_oauth_state(
        {
            "redirect_uri": redirect_uri,
            "remember_me": bool(remember_me),
            "return_to": final_return,
            "pkce_challenge":challenge,
        }
    )

    params = urlencode(
        {
            "client_id": cfg["client_id"],
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state_token,
            "prompt": "select_account",
            "access_type": "online",
            "code_challenge":challenge,
            "code_challenge_method":"S256",
        }
    )
    response = RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=302)
    response.set_cookie(key=OAUTH_PKCE_COOKIE,value=code_verifier,max_age=service.OAUTH_STATE_TTL_SECONDS,path="/",httponly=True,samesite="lax",secure=_is_https(request))
    response.set_cookie(
        key=OAUTH_STATE_COOKIE,
        value=state_token,
        max_age=service.OAUTH_STATE_TTL_SECONDS,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
    )
    return response


@router.get("/google/callback")
async def google_callback(
    request: Request,
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
):
    cookie_state = request.cookies.get(OAUTH_STATE_COOKIE)
    return_to = "/"

    if error:
        try:
            state_data = service.verify_oauth_state(state or "", cookie_state)
            return_to = _safe_return_to(state_data.get("return_to"))
        except service.AuthError:
            pass
        msg = (
            "Google sign-in was cancelled."
            if error == "access_denied"
            else f"Google sign-in failed ({error})."
        )
        return _error_redirect(return_to, msg)

    try:
        state_data = service.verify_oauth_state(state or "", cookie_state)
        return_to = _safe_return_to(state_data.get("return_to"))
    except service.AuthError as exc:
        return _error_redirect(return_to, exc.message)

    verifier=request.cookies.get(OAUTH_PKCE_COOKIE,"")
    expected_challenge=base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    if not verifier or not secrets.compare_digest(state_data.get("pkce_challenge", ""),expected_challenge):
        return _error_redirect(return_to,"OAuth browser verification expired. Please sign in again.")
    if not code:
        return _error_redirect(return_to, "Google authorization code was not returned.")

    cfg = service.google_oauth_config()
    if not cfg["client_id"] or not cfg["client_secret"]:
        return _error_redirect(return_to, "Google OAuth credentials are missing on the server.")

    redirect_uri = str(state_data.get("redirect_uri") or _resolved_redirect_uri(request))
    remember_me = bool(state_data.get("remember_me", True))

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": cfg["client_id"],
                    "client_secret": cfg["client_secret"],
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                    "code_verifier":verifier,
                },
                headers={"Accept": "application/json"},
            )
            if token_resp.status_code != 200:
                return _error_redirect(
                    return_to,
                    "Could not verify Google authorization code. Check Authorized Redirect URIs in Google Cloud Console.",
                )
            token_json = token_resp.json()
            if not isinstance(token_json,dict):return _error_redirect(return_to,"Invalid response from Google authorization service.")
            access_token = token_json.get("access_token")
            if not access_token:
                return _error_redirect(return_to, "Google did not issue an access token.")

            info_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if info_resp.status_code != 200:
                return _error_redirect(return_to, "Failed to retrieve Google account profile.")
            profile = info_resp.json()
    except (httpx.HTTPError,ValueError,TypeError):
        return _error_redirect(
            return_to,
            "Network error while communicating with Google OAuth services.",
        )

    if not isinstance(profile,dict) or not profile.get("email") or profile.get("email_verified") is not True:
        return _error_redirect(
            return_to,
            "A verified Google email address is required to sign in.",
        )

    try:
        user = service.upsert_google_user(
            google_sub=str(profile.get("sub") or ""),
            email=str(profile.get("email") or ""),
            full_name=str(profile.get("name") or profile.get("email") or ""),
            avatar_url=profile.get("picture"),
            authenticated_user_id=(resolve_request_user(request) or {}).get("id"),
        )
        session = service.create_session(user["id"], remember_me=remember_me)
    except service.AuthError as exc:
        return _error_redirect(return_to, exc.message)

    response = RedirectResponse(url=return_to, status_code=302)
    response.delete_cookie(key=OAUTH_STATE_COOKIE, path="/")
    response.delete_cookie(key=OAUTH_PKCE_COOKIE,path="/")
    _set_session_cookie(response, request, session["token"], session["expires_at"])
    return response
