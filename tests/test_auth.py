import importlib
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from backend.app import providers, storage
from backend.app.auth import service
from backend.app.main import app

auth_router_mod = importlib.import_module("backend.app.auth.router")


@pytest.fixture(autouse=True)
def clean_auth_tables(monkeypatch, tmp_path):
    empty_env = tmp_path / "test.env"
    empty_env.write_text("")
    monkeypatch.setenv("NEUROROUTE_ENV_FILE", str(empty_env))
    monkeypatch.setattr(providers, "ENV_FILE", empty_env)
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_REDIRECT_URI", raising=False)
    service.ensure_tables()
    with storage.db() as conn:
        conn.execute("DELETE FROM auth_sessions")
        conn.execute("DELETE FROM auth_users")
    yield


def test_register_me_cookie_and_logout_flow():
    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={
                "full_name": "Ada Lovelace",
                "email": "Ada@Example.com",
                "password": "strong-password-123",
                "remember_me": True,
            },
        )
        assert reg.status_code == 201
        data = reg.json()
        assert data["user"]["email"] == "ada@example.com"
        assert data["user"]["full_name"] == "Ada Lovelace"
        assert "password_hash" not in data["user"]
        assert "token" not in data
        token=client.cookies[auth_router_mod.SESSION_COOKIE_NAME]
        assert data["remember_me"] is True
        assert auth_router_mod.SESSION_COOKIE_NAME in client.cookies

        # Cookie-only session check (simulates browser restart / reload)
        me_cookie = client.get("/api/auth/me")
        assert me_cookie.status_code == 200
        assert me_cookie.json()["user"]["email"] == "ada@example.com"

        # Header token check
        me = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "ada@example.com"

        out = client.post(
            "/api/auth/logout",
            headers={"X-Auth-Token": token},
        )
        assert out.status_code == 200
        assert out.json()["revoked"] is True

        after = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert after.status_code == 401
        assert client.get("/api/auth/me").status_code == 401


def test_duplicate_email_and_validation_errors():
    with TestClient(app) as client:
        first = client.post(
            "/api/auth/register",
            json={
                "full_name": "Grace Hopper",
                "email": "grace@example.com",
                "password": "valid-password-9",
            },
        )
        assert first.status_code == 201

        dup = client.post(
            "/api/auth/register",
            json={
                "full_name": "Grace Hopper",
                "email": "GRACE@example.com",
                "password": "valid-password-9",
            },
        )
        assert dup.status_code == 409

        bad_email = client.post(
            "/api/auth/register",
            json={
                "full_name": "Grace",
                "email": "not-an-email",
                "password": "valid-password-9",
            },
        )
        assert bad_email.status_code == 422

        short_pw = client.post(
            "/api/auth/register",
            json={
                "full_name": "Grace",
                "email": "grace2@example.com",
                "password": "short",
            },
        )
        assert short_pw.status_code == 422


def test_login_success_and_failure():
    with TestClient(app) as client:
        client.post(
            "/api/auth/register",
            json={
                "full_name": "Alan Turing",
                "email": "alan@example.com",
                "password": "enigma-password-42",
                "remember_me": False,
            },
        )

        wrong = client.post(
            "/api/auth/login",
            json={
                "email": "alan@example.com",
                "password": "wrong-password",
                "remember_me": False,
            },
        )
        assert wrong.status_code == 401
        assert wrong.json()["detail"] == "Invalid email or password."

        ok_short = client.post(
            "/api/auth/login",
            json={
                "email": "alan@example.com",
                "password": "enigma-password-42",
                "remember_me": False,
            },
        )
        assert ok_short.status_code == 200
        ok_long = client.post(
            "/api/auth/login",
            json={
                "email": "alan@example.com",
                "password": "enigma-password-42",
                "remember_me": True,
            },
        )
        assert ok_long.status_code == 200
        assert ok_long.json()["expires_at"] > ok_short.json()["expires_at"]


def test_forgot_password_and_google_status(monkeypatch):
    with TestClient(app) as client:
        monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID", raising=False)
        monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_SECRET", raising=False)

        google_unconfigured = client.get("/api/auth/google/status")
        assert google_unconfigured.status_code == 200
        assert google_unconfigured.json()["configured"] is False

        monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "demo-client-id")
        monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "demo-client-secret")
        google_configured = client.get("/api/auth/google/status")
        assert google_configured.status_code == 200
        assert google_configured.json()["configured"] is True
        assert google_configured.json()["login_url"] == "/api/auth/google/login"

        forgot = client.post(
            "/api/auth/forgot-password",
            json={"email": "user@example.com"},
        )
        assert forgot.status_code == 200
        assert forgot.json()["delivery"] == "local_only"


def test_google_oauth_login_redirect_and_callback_creates_and_links_accounts(monkeypatch):
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-google-client-id")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "test-google-client-secret")
    monkeypatch.delenv("GOOGLE_OAUTH_REDIRECT_URI", raising=False)

    fake_profile = {
        "sub": "google-sub-001",
        "email": "googleuser@example.com",
        "email_verified": True,
        "name": "Google User",
        "picture": "https://lh3.googleusercontent.com/a/example",
    }

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, data=None, headers=None):
            assert url == auth_router_mod.GOOGLE_TOKEN_URL
            assert data["client_id"] == "test-google-client-id"
            assert data["client_secret"] == "test-google-client-secret"
            assert data["code"] == "fake-auth-code"
            return FakeResp(200, {"access_token": "fake-google-access-token"})

        async def get(self, url, headers=None):
            assert url == auth_router_mod.GOOGLE_USERINFO_URL
            assert headers["Authorization"] == "Bearer fake-google-access-token"
            return FakeResp(200, fake_profile)

    from types import SimpleNamespace
    import httpx
    monkeypatch.setattr(auth_router_mod,"httpx",SimpleNamespace(AsyncClient=FakeAsyncClient,HTTPError=httpx.HTTPError))

    with TestClient(app) as client:
        # 1. Start OAuth login -> redirects to Google's official select_account screen
        login_res = client.get(
            "/api/auth/google/login?remember_me=1",
            headers={"host": "127.0.0.1:5173"},
            follow_redirects=False,
        )
        assert login_res.status_code == 302
        location = login_res.headers["location"]
        parsed = urlparse(location)
        assert parsed.scheme == "https"
        assert parsed.netloc == "accounts.google.com"
        assert parsed.path == "/o/oauth2/v2/auth"
        qs = parse_qs(parsed.query)
        assert qs["prompt"] == ["select_account"]
        assert qs["client_id"] == ["test-google-client-id"]
        assert qs["redirect_uri"] == ["http://127.0.0.1:5173/api/auth/google/callback"]
        state = qs["state"][0]

        # 2. Valid callback creates new user and sets HttpOnly cr_session cookie
        cb = client.get(
            f"/api/auth/google/callback?code=fake-auth-code&state={state}",
            follow_redirects=False,
        )
        assert cb.status_code == 302
        assert cb.headers["location"] == "/"
        assert auth_router_mod.SESSION_COOKIE_NAME in client.cookies

        # 3. Tampered state fails safely
        bad_cb = client.get(
            "/api/auth/google/callback?code=fake-auth-code&state=tampered",
            follow_redirects=False,
        )
        assert bad_cb.status_code == 302
        assert "auth_error=" in bad_cb.headers["location"]

        me = client.get("/api/auth/me")
        assert me.status_code == 200
        first_user = me.json()["user"]
        assert first_user["email"] == "googleuser@example.com"
        assert first_user["provider"] == "google"

        # 4. Existing local user signing in with Google preserves original account id
        client.post("/api/auth/logout")
        reg = client.post(
            "/api/auth/register",
            json={
                "full_name": "Existing Local",
                "email": "existing@example.com",
                "password": "local-password-123",
            },
        )
        existing_id = reg.json()["user"]["id"]
        # Keep the local password-authenticated session to authorize secure linking.

        fake_profile["sub"] = "google-sub-existing"
        fake_profile["email"] = "existing@example.com"
        fake_profile["name"] = "Existing Google"

        login_res2 = client.get("/api/auth/google/login", follow_redirects=False)
        state2 = parse_qs(urlparse(login_res2.headers["location"]).query)["state"][0]
        cb2 = client.get(
            f"/api/auth/google/callback?code=fake-auth-code&state={state2}",
            follow_redirects=False,
        )
        assert cb2.status_code == 302
        me2 = client.get("/api/auth/me")
        assert me2.status_code == 200
        assert me2.json()["user"]["id"] == existing_id
        assert me2.json()["user"]["provider"] == "local+google"


def test_private_user_data_isolation_and_restoration():
    with TestClient(app) as client:
        # Register User A
        reg_a = client.post(
            "/api/auth/register",
            json={
                "full_name": "User Alpha",
                "email": "alpha@example.com",
                "password": "alpha-password-123",
                "remember_me": True,
            },
        )
        assert reg_a.status_code == 201
        token_a = client.cookies[auth_router_mod.SESSION_COOKIE_NAME]
        headers_a = {"Cookie": f"cr_session={token_a}"}
        client.cookies.clear()

        # User A creates an inference run, uploads a document, updates settings & provider mode
        run_a = client.post(
            "/api/runs",
            json={"prompt": "Calculate 14*15", "mode": "live"},
            headers=headers_a,
        )
        assert run_a.status_code == 202
        run_a_id = run_a.json()["id"]
        "".join(client.get(f"/api/runs/{run_a_id}/events", headers=headers_a).iter_text())

        doc_a = client.post(
            "/api/uploads",
            files={"file": ("alpha-secret.txt", b"Alpha secret policy value 9876.", "text/plain")},
            headers=headers_a,
        )
        assert doc_a.status_code == 200
        doc_a_id = doc_a.json()["id"]

        client.patch("/api/settings", json={"theme": "light", "profile": "economy"}, headers=headers_a)
        client.post("/api/providers/mode", json={"provider_mode": "LOCAL_ONLY"}, headers=headers_a)

        # Register User B (clear cookies so Bearer header determines identity cleanly)
        reg_b = client.post(
            "/api/auth/register",
            json={
                "full_name": "User Beta",
                "email": "beta@example.com",
                "password": "beta-password-123",
                "remember_me": True,
            },
        )
        assert reg_b.status_code == 201
        headers_b = {"Cookie": f"cr_session={client.cookies[auth_router_mod.SESSION_COOKIE_NAME]}"}
        client.cookies.clear()

        # User B cannot see User A's runs, history, documents, or preferences
        assert client.get("/api/runs?mode=live", headers=headers_b).json() == []
        assert client.get(f"/api/runs/{run_a_id}", headers=headers_b).status_code == 404
        assert client.get("/api/documents", headers=headers_b).json() == []
        assert client.get(f"/api/documents/{doc_a_id}/preview", headers=headers_b).status_code == 404
        assert client.delete(f"/api/documents/{doc_a_id}", headers=headers_b).status_code == 404
        assert client.get("/api/history?mode=live&kind=inference", headers=headers_b).json() == []
        assert client.get("/api/settings", headers=headers_b).json()["theme"] == "dark"
        assert client.get("/api/settings", headers=headers_b).json()["profile"] == "auto"

        # User B purging their own data must not affect User A
        assert client.post("/api/data/purge?confirm=true", headers=headers_b).status_code == 200

        # User A logs out and logs back in -> previous conversations, docs, and preferences are restored
        client.post("/api/auth/logout", headers=headers_a)
        relogin_a = client.post(
            "/api/auth/login",
            json={
                "email": "alpha@example.com",
                "password": "alpha-password-123",
                "remember_me": True,
            },
        )
        assert relogin_a.status_code == 200
        restored_headers_a = {"Cookie": f"cr_session={client.cookies[auth_router_mod.SESSION_COOKIE_NAME]}"}
        client.cookies.clear()

        restored_runs = client.get("/api/runs?mode=live", headers=restored_headers_a).json()
        assert len(restored_runs) == 1
        assert restored_runs[0]["id"] == run_a_id
        restored_docs = client.get("/api/documents", headers=restored_headers_a).json()
        assert len(restored_docs) == 1
        assert restored_docs[0]["id"] == doc_a_id
        restored_settings = client.get("/api/settings", headers=restored_headers_a).json()
        assert restored_settings["theme"] == "light"
        assert restored_settings["profile"] == "economy"
        assert client.get("/api/providers/mode", headers=restored_headers_a).json()["provider_mode"] == "LOCAL_ONLY"
