"""OAuth end to end against the real ASGI app, with a fake GitHub.

Covers the MCP authorization spec points the audit asked for: PKCE S256,
resource indicators and audience binding, issuer validation, short-lived
tokens, refresh rotation with reuse detection, no token passthrough, and a
single owner pinned by GitHub id.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import re
import secrets
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest
from mcp.shared.auth import OAuthClientInformationFull
from pydantic import AnyUrl

from notes_mcp.owner import GitHubUser

pytestmark = pytest.mark.asyncio

ISSUER = "http://localhost"
RESOURCE = f"{ISSUER}/mcp"
REDIRECT = "https://claude.ai/api/mcp/auth_callback"
CONSENT = "__Host-atlas-consent"
BROWSER = "__Host-atlas-signin"

# GitHub accounts the fake upstream knows, by OAuth code.
USERS = {
    "alice-code": GitHubUser(1, "alice"),  # OWNER_GITHUB_LOGIN
    "alice-renamed-code": GitHubUser(1, "alice-new"),  # the owner after a rename
    "alice-impostor-code": GitHubUser(98, "alice"),  # took the owner's old name
    "mallory-code": GitHubUser(3, "mallory"),  # nobody
}


GITHUB_CHALLENGES: set[str] = set()  # code_challenge values sent to GitHub's authorize URL


async def fake_identify(code: str, code_verifier: str) -> GitHubUser:
    """Like GitHub: the verifier must hash to a challenge we were sent (PKCE S256)."""
    digest = hashlib.sha256(code_verifier.encode()).digest()
    assert base64.urlsafe_b64encode(digest).decode().rstrip("=") in GITHUB_CHALLENGES
    return USERS[code]


def set_window(state_dir: Path, seconds_from_now: int) -> None:
    """What `make atlas-signin-open` does on the server."""
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "signin_open_until").write_text(str(int(time.time()) + seconds_from_now))


def cookie(resp: httpx.Response, name: str) -> str:
    """A cookie's value from Set-Cookie (they are Secure, so no jar over http)."""
    for header in resp.headers.get_list("set-cookie"):
        if header.startswith(f"{name}="):
            return header.split(";", 1)[0].split("=", 1)[1]
    raise AssertionError(f"{name} not set")


def hidden(html: str, name: str) -> str:
    match = re.search(rf'name="{name}" value="([^"]*)"', html)
    assert match, f"no hidden field {name}"
    return match.group(1)


def build_server(repo: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("NOTES_REPO_PATH", str(repo))
    monkeypatch.setenv("PUBLIC_URL", ISSUER)
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_ID", "gh-client")
    monkeypatch.setenv("OWNER_GITHUB_LOGIN", "alice")
    secret_file = repo.parent / "gh_secret"
    secret_file.write_text("gh-secret")
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_SECRET_FILE", str(secret_file))
    monkeypatch.setenv("OAUTH_STATE_DIR", str(repo.parent / "oauth-state"))
    set_window(repo.parent / "oauth-state", 600)

    import notes_mcp.server

    server_mod = importlib.reload(notes_mcp.server)
    server_mod.auth_provider.identify = fake_identify
    return server_mod


@pytest.fixture
def server(git_repo: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return build_server(git_repo, monkeypatch)


@pytest.fixture
def app(server: ModuleType) -> Any:
    return server.mcp.streamable_http_app()


@pytest.fixture
async def app_client(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000"
    ) as client:
        yield client


def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    return verifier, challenge


async def register_client(client: httpx.AsyncClient) -> dict[str, Any]:
    resp = await client.post(
        "/register",
        json={
            "client_name": "Claude",
            "redirect_uris": [REDIRECT],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        },
    )
    assert resp.status_code == 201, resp.text
    data: dict[str, Any] = resp.json()
    return data


async def authorize(
    client: httpx.AsyncClient, client_id: str, challenge: str, resource: str | None = RESOURCE
) -> httpx.Response:
    params = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": REDIRECT,
        "state": "claude-state",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if resource is not None:
        params["resource"] = resource
    return await client.get("/authorize", params=params)


async def consent_form(
    client: httpx.AsyncClient, client_id: str, challenge: str
) -> tuple[dict[str, str], str]:
    """/authorize → the consent page. Returns the form fields and the consent cookie."""
    resp = await authorize(client, client_id, challenge)
    assert resp.status_code in (302, 307), resp.text
    consent_url = urlparse(resp.headers["location"])
    assert consent_url.path == "/auth/consent"
    page = await client.get(f"/auth/consent?{consent_url.query}")
    assert page.status_code == 200, page.text
    fields = {"request": hidden(page.text, "request"), "nonce": hidden(page.text, "nonce")}
    return fields, cookie(page, CONSENT)


async def approve(
    client: httpx.AsyncClient, fields: dict[str, str], consent_cookie: str
) -> tuple[str, str]:
    """Press Approve. Returns the state sent to GitHub and the browser cookie."""
    resp = await client.post(
        "/auth/consent",
        data={**fields, "decision": "approve"},
        headers={"Cookie": f"{CONSENT}={consent_cookie}"},
    )
    assert resp.status_code == 303, resp.text
    github_url = urlparse(resp.headers["location"])
    assert github_url.netloc == "github.com"
    query = parse_qs(github_url.query)
    assert query["code_challenge_method"] == ["S256"]
    GITHUB_CHALLENGES.add(query["code_challenge"][0])
    return query["state"][0], cookie(resp, BROWSER)


async def github_login(
    client: httpx.AsyncClient, client_id: str, challenge: str, github_code: str
) -> httpx.Response:
    """/authorize → consent page → approve → GitHub → GitHub calls us back."""
    fields, consent_cookie = await consent_form(client, client_id, challenge)
    gh_state, browser = await approve(client, fields, consent_cookie)
    return await client.get(
        "/auth/callback",
        params={"code": github_code, "state": gh_state},
        headers={"Cookie": f"{BROWSER}={browser}"},
    )


async def exchange(
    client: httpx.AsyncClient, client_id: str, verifier: str, login: httpx.Response
) -> dict[str, Any]:
    assert login.status_code == 302, login.text
    redirect = urlparse(login.headers["location"])
    assert redirect.netloc == "claude.ai"
    query = parse_qs(redirect.query)
    assert query["state"] == ["claude-state"]
    resp = await client.post(
        "/token",
        data={
            "grant_type": "authorization_code",
            "code": query["code"][0],
            "redirect_uri": REDIRECT,
            "client_id": client_id,
            "code_verifier": verifier,
            "resource": RESOURCE,
        },
    )
    assert resp.status_code == 200, resp.text
    token: dict[str, Any] = resp.json()
    return token


async def connect(client: httpx.AsyncClient, github_code: str = "alice-code") -> dict[str, Any]:
    info = await register_client(client)
    verifier, challenge = pkce_pair()
    login = await github_login(client, info["client_id"], challenge, github_code)
    return {**await exchange(client, info["client_id"], verifier, login), "client": info}


MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}


async def mcp_status(client: httpx.AsyncClient, access_token: str) -> int:
    """Status of an MCP initialize with this token. Run inside the app lifespan."""
    resp = await client.post(
        "/mcp",
        headers={**MCP_HEADERS, "Authorization": f"Bearer {access_token}"},
        json=INITIALIZE,
    )
    return resp.status_code


async def refresh(client: httpx.AsyncClient, token: dict[str, Any]) -> httpx.Response:
    return await client.post(
        "/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": token["refresh_token"],
            "client_id": token["client"]["client_id"],
        },
    )


# ----------------------------------------------------------------------
# discovery and basics


async def test_mcp_requires_token_with_www_authenticate(app_client: httpx.AsyncClient) -> None:
    resp = await app_client.post("/mcp", json={})
    assert resp.status_code == 401
    assert "resource_metadata=" in resp.headers["www-authenticate"]


async def test_discovery_endpoints(app_client: httpx.AsyncClient) -> None:
    resp = await app_client.get("/.well-known/oauth-protected-resource/mcp")
    assert resp.status_code == 200
    assert resp.json()["resource"] == RESOURCE
    assert resp.json()["authorization_servers"] == [f"{ISSUER}/"]
    # Claude only uses refresh tokens when scopes_supported lists offline_access.
    assert "offline_access" in resp.json()["scopes_supported"]
    resp = await app_client.get("/.well-known/oauth-authorization-server")
    meta = resp.json()
    assert meta["code_challenge_methods_supported"] == ["S256"]
    assert "offline_access" in meta["scopes_supported"]


async def test_garbage_bearer_token_rejected(app_client: httpx.AsyncClient) -> None:
    resp = await app_client.post("/mcp", headers={"Authorization": "Bearer nonsense"}, json={})
    assert resp.status_code == 401


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/admin"), ("GET", "/auth/login"), ("POST", "/auth/code"), ("GET", "/auth/github")],
)
async def test_removed_routes_are_gone(
    app_client: httpx.AsyncClient, method: str, path: str
) -> None:
    resp = await app_client.request(method, path)
    assert resp.status_code in (404, 405)


async def test_callback_with_bad_state_is_locked_down(app_client: httpx.AsyncClient) -> None:
    resp = await app_client.get("/auth/callback", params={"code": "x", "state": "bogus"})
    assert resp.status_code == 400
    assert "default-src 'none'" in resp.headers["content-security-policy"]
    assert "<script" not in resp.text


async def test_health_reveals_nothing(app_client: httpx.AsyncClient) -> None:
    resp = await app_client.get("/health")
    assert resp.json() == {"status": "ok"}


# ----------------------------------------------------------------------
# logins


async def test_owner_full_flow(app: Any, app_client: httpx.AsyncClient) -> None:
    token = await connect(app_client)
    assert token["token_type"].lower() == "bearer"
    assert token["expires_in"] == 15 * 60
    claims = jwt.decode(token["access_token"], options={"verify_signature": False})
    assert claims["aud"] == RESOURCE and claims["iss"] == ISSUER
    async with app.router.lifespan_context(app):
        assert await mcp_status(app_client, token["access_token"]) == 200


async def test_stranger_is_rejected(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    _, challenge = pkce_pair()
    resp = await github_login(app_client, info["client_id"], challenge, "mallory-code")
    assert resp.status_code == 403


async def test_owner_is_pinned_by_id(app_client: httpx.AsyncClient) -> None:
    """After the owner signs in once, a new holder of the name is refused,
    and the owner keeps access after renaming."""
    await connect(app_client, "alice-code")
    info = await register_client(app_client)
    _, challenge = pkce_pair()
    resp = await github_login(app_client, info["client_id"], challenge, "alice-impostor-code")
    assert resp.status_code == 403
    await connect(app_client, "alice-renamed-code")


async def test_wrong_pkce_verifier_rejected(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    _, challenge = pkce_pair()
    login = await github_login(app_client, info["client_id"], challenge, "alice-code")
    code = parse_qs(urlparse(login.headers["location"]).query)["code"][0]
    resp = await app_client.post(
        "/token",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT,
            "client_id": info["client_id"],
            "code_verifier": "not-the-right-verifier-not-the-right-verifier",
        },
    )
    assert resp.status_code == 400


async def test_foreign_resource_is_refused(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    _, challenge = pkce_pair()
    resp = await authorize(app_client, info["client_id"], challenge, "https://other.example/mcp")
    location = urlparse(resp.headers.get("location", ""))
    assert location.netloc != "github.com"
    assert "invalid_request" in (resp.text + location.query)


async def test_token_for_another_audience_is_rejected(
    server: ModuleType, app: Any, app_client: httpx.AsyncClient
) -> None:
    token = await connect(app_client)
    claims = jwt.decode(token["access_token"], options={"verify_signature": False})
    foreign = jwt.encode({**claims, "aud": "notes-mcp"}, server.auth_provider._secret, "HS256")
    assert await server.auth_provider.load_access_token(foreign) is None
    async with app.router.lifespan_context(app):
        assert await mcp_status(app_client, foreign) == 401


# ----------------------------------------------------------------------
# tokens


async def test_refresh_rotates_and_reuse_revokes_everything(
    server: ModuleType, app: Any, app_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from notes_mcp import auth as auth_mod

    token = await connect(app_client)
    first = await refresh(app_client, token)
    assert first.status_code == 200, first.text
    rotated = {**first.json(), "client": token["client"]}
    assert rotated["refresh_token"] != token["refresh_token"]

    monkeypatch.setattr(auth_mod, "REFRESH_REUSE_GRACE", -1)  # replay well after use
    replay = await refresh(app_client, token)
    assert replay.status_code == 400
    # The replay ended every session, including the legitimately rotated one.
    async with app.router.lifespan_context(app):
        assert await mcp_status(app_client, rotated["access_token"]) == 401
    assert (await refresh(app_client, rotated)).status_code == 400


async def test_quick_retry_is_refused_without_revoking(
    app: Any, app_client: httpx.AsyncClient
) -> None:
    token = await connect(app_client)
    first = await refresh(app_client, token)
    assert first.status_code == 200
    assert (await refresh(app_client, token)).status_code == 400
    async with app.router.lifespan_context(app):
        assert await mcp_status(app_client, first.json()["access_token"]) == 200


async def test_expired_and_wrong_type_tokens_rejected(server: ModuleType) -> None:
    server.owner.login_github(GitHubUser(1, "alice"))
    provider = server.auth_provider
    gen = server.owner.generation
    expired = provider._mint("access", "c", "owner:1", -10, gen)
    assert await provider.load_access_token(expired) is None
    refresh_token = provider._mint("refresh", "c", "owner:1", 3600, gen)
    assert await provider.load_access_token(refresh_token) is None  # type confusion blocked
    valid = provider._mint("access", "c", "owner:1", 3600, gen)
    assert await provider.load_access_token(valid) is not None
    server.owner.revoke_all()
    assert await provider.load_access_token(valid) is None


async def test_tokens_survive_restart(
    server: ModuleType, git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = server.mcp.streamable_http_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000"
    ) as client:
        token = await connect(client)
    reborn = build_server(git_repo, monkeypatch)
    access = await reborn.auth_provider.load_access_token(token["access_token"])
    assert access is not None and access.subject == "owner:1"
    assert access.resource == RESOURCE


async def test_registration_cap(
    app_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from notes_mcp import auth as auth_mod

    monkeypatch.setattr(auth_mod, "MAX_CLIENTS", 2)
    assert (await register_client(app_client))["client_id"]
    assert (await register_client(app_client))["client_id"]
    resp = await app_client.post(
        "/register",
        json={
            "client_name": "bot",
            "redirect_uris": ["https://evil.example/cb"],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        },
    )
    assert resp.status_code == 400


async def test_refuses_to_start_without_git(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Writes are promised to be recoverable and attributed; that needs git."""
    server = build_server(repo, monkeypatch)
    monkeypatch.setattr(server.uvicorn, "run", lambda *a, **k: pytest.fail("server started"))
    with pytest.raises(SystemExit):
        server.main()


async def test_state_files_are_private(server: ModuleType, git_repo: Path) -> None:
    server.owner.login_github(GitHubUser(1, "alice"))
    state = git_repo.parent / "oauth-state"
    assert (state / "signing_secret").stat().st_mode & 0o077 == 0
    assert (state / "owner.json").stat().st_mode & 0o077 == 0


# ----------------------------------------------------------------------
# consent page and the sign-in window


async def test_authorize_never_goes_straight_to_github(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    resp = await authorize(app_client, info["client_id"], pkce_pair()[1])
    assert urlparse(resp.headers["location"]).netloc == "localhost"


async def test_consent_page_names_the_client_and_is_locked_down(
    app_client: httpx.AsyncClient,
) -> None:
    info = await register_client(app_client)
    resp = await authorize(app_client, info["client_id"], pkce_pair()[1])
    page = await app_client.get(resp.headers["location"])
    assert "Claude" in page.text and REDIRECT in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-store" and "<script" not in page.text
    set_cookie = next(h for h in page.headers.get_list("set-cookie") if h.startswith(CONSENT))
    for attribute in ("Secure", "HttpOnly", "SameSite=strict", "Path=/"):
        assert attribute.lower() in set_cookie.lower()
    assert "domain=" not in set_cookie.lower()


async def test_approval_needs_the_cookie_and_the_form_nonce(
    app_client: httpx.AsyncClient,
) -> None:
    """A cross-site POST carries neither; a guessed one fails."""
    info = await register_client(app_client)
    fields, consent_cookie = await consent_form(app_client, info["client_id"], pkce_pair()[1])
    data = {**fields, "decision": "approve"}
    no_cookie = await app_client.post("/auth/consent", data=data)
    wrong_cookie = await app_client.post(
        "/auth/consent", data=data, headers={"Cookie": f"{CONSENT}=guess"}
    )
    wrong_form = await app_client.post(
        "/auth/consent",
        data={**data, "nonce": "guess"},
        headers={"Cookie": f"{CONSENT}={consent_cookie}"},
    )
    assert [r.status_code for r in (no_cookie, wrong_cookie, wrong_form)] == [403, 403, 403]
    await approve(app_client, fields, consent_cookie)  # the real page still works


async def test_cancel_tells_the_client_and_starts_nothing(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    fields, consent_cookie = await consent_form(app_client, info["client_id"], pkce_pair()[1])
    headers = {"Cookie": f"{CONSENT}={consent_cookie}"}
    resp = await app_client.post(
        "/auth/consent", data={**fields, "decision": "cancel"}, headers=headers
    )
    back = urlparse(resp.headers["location"])
    assert back.netloc == "claude.ai" and parse_qs(back.query)["error"] == ["access_denied"]
    again = await app_client.post(
        "/auth/consent", data={**fields, "decision": "approve"}, headers=headers
    )
    assert again.status_code == 403


async def test_callback_only_from_the_browser_that_approved(
    app_client: httpx.AsyncClient,
) -> None:
    info = await register_client(app_client)
    fields, consent_cookie = await consent_form(app_client, info["client_id"], pkce_pair()[1])
    gh_state, _browser = await approve(app_client, fields, consent_cookie)
    params = {"code": "alice-code", "state": gh_state}
    other = await app_client.get("/auth/callback", params=params)
    assert other.status_code == 403
    # and the attempt burned the request: the right browser can't reuse it either
    retry = await app_client.get(
        "/auth/callback", params=params, headers={"Cookie": f"{BROWSER}={_browser}"}
    )
    assert retry.status_code == 400


async def test_approved_request_cannot_be_approved_twice(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    fields, consent_cookie = await consent_form(app_client, info["client_id"], pkce_pair()[1])
    await approve(app_client, fields, consent_cookie)
    resp = await app_client.post(
        "/auth/consent",
        data={**fields, "decision": "approve"},
        headers={"Cookie": f"{CONSENT}={consent_cookie}"},
    )
    assert resp.status_code == 403


@pytest.mark.parametrize("offset", [None, -1, 24 * 3600])
async def test_sign_in_is_closed_unless_the_window_is_open(
    app_client: httpx.AsyncClient, git_repo: Path, offset: int | None
) -> None:
    """No file, an expired window, and an implausibly long one all mean closed."""
    state = git_repo.parent / "oauth-state"
    info = await register_client(app_client)
    (state / "signin_open_until").unlink()
    if offset is not None:
        set_window(state, offset)
    resp = await authorize(app_client, info["client_id"], pkce_pair()[1])
    location = urlparse(resp.headers["location"])
    assert location.path == "/auth/consent" and not location.query
    page = await app_client.get("/auth/consent")
    assert page.status_code == 403 and "closed" in page.text


async def test_window_closing_stops_a_request_already_on_the_consent_page(
    app_client: httpx.AsyncClient, git_repo: Path
) -> None:
    info = await register_client(app_client)
    fields, consent_cookie = await consent_form(app_client, info["client_id"], pkce_pair()[1])
    set_window(git_repo.parent / "oauth-state", -1)
    resp = await app_client.post(
        "/auth/consent",
        data={**fields, "decision": "approve"},
        headers={"Cookie": f"{CONSENT}={consent_cookie}"},
    )
    assert resp.status_code == 403


async def test_closed_window_leaves_existing_sessions_alone(
    app_client: httpx.AsyncClient, git_repo: Path
) -> None:
    token = await connect(app_client)
    set_window(git_repo.parent / "oauth-state", -1)
    assert (await refresh(app_client, token)).status_code == 200


async def test_dead_registrations_are_pruned_live_ones_kept(
    app_client: httpx.AsyncClient, server: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from notes_mcp import auth as auth_mod

    monkeypatch.setattr(auth_mod, "MAX_CLIENTS", 2)
    live = (await connect(app_client))["client"]["client_id"]
    never_used = (await register_client(app_client))["client_id"]
    real_time = time.time
    monkeypatch.setattr(
        auth_mod.time, "time", lambda: real_time() + auth_mod.UNUSED_CLIENT_TTL + 60
    )
    await register_client(app_client)
    clients = server.auth_provider._clients
    assert live in clients and never_used not in clients
    monkeypatch.setattr(
        auth_mod.time, "time", lambda: real_time() + auth_mod.REFRESH_TOKEN_TTL + 60
    )
    await register_client(app_client)
    assert live not in clients


async def test_clients_from_before_use_records_are_not_pruned_as_unused(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upgrade path: a restart without client_use.json must not drop live clients."""
    from notes_mcp import auth as auth_mod

    first = build_server(git_repo, monkeypatch)
    old = OAuthClientInformationFull(
        client_id="old", redirect_uris=[AnyUrl(REDIRECT)], client_id_issued_at=1
    )
    await first.auth_provider.register_client(old)
    (git_repo.parent / "oauth-state" / "client_use.json").unlink(missing_ok=True)
    monkeypatch.setattr(auth_mod, "MAX_CLIENTS", 1)
    second = build_server(git_repo, monkeypatch)
    second.auth_provider._prune_clients()
    assert "old" in second.auth_provider._clients


async def test_non_ascii_nonce_is_refused_not_a_crash(app_client: httpx.AsyncClient) -> None:
    info = await register_client(app_client)
    fields, _ = await consent_form(app_client, info["client_id"], pkce_pair()[1])
    resp = await app_client.post(
        "/auth/consent",
        data={**fields, "nonce": "\u00e9", "decision": "approve"},
        headers={"Cookie": f"{CONSENT}=x"},
    )
    assert resp.status_code == 403
