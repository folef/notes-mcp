"""Server-side OAuth 2.1 for the Claude connector, for a single owner.

The MCP SDK supplies the endpoints (metadata, DCR, /authorize, /token, PKCE
S256 verification, redirect-URI checks, and the 401 with
`WWW-Authenticate: Bearer resource_metadata=...`); this module supplies the
provider behind them.

Flow: Claude registers via DCR → /authorize sends the browser to our consent
page (/auth/consent), which names the client and waits for an explicit
approval → GitHub (with PKCE) → /auth/callback, accepted only from the
browser that approved → owner.py accepts only the pinned owner → we issue our
authorization code → the SDK's /token exchanges it (verifying PKCE) for JWTs
we mint. The GitHub token is used once to read the user id and dropped.

Sign-in is closed by default (signin.py): /authorize starts nothing unless
the owner has opened a short window from the admin side. Every client looks
alike to this server ("Claude", Claude's callback), so consent alone cannot
tell the owner's sign-in from a link someone else started; the window can.

Tokens are HS256 JWTs signed with a secret persisted in the state dir and
bound to this server: `aud` is the MCP resource URL (RFC 8707), and a
client asking for any other resource is refused. Refresh tokens rotate: each
is single-use, and presenting a used one again revokes every session.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import jwt
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from notes_mcp.owner import GitHubUser, Owner
from notes_mcp.signin import SignInWindow

logger = logging.getLogger("notes_mcp.auth")

ACCESS_TOKEN_TTL = 15 * 60
REFRESH_TOKEN_TTL = 14 * 24 * 3600
AUTH_CODE_TTL = 300
PENDING_STATE_TTL = 600
# A refresh token seen again within this window is refused without revoking
# everything: a client retrying one refresh is not an attacker.
REFRESH_REUSE_GRACE = 30
# offline_access is listed so clients (Claude among them) ask for, and use,
# refresh tokens; without it a connector signs in again every 15 minutes.
SCOPES = ["notes", "offline_access"]
# DCR is unauthenticated by spec; a registration grants nothing without the
# owner's login, so this cap only bounds state bloat. If it is ever full,
# delete <state_dir>/clients.json and restart.
MAX_CLIENTS: int = 50  # tests shrink this; annotate so it isn't Literal[50]
# When the cap is reached, registrations that can no longer do anything are
# dropped to make room: never signed in within a day, or idle for longer than
# a refresh token lives.
UNUSED_CLIENT_TTL = 24 * 3600
MAX_PENDING = 20

GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_API = "https://api.github.com"


def _cid(client: OAuthClientInformationFull) -> str:
    """client_id is Optional on the SDK model but always set after DCR."""
    assert client.client_id is not None
    return client.client_id


def _same_resource(a: str, b: str) -> bool:
    return a.rstrip("/") == b.rstrip("/")


SIGNIN_CLOSED = (
    "Sign-in to Atlas is closed, or this request has expired. Open sign-in from the Mac "
    "(make atlas-signin-open), then start again from the connector in Claude."
)


class CallbackError(Exception):
    """Raised during login; message is safe to show in the browser."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class GitHubUpstream:
    """GitHub OAuth app: authenticates the person signing in."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        callback_url: str,
        transport: httpx.AsyncBaseTransport | None = None,  # tests inject a mock
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.callback_url = callback_url
        self._transport = transport

    def authorize_url(self, state: str, code_challenge: str) -> str:
        return construct_redirect_uri(
            GITHUB_AUTHORIZE_URL,
            client_id=self.client_id,
            redirect_uri=self.callback_url,
            state=state,
            scope="read:user",
            code_challenge=code_challenge,
            code_challenge_method="S256",
        )

    async def identify(self, code: str, code_verifier: str) -> GitHubUser:
        """Exchange the authorization code (PKCE); return who logged in."""
        async with httpx.AsyncClient(timeout=15, transport=self._transport) as client:
            token_resp = await client.post(
                GITHUB_TOKEN_URL,
                headers={"Accept": "application/json"},
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "code": code,
                    "redirect_uri": self.callback_url,
                    "code_verifier": code_verifier,
                },
            )
            token_resp.raise_for_status()
            gh_token = token_resp.json().get("access_token")
            if not gh_token:
                raise CallbackError("GitHub did not return an access token", status=502)
            user_resp = await client.get(
                f"{GITHUB_API}/user",
                headers={"Authorization": f"Bearer {gh_token}", "Accept": "application/json"},
            )
            user_resp.raise_for_status()
        data = user_resp.json()
        user_id, login = data.get("id"), data.get("login")
        if not isinstance(user_id, int) or not isinstance(login, str):
            raise CallbackError("GitHub did not return a user id and login", status=502)
        return GitHubUser(id=user_id, login=login)


@dataclass
class _PendingAuth:
    """One sign-in request: waiting for consent, then for GitHub's callback."""

    client_id: str
    params: AuthorizationParams
    created_at: float = field(default_factory=time.monotonic)
    started_at: float = field(default_factory=time.time)
    consent_nonce: str | None = None  # set when the consent page is shown
    browser: str | None = None  # set on approval; the callback must present it
    github_verifier: str = ""


@dataclass(frozen=True)
class ConsentView:
    """What the consent page shows, and the nonce it must send back."""

    client_name: str
    redirect_uri: str
    started_at: float
    nonce: str


@dataclass(frozen=True)
class Approved:
    """Where the approving browser goes next, and the cookie that binds it."""

    github_url: str
    browser: str


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def _same_secret(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and hmac.compare_digest(str(a).encode(), str(b).encode())


def callback_url(issuer_url: str) -> str:
    return f"{issuer_url.rstrip('/')}/auth/callback"


class NotesOAuthProvider:
    """OAuthAuthorizationServerProvider for the single owner."""

    def __init__(
        self,
        *,
        issuer_url: str,
        resource_url: str,
        upstream: GitHubUpstream,
        owner: Owner,
        state_dir: Path,
        window: SignInWindow,
    ) -> None:
        self.issuer_url = issuer_url.rstrip("/")
        self.resource_url = resource_url.rstrip("/")
        self.upstream = upstream
        self.owner = owner
        self.state_dir = state_dir
        self.window = window

        # Keyed by request id until approved, then by the state sent to GitHub.
        self._pending: dict[str, _PendingAuth] = {}
        self._approved: dict[str, _PendingAuth] = {}
        self._codes: dict[str, AuthorizationCode] = {}
        self._clients: dict[str, OAuthClientInformationFull] = {}
        # Swappable so tests can substitute a fake without monkey-patching.
        self.identify: Callable[[str, str], Awaitable[GitHubUser]] = upstream.identify

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._secret = self._load_or_create_secret()
        self._clients_file = self.state_dir / "clients.json"
        self._used_refresh_file = self.state_dir / "used_refresh.json"
        self._client_use_file = self.state_dir / "client_use.json"
        self._load_clients()
        self._client_use: dict[str, float] = self._load_json(self._client_use_file)
        if not self._client_use_file.is_file():
            # First start with use records: clients from before may hold live sessions.
            self._client_use = dict.fromkeys(self._clients, time.time())
        self._used_refresh: dict[str, list[float]] = self._load_used_refresh()

    # ------------------------------------------------------------------
    # persistence

    def _load_or_create_secret(self) -> str:
        secret_file = self.state_dir / "signing_secret"
        if secret_file.is_file():
            secret = secret_file.read_text().strip()
            if secret:
                return secret
        secret = secrets.token_hex(32)
        secret_file.touch(mode=0o600)
        secret_file.write_text(secret)
        logger.info("generated new token signing secret", extra={"path": str(secret_file)})
        return secret

    def _load_clients(self) -> None:
        if not self._clients_file.is_file():
            return
        try:
            raw = json.loads(self._clients_file.read_text())
            self._clients = {
                cid: OAuthClientInformationFull.model_validate(info) for cid, info in raw.items()
            }
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("could not load persisted clients", extra={"reason": str(exc)})

    def _save_clients(self) -> None:
        data = {cid: c.model_dump(mode="json") for cid, c in self._clients.items()}
        self._clients_file.write_text(json.dumps(data, indent=2))

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        try:
            raw: dict[str, Any] = json.loads(path.read_text())
            return raw
        except OSError, json.JSONDecodeError:
            return {}

    def _touch_client(self, client_id: str) -> None:
        """Record that this client holds a live session (see _prune_clients)."""
        self._client_use[client_id] = time.time()
        self._client_use_file.write_text(json.dumps(self._client_use))
        self._client_use_file.chmod(0o600)

    def _client_is_dead(self, client: OAuthClientInformationFull, now: float) -> bool:
        used = self._client_use.get(_cid(client))
        if used is None:
            return now - (client.client_id_issued_at or 0) > UNUSED_CLIENT_TTL
        return now - used > REFRESH_TOKEN_TTL

    def _prune_clients(self) -> None:
        if len(self._clients) < MAX_CLIENTS:
            return
        now = time.time()
        dead = [cid for cid, c in self._clients.items() if self._client_is_dead(c, now)]
        for cid in dead:
            del self._clients[cid]
            self._client_use.pop(cid, None)
        if dead:
            logger.info("pruned dead client registrations", extra={"count": len(dead)})

    def _load_used_refresh(self) -> dict[str, list[float]]:
        """jti → [token expiry, first use]; pruned once the token has expired."""
        if not self._used_refresh_file.is_file():
            return {}
        try:
            raw: dict[str, list[float]] = json.loads(self._used_refresh_file.read_text())
            return raw
        except json.JSONDecodeError:
            return {}

    def _save_used_refresh(self) -> None:
        now = time.time()
        self._used_refresh = {j: v for j, v in self._used_refresh.items() if v[0] > now}
        self._used_refresh_file.write_text(json.dumps(self._used_refresh))
        self._used_refresh_file.chmod(0o600)

    # ------------------------------------------------------------------
    # JWTs

    def _mint(self, token_type: str, client_id: str, subject: str, ttl: int, gen: int) -> str:
        now = int(time.time())
        return jwt.encode(
            {
                "iss": self.issuer_url,
                "aud": self.resource_url,
                "sub": subject,
                "gen": gen,
                "client_id": client_id,
                "scopes": SCOPES,
                "type": token_type,
                "iat": now,
                "exp": now + ttl,
                "jti": secrets.token_hex(16),
            },
            self._secret,
            algorithm="HS256",
        )

    def _verify(self, token: str, token_type: str) -> dict[str, Any] | None:
        """Signature, expiry, issuer, audience, type; then the owner must still resolve."""
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                self._secret,
                algorithms=["HS256"],
                audience=self.resource_url,
                issuer=self.issuer_url,
                options={"require": ["exp", "aud", "iss", "sub", "jti"]},
            )
        except jwt.PyJWTError:
            return None
        if claims.get("type") != token_type:
            return None
        if self.owner.resolve(str(claims["sub"]), int(claims.get("gen", -1))) is None:
            return None
        return claims

    # ------------------------------------------------------------------
    # GitHub callback (pages.py calls this)

    def _prune_pending(self) -> None:
        now = time.monotonic()
        for table in (self._pending, self._approved):
            for key in [k for k, p in table.items() if now - p.created_at >= PENDING_STATE_TTL]:
                del table[key]

    def _open_request(self, request_id: str | None) -> _PendingAuth:
        """The pending request, if it exists and sign-in is open; else CallbackError."""
        self._prune_pending()
        pending = self._pending.get(request_id or "")
        if pending is None or not self.window.is_open():
            raise CallbackError(SIGNIN_CLOSED, status=403)
        return pending

    def show_consent(self, request_id: str | None) -> ConsentView:
        """The consent page is being rendered for this browser: issue its nonce."""
        pending = self._open_request(request_id)
        pending.consent_nonce = secrets.token_urlsafe(32)
        client = self._clients.get(pending.client_id)
        return ConsentView(
            client_name=(client.client_name if client else None) or "unnamed client",
            redirect_uri=str(pending.params.redirect_uri),
            started_at=pending.started_at,
            nonce=pending.consent_nonce,
        )

    def _consenting(self, request_id: str | None, cookie: str | None, form: str | None) -> str:
        """Check the consent form came from the page we showed this browser."""
        pending = self._open_request(request_id)
        nonce = pending.consent_nonce
        if not (_same_secret(nonce, cookie) and _same_secret(nonce, form)):
            logger.warning("consent form without a matching nonce")
            raise CallbackError("This approval did not come from the sign-in page.", status=403)
        return str(request_id)

    def approve(self, request_id: str | None, cookie: str | None, form: str | None) -> Approved:
        """The owner approved: bind this browser and send it on to GitHub."""
        pending = self._pending.pop(self._consenting(request_id, cookie, form))
        pending.browser = secrets.token_urlsafe(32)
        pending.github_verifier = secrets.token_urlsafe(48)
        state = secrets.token_urlsafe(32)
        self._approved[state] = pending
        logger.info("sign-in approved on the consent page", extra={"client_id": pending.client_id})
        url = self.upstream.authorize_url(state, _pkce_challenge(pending.github_verifier))
        return Approved(github_url=url, browser=pending.browser)

    def cancel(self, request_id: str | None, cookie: str | None, form: str | None) -> str:
        """The owner declined: tell the client, start nothing."""
        pending = self._pending.pop(self._consenting(request_id, cookie, form))
        logger.info("sign-in declined on the consent page", extra={"client_id": pending.client_id})
        return construct_redirect_uri(
            str(pending.params.redirect_uri), error="access_denied", state=pending.params.state
        )

    async def handle_callback(
        self, code: str | None, state: str | None, browser: str | None
    ) -> str:
        """GitHub redirected back to us; return where the browser goes next."""
        if not code or not state:
            raise CallbackError("missing code or state")
        self._prune_pending()
        pending = self._approved.pop(state, None)
        if pending is None:
            raise CallbackError("This sign-in link has expired or was already used.")
        if not _same_secret(pending.browser, browser):
            logger.warning("callback from a browser that did not approve the sign-in")
            raise CallbackError("This sign-in was approved in another browser.", status=403)
        user = await self.identify(code, pending.github_verifier)
        subject = self.owner.login_github(user)
        if subject is None:
            logger.warning("rejected github login", extra={"login": user.login, "id": user.id})
            raise CallbackError(f"GitHub user {user.login!r} is not allowed", status=403)
        our_code = secrets.token_urlsafe(32)
        self._codes[our_code] = AuthorizationCode(
            code=our_code,
            scopes=pending.params.scopes or SCOPES,
            expires_at=time.time() + AUTH_CODE_TTL,
            client_id=pending.client_id,
            code_challenge=pending.params.code_challenge,
            redirect_uri=pending.params.redirect_uri,
            redirect_uri_provided_explicitly=pending.params.redirect_uri_provided_explicitly,
            resource=self.resource_url,
            subject=subject,
        )
        logger.info("authorization granted", extra={"client_id": pending.client_id})
        return construct_redirect_uri(
            str(pending.params.redirect_uri), code=our_code, state=pending.params.state
        )

    # ------------------------------------------------------------------
    # OAuthAuthorizationServerProvider protocol

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self._clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        self._prune_clients()
        if _cid(client_info) not in self._clients and len(self._clients) >= MAX_CLIENTS:
            logger.warning("client registration rejected: limit reached")
            raise RegistrationError(
                error="invalid_client_metadata",
                error_description="registration limit reached",
            )
        self._clients[_cid(client_info)] = client_info
        self._save_clients()
        logger.info(
            "registered client",
            extra={
                "client_id": client_info.client_id,
                "redirect_uris": [str(u) for u in client_info.redirect_uris or []],
            },
        )

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        if params.resource and not _same_resource(params.resource, self.resource_url):
            logger.warning("authorize for a foreign resource", extra={"resource": params.resource})
            raise AuthorizeError(
                error="invalid_request",
                error_description=f"unknown resource; this server is {self.resource_url}",
            )
        consent_url = f"{self.issuer_url}/auth/consent"
        if not self.window.is_open():
            logger.warning("sign-in attempt while sign-in is closed")
            return consent_url  # no request id: the page explains that sign-in is closed
        self._prune_pending()
        if len(self._pending) >= MAX_PENDING:  # never evict: a flood must not drop a real one
            raise AuthorizeError(
                error="temporarily_unavailable",
                error_description="too many sign-in requests in progress; retry in 10 minutes",
            )
        request_id = secrets.token_urlsafe(32)
        self._pending[request_id] = _PendingAuth(client_id=_cid(client), params=params)
        return construct_redirect_uri(consent_url, request=request_id)

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        code = self._codes.get(authorization_code)
        if code is None or code.client_id != client.client_id:
            return None
        if code.expires_at < time.time():
            del self._codes[authorization_code]
            return None
        return code

    def _issue(
        self, client: OAuthClientInformationFull, subject: str, scopes: list[str]
    ) -> OAuthToken:
        gen = self.owner.generation
        return OAuthToken(
            access_token=self._mint("access", _cid(client), subject, ACCESS_TOKEN_TTL, gen),
            token_type="Bearer",
            expires_in=ACCESS_TOKEN_TTL,
            scope=" ".join(scopes),
            refresh_token=self._mint("refresh", _cid(client), subject, REFRESH_TOKEN_TTL, gen),
        )

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        self._codes.pop(authorization_code.code, None)
        subject = authorization_code.subject
        if subject is None:  # handle_callback always sets it
            raise TokenError(error="invalid_grant", error_description="code has no subject")
        self._touch_client(_cid(client))
        return self._issue(client, subject, authorization_code.scopes)

    def _refresh_reused(self, jti: str) -> bool:
        """True if this refresh token was already exchanged; revokes all
        sessions unless it is a quick retry of the same exchange."""
        used = self._used_refresh.get(jti)
        if used is None:
            return False
        if time.time() - used[1] > REFRESH_REUSE_GRACE:
            logger.warning("refresh token reuse: revoking all sessions")
            self.owner.revoke_all()
        return True

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        claims = self._verify(refresh_token, "refresh")
        if claims is None or claims.get("client_id") != _cid(client):
            return None
        if self._refresh_reused(str(claims["jti"])):
            return None
        return RefreshToken(
            token=refresh_token,
            client_id=_cid(client),
            scopes=list(claims.get("scopes", SCOPES)),
            expires_at=int(claims["exp"]),
            subject=str(claims["sub"]),
        )

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        claims = self._verify(refresh_token.token, "refresh")
        if claims is None or refresh_token.subject is None:
            raise TokenError(error="invalid_grant", error_description="refresh token invalid")
        self._used_refresh[str(claims["jti"])] = [float(claims["exp"]), time.time()]
        self._save_used_refresh()
        self._touch_client(_cid(client))
        return self._issue(client, refresh_token.subject, scopes or refresh_token.scopes)

    async def load_access_token(self, token: str) -> AccessToken | None:
        claims = self._verify(token, "access")
        if claims is None:
            return None
        return AccessToken(
            token=token,
            client_id=str(claims.get("client_id", "")),
            scopes=list(claims.get("scopes", [])),
            expires_at=int(claims["exp"]),
            resource=self.resource_url,
            subject=str(claims["sub"]),
            claims=claims,
        )

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        # Single owner: revoking any token ends every session.
        self.owner.revoke_all()
