"""The browser routes: the consent page, GitHub's OAuth callback, error pages.

/authorize sends the browser to /auth/consent, which names the client that
asks for access and waits for an explicit approval before anything goes to
GitHub. The approval is tied to the browser that saw the page (a nonce in a
SameSite=Strict cookie and in the form), and the callback is accepted only
from the browser that approved (a second cookie). No login page, no admin
page. Plain server-rendered HTML, no scripts; CSP forbids everything but
inline styles; responses are no-store and can't be framed.
"""

from __future__ import annotations

import datetime as dt
from html import escape
from typing import Literal

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from notes_mcp.auth import PENDING_STATE_TTL, CallbackError, ConsentView, NotesOAuthProvider

# __Host-: Secure, no Domain, Path=/ — a sibling subdomain can't set or read them.
CONSENT_COOKIE = "__Host-atlas-consent"
BROWSER_COOKIE = "__Host-atlas-signin"

_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
    "frame-ancestors 'none'",
    "Cache-Control": "no-store",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
_STYLE = (
    "body{font:1rem/1.5 system-ui,sans-serif;max-width:40rem;margin:3rem auto;padding:0 1rem}"
    "dt{font-weight:600}dd{margin:0 0 .75rem}"
    "button{font:inherit;padding:.5rem 1rem;margin-right:.5rem}"
)


def _page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(
        f"<!doctype html><html lang=en><head><meta charset=utf-8><title>{escape(title)}</title>"
        f"<style>{_STYLE}</style></head><body><h1>{escape(title)}</h1>{body}</body></html>",
        status_code=status,
        headers=_HEADERS,
    )


def error_page(message: str, status: int) -> HTMLResponse:
    return _page(
        "Sign-in problem",
        f"<p>{escape(message)}</p><p>Start again from the connector in Claude's settings.</p>",
        status,
    )


def _set_cookie(
    response: Response, name: str, value: str, samesite: Literal["strict", "lax"]
) -> None:
    response.set_cookie(
        name,
        value,
        max_age=PENDING_STATE_TTL,
        path="/",
        secure=True,
        httponly=True,
        samesite=samesite,
    )


def _consent_body(request_id: str, view: ConsentView) -> str:
    started = dt.datetime.fromtimestamp(view.started_at, dt.UTC).strftime("%H:%M:%S UTC")
    return (
        "<p>A client asks for access to your Atlas notes. Approve only if you started "
        "this sign-in yourself, just now, from Claude.</p><dl>"
        f"<dt>Client</dt><dd>{escape(view.client_name)}</dd>"
        f"<dt>Sends you back to</dt><dd>{escape(view.redirect_uri)}</dd>"
        f"<dt>Requested at</dt><dd>{escape(started)}</dd>"
        "<dt>Access</dt><dd>Read all of Atlas; write notes, tasks and domain files; "
        "propose changes elsewhere</dd></dl>"
        '<form method="post" action="/auth/consent">'
        f'<input type="hidden" name="request" value="{escape(request_id, quote=True)}">'
        f'<input type="hidden" name="nonce" value="{escape(view.nonce, quote=True)}">'
        '<button name="decision" value="approve">Approve and continue to GitHub</button>'
        '<button name="decision" value="cancel">Cancel</button></form>'
    )


def consent_page(request_id: str, view: ConsentView) -> HTMLResponse:
    response = _page("Connect to Atlas?", _consent_body(request_id, view))
    _set_cookie(response, CONSENT_COOKIE, view.nonce, "strict")
    return response


def register(mcp: FastMCP, provider: NotesOAuthProvider) -> None:
    @mcp.custom_route("/auth/consent", methods=["GET"])  # type: ignore[untyped-decorator]
    async def consent(request: Request) -> Response:
        request_id = request.query_params.get("request")
        try:
            view = provider.show_consent(request_id)
        except CallbackError as exc:
            return error_page(str(exc), exc.status)
        return consent_page(str(request_id), view)

    @mcp.custom_route("/auth/consent", methods=["POST"])  # type: ignore[untyped-decorator]
    async def consent_decision(request: Request) -> Response:
        form = await request.form()
        proof = (
            _text(form.get("request")),
            request.cookies.get(CONSENT_COOKIE),
            _text(form.get("nonce")),
        )
        try:
            response = _decide(provider, form.get("decision") == "approve", proof)
        except CallbackError as exc:
            return error_page(str(exc), exc.status)
        response.delete_cookie(CONSENT_COOKIE, path="/", secure=True, httponly=True)
        response.headers["Cache-Control"] = "no-store"
        return response

    @mcp.custom_route("/auth/callback", methods=["GET"])  # type: ignore[untyped-decorator]
    async def auth_callback(request: Request) -> Response:
        try:
            url = await provider.handle_callback(
                request.query_params.get("code"),
                request.query_params.get("state"),
                request.cookies.get(BROWSER_COOKIE),
            )
        except CallbackError as exc:
            return error_page(str(exc), exc.status)
        response = RedirectResponse(url, status_code=302)
        response.delete_cookie(BROWSER_COOKIE, path="/", secure=True, httponly=True)
        return response


def _decide(
    provider: NotesOAuthProvider, approve: bool, proof: tuple[str | None, str | None, str | None]
) -> Response:
    if not approve:
        return RedirectResponse(provider.cancel(*proof), status_code=303)
    approved = provider.approve(*proof)
    response = RedirectResponse(approved.github_url, status_code=303)
    _set_cookie(response, BROWSER_COOKIE, approved.browser, "lax")
    return response


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None
