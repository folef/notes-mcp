"""The one browser route: GitHub's OAuth callback, plus its error page.

/authorize sends the browser straight to GitHub, so there is no login page
and no admin page. Plain server-rendered HTML, no scripts; CSP forbids
everything but inline styles; responses are no-store and can't be framed.
"""

from __future__ import annotations

from html import escape

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from notes_mcp.auth import CallbackError, NotesOAuthProvider


def error_page(message: str, status: int) -> HTMLResponse:
    return HTMLResponse(
        "<!doctype html><html><head><meta charset=utf-8><title>Sign-in problem</title>"
        "<style>body{font:1rem/1.5 system-ui,sans-serif;max-width:40rem;margin:3rem auto;"
        "padding:0 1rem}</style></head><body><h1>Sign-in problem</h1>"
        f"<p>{escape(message)}</p><p>Start again from the connector in Claude's settings.</p>"
        "</body></html>",
        status_code=status,
        headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
            "frame-ancestors 'none'",
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        },
    )


def register(mcp: FastMCP, provider: NotesOAuthProvider) -> None:
    @mcp.custom_route("/auth/callback", methods=["GET"])  # type: ignore[untyped-decorator]
    async def auth_callback(request: Request) -> Response:
        try:
            url = await provider.handle_callback(
                request.query_params.get("code"), request.query_params.get("state")
            )
        except CallbackError as exc:
            return error_page(str(exc), exc.status)
        return RedirectResponse(url, status_code=302)
