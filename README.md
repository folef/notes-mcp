# notes-mcp (Atlas fork)

Remote MCP server that exposes a notes git repo to Claude (web, desktop,
mobile) as a custom connector. Fork of
[johnhringiv/notes-mcp](https://github.com/johnhringiv/notes-mcp), hardened
for one owner and a repo that also holds instructions Claude loads
(`CLAUDE.md`, rules, skills).

What this fork changes, and why, is in the Atlas audit report
(`docs/atlas-server-audit.md` in `folef/folef-atlas`). In short:

- **One owner.** Exactly one GitHub login (`OWNER_GITHUB_LOGIN`) gets in;
  its numeric GitHub id is pinned at first sign-in. No members, no admin
  page, no access codes.
- **Reads everything, writes only `WRITE_PATHS`** (default `notes`). A
  connector session can never change instructions, rules or skills, so a
  prompt injection can't persist itself.
- **Reduced tools.** Read: `list_notes`, `read_note`, `search_notes`,
  `read_note_file`, `note_history`, `list_resources`, `read_resource`.
  Write: `create_note`, `append_to_note`, `edit_note` (256 KiB cap).
  No scripts, no file uploads, no moves, no resource imports, no prettier.
- **Stricter OAuth.** PKCE S256, RFC 8707 resource binding (`aud` is
  `$PUBLIC_URL/mcp`), 15-minute access tokens, rotating 14-day refresh
  tokens with reuse detection (reuse revokes everything).
- **Auth is mandatory.** The server refuses to start without `PUBLIC_URL`,
  the GitHub OAuth app, the owner login, or git.

`PRD.md` describes upstream's design; where it differs from the list above,
this fork wins.

## Running

You need a private notes repo on GitHub, a Docker host, and HTTPS in front
of `127.0.0.1:8000` (any reverse proxy; the MCP endpoint streams, so turn
off response buffering).

1. **GitHub OAuth app** (github.com → Settings → Developer settings → OAuth
   Apps → New OAuth App): callback `https://<host>/auth/callback`, device
   flow off. Keep the client id and secret.
2. **Fine-grained token**: only the notes repo, Contents read and write,
   nothing else.
3. **Configure**: `cp .env.example .env`, fill it in, and put the two
   secrets as files `github_token` and `github_oauth_client_secret` in
   `SECRETS_DIR` (owned by UID 1000, mode 0400). No secret goes in `.env`.
4. **Run**: `docker compose up -d --build`. The container runs as UID 1000
   with a read-only root filesystem, no capabilities and resource limits.
5. **Verify**: `curl https://<host>/health` returns `{"status":"ok"}`;
   `curl -i -X POST https://<host>/mcp` returns 401 with
   `WWW-Authenticate`.
6. **Connect**: Claude → Settings → Connectors → Add custom connector →
   `https://<host>/mcp`, then sign in with the owner's GitHub account.

Base images are pinned by digest in the `Dockerfile`; bump them deliberately
(`docker buildx imagetools inspect <tag>`). Nothing is published to a
registry: build the image where it runs.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests && uv run ruff format --check src tests
uv run ty check
```

Needs `git` and `rg` (ripgrep) on PATH. CI runs the same checks on every
push and pull request.

## Layout

```
src/notes_mcp/
├── server.py      # FastMCP app, access guard, tool registration, /health
├── auth.py        # OAuth 2.1 provider (GitHub identity, JWTs, refresh rotation)
├── owner.py       # the single owner: id pinning, grants, revoke-all
├── pages.py       # /auth/consent (consent page), /auth/callback, error pages
├── signin.py      # sign-in window: closed unless the owner opened it
├── access.py      # path grants (read / write patterns)
├── config.py      # env loading and validation (secrets: NAME or NAME_FILE)
├── git_ops.py     # pull, commit, push, clone at startup, write_flow
├── notes.py       # note model: list, read, search, create, append, edit
├── resources.py   # read-only reference documents
├── files.py       # read_note_file
├── templates.py   # create_note templates
├── logging.py     # structured JSON logging
└── errors.py      # structured errors
tests/             # access sweep, OAuth flow, git integration
```
