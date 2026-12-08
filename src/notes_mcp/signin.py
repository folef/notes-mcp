"""Sign-in is closed by default; the owner opens a short window.

The window is a file in the OAuth state dir holding the Unix time until
which sign-in is open. It is written from the admin side (over Tailscale
SSH, `make atlas-signin-open`), never through HTTP, so nothing reachable
from the internet can open it. A missing, unreadable or implausibly distant
value means closed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

WINDOW_FILE = "signin_open_until"
# A value further ahead than this is treated as a mistake, not as an open door.
MAX_WINDOW_SECONDS = 30 * 60


@dataclass(frozen=True)
class SignInWindow:
    path: Path

    @classmethod
    def in_state_dir(cls, state_dir: Path) -> SignInWindow:
        return cls(state_dir / WINDOW_FILE)

    def is_open(self) -> bool:
        try:
            until = int(self.path.read_text().strip())
        except OSError, ValueError:
            return False
        return 0 < until - time.time() <= MAX_WINDOW_SECONDS
