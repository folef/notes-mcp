"""Path grants: which repo paths a principal may read, write or propose.

Patterns are glob-matched against repo-relative paths (`*` within one path
segment, `**` across segments). A pattern also covers everything beneath
what it names, so "kitchen" and "kitchen/**" both grant the folder and its
contents. Resources are addressed as "resources/<resource_id>".

Every path has one write tier, decided in this order:
- never: matches a never pattern, or matches nothing (deny by default);
- propose: matches a propose pattern; the change goes to a review branch
  and a pull request, never to the tracked branch;
- write: matches a write pattern; committed to the tracked branch.
So a never pattern beats propose, and propose beats write. Writable and
proposable paths are also readable.

Never and propose patterns match without regard to case; write patterns
match exactly. The repo is also checked out on case-insensitive file systems
(macOS), where "Context.md" and "context.md" are one file, so a case variant
of a protected path must not fall through to the write tier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath


class Tier(StrEnum):
    WRITE = "write"
    PROPOSE = "propose"


def _expand(patterns: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in patterns:
        pattern = raw.strip().strip("/")
        if pattern in ("", "**"):
            out.append("**")
            continue
        base = pattern.removesuffix("/**")
        out += [base, f"{base}/**"]
    return tuple(out)


def _valid(path: str) -> bool:
    """Never let an unnormalized path glob its way out."""
    parts = path.split("/")
    return bool(path) and not path.startswith("/") and all(s not in ("", ".", "..") for s in parts)


def _matches(path: str, patterns: tuple[str, ...], *, any_case: bool = False) -> bool:
    if "**" in patterns:
        return True
    candidate = PurePosixPath(path)
    return any(candidate.full_match(p, case_sensitive=not any_case) for p in patterns)


@dataclass(frozen=True)
class Grants:
    read: tuple[str, ...] = ()
    write: tuple[str, ...] = ()
    propose: tuple[str, ...] = ()
    never: tuple[str, ...] = ()

    @classmethod
    def build(
        cls,
        read: Sequence[str],
        write: Sequence[str],
        propose: Sequence[str] = (),
        never: Sequence[str] = (),
    ) -> Grants:
        w, p = _expand(write), _expand(propose)
        return cls(read=_expand(read) + w + p, write=w, propose=p, never=_expand(never))

    def can_read(self, path: str) -> bool:
        return _valid(path) and _matches(path, self.read)

    def write_tier(self, path: str) -> Tier | None:
        if not _valid(path) or _matches(path, self.never, any_case=True):
            return None
        if _matches(path, self.propose, any_case=True):
            return Tier.PROPOSE
        if _matches(path, self.write):
            return Tier.WRITE
        return None

    def can_write(self, path: str) -> bool:
        return self.write_tier(path) is Tier.WRITE


def strictest(*tiers: Tier | None) -> Tier | None:
    """The most restrictive of several tiers (None, i.e. never, wins)."""
    if any(t is None for t in tiers):
        return None
    return Tier.PROPOSE if Tier.PROPOSE in tiers else Tier.WRITE


FULL = Grants.build(read=[], write=["**"])
NONE = Grants()
