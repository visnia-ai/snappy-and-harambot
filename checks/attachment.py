"""Check 11, attachment: every part of a link is held to the link's main printed part, through fasteners or recorded
bonds. A part nothing holds (a cover with no screw, a pad never glued) would fall off.

The parts of a link are the nodes of a graph. A fastener joins every part it passes through or threads into (its
clamped parts, its thread part, its insert, and its own solid); a bond (part a, part b, how) joins two parts that are
glued, pressed, latched or clipped together and says how. Starting from the link's main printed part (the largest
printed part by volume, or the largest part when the link has no printed one), every part must be reachable.
Fasteners themselves (screws, inserts, nuts) and graphics need not be held: a screw holds others, and a graphic is a
picture on a screen. (After Mico's check_attachment.)
"""

from __future__ import annotations

from .common import Finding, Result

SKIP_KINDS = ("fastener", "graphic")


def joins_of(fasteners: list) -> dict:
    """Fastener name -> the part keys it joins (checks.fasteners.Fastener: clamps, thread, inserted)."""
    out = {}
    for f in fasteners:
        keys = [*f.clamps, f.thread, getattr(f, "inserted", "")]
        out[f.name] = {k for k in keys if k}
    return out


def check(parts: dict, joins: dict, bonds: list, main: str | None = None, skip: set | frozenset = frozenset()) -> Result:
    """One link. parts: key -> volume (mm3), with the printed ones first in `main` or chosen by volume. joins:
    fastener name -> set of part keys it joins. bonds: [(a, b, how)]. skip: keys that need not be held (fasteners,
    graphics). main: the part the others must hang on (default: the largest of `parts`)."""
    res = Result("attachment")
    adj: dict[str, set] = {}

    def link(a, b):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    for name, keys in joins.items():
        keys = sorted(keys)
        for a in keys:
            for b in keys:
                if a != b:
                    link(a, b)
    for a, b, *_ in bonds:
        if a and b:
            link(a, b)
    held = [k for k in parts if k not in skip]
    if len(held) < 2:
        res.summary = {"parts": len(held), "loose": 0}
        return res
    root = main if main in parts else max(held, key=lambda k: parts[k])
    seen, todo = set(), [root]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo += [m for m in adj.get(n, ()) if m not in seen]
    loose = [k for k in held if k not in seen]
    for k in loose:
        res.findings.append(Finding("attachment", k, f"not held to {root}: no fastener or recorded bond joins it to "
                                    "the rest of its link"))
    res.summary = {"parts": len(held), "main": root, "loose": len(loose)}
    return res
