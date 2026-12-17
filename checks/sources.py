"""Check 10, part models: every bought part is modelled from a STEP file, its maker's or, if the maker publishes
none, a reliable third party's (a distributor, a CAD library, or a well-used model by an identifiable author).

A design keeps a register (MODEL_SOURCES): BOM line -> record, saying what the CAD's model of that part is:

    kind "maker-step"        the maker's STEP file, kept in the repository at `file`
    kind "third-party-step"  someone else's STEP file, at `file`; `author` says whose
    kind "standard"          generated from a standard (ISO screws from bd_warehouse); `standard` says which
    kind "drawing"           drawn from the maker's dimensioned drawing at `url`, because no STEP file was found;
                             `searched` says when and where it was looked for
    kind "placeholder"       a stand-in of roughly the right size
    kind "lumped"            not a shape at all, only a mass (cables): a warning, since it has no STEP to find

Every record has `url`: where the model or the drawing came from. A STEP file that has been found but is not in
the repository yet is a failure, and so is a placeholder, a drawing with no recorded search, or a part with no
record. A drawing after a search that found nothing is a warning.
"""

from __future__ import annotations

from pathlib import Path

from .common import Finding, Result

STEP_KINDS = ("maker-step", "third-party-step")


def check(parts: dict, sources: dict, root: Path, loaded: set | None = None) -> Result:
    """parts: part key -> BOM line, for the bought parts. sources: BOM line -> record (above). root: what a
    record's `file` is relative to. loaded: the files the CAD actually imported (paths relative to root); a STEP
    file in the repository that the CAD does not use still fails."""
    res = Result("sources")
    by_bom: dict[str, list[str]] = {}
    for key, bom in parts.items():
        by_bom.setdefault(bom, []).append(key)
    rows = {}
    for bom, keys in sorted(by_bom.items()):
        rec, first, n = sources.get(bom), keys[0], len(keys)

        def say(msg, severity="fail"):
            res.findings.append(Finding("sources", first, f"{bom} (x{n}): {msg}", severity))

        if rec is None:
            say("no record of where its model comes from")
            rows[bom] = "no record"
            continue
        kind, url = rec.get("kind"), rec.get("url", "")
        rows[bom] = kind
        if kind in STEP_KINDS:
            f = rec.get("file")
            if not f or not (root / f).exists():
                say(f"{kind} file found ({url}) but not in the repository yet")
            elif loaded is not None and f not in loaded:
                say(f"{kind} file is in the repository ({f}) but the CAD does not use it yet")
            elif kind == "third-party-step" and not rec.get("author"):
                say("third-party STEP file with no author recorded")
        elif kind == "standard":
            if not rec.get("standard"):
                say("generated part with no standard named")
        elif kind == "drawing":
            if not rec.get("searched"):
                say("drawn from a drawing, but no search for a STEP file is recorded")
            else:
                say(f"no STEP file found ({rec['searched']}); drawn from {url or 'an unnamed drawing'}", "warn")
        elif kind == "lumped":
            say(f"not modelled as a part: {rec.get('note', 'a lumped mass')}", "warn")
        elif kind == "placeholder":
            say(f"placeholder: {rec.get('note', 'size not verified')}")
        else:
            say(f"unknown model kind {kind!r}")
    res.summary = rows
    return res
