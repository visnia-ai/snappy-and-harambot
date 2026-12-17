"""The Build view: a robot's bill of materials and its documents (what crab-bot's static viewer page showed).

- **Docs**: [build] docs in robot.toml (globs relative to the design folder; default README.md, spec.md, docs/*.md),
  served as Markdown for the browser to render, with the images they link to.
- **Priced BOM**: [build] bom, a JSON in crab-bot's cad/bom.py format (categories of items with qty, unit_eur,
  line_eur, availability, shop, url, notes, key). [build] bom_script (with bom_env) writes it when it is missing or
  older than the script.
- **Parts from the CAD**: the parts export ([studio] parts: parts.json from tools/export_parts.py, or Mico's own
  exporter) counted by BOM line, with where each line's model comes from (the design's MODEL_SOURCES register, check
  10) and, if the priced BOM has the line, its price. Printed parts are listed apart.
- **Summary**: the design's summary.json beside the parts export (mass, standing test), when there is one.

The design's model_sources.py is plain data (and Mico's bom_of()); it is read by path, nothing else is imported.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from studio.robot import REPO

DEFAULT_DOCS = ["README.md", "spec.md", "docs/*.md"]
FILE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
              ".gif": "image/gif", ".webp": "image/webp", ".pdf": "application/pdf"}
SUMMARY_KEYS = ("variant", "total_g", "servos", "servos_small", "servo", "stance", "issues")


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


class BuildStore:
    def __init__(self, entry: dict, root: Path = REPO):
        self.root = root
        self.entry = entry
        toml_dir = (root / entry["toml"]).parent if entry.get("toml") else root / entry["project"]
        self.base = root / entry["design"] if entry.get("design") else toml_dir
        self.cfg = entry.get("build") or {}
        self.parts_dir = root / entry["parts"] if entry.get("parts") else None

    def _inside(self, rel: str) -> Path:
        p = (self.base / rel).resolve()
        if not p.is_relative_to(self.base.resolve()):
            raise ValueError(f"outside the robot's folder: {rel!r}")
        return p

    # ------------------------------------------------------------------------------------------ docs
    def docs(self) -> list[dict]:
        out, seen = [], set()
        for pattern in self.cfg.get("docs", DEFAULT_DOCS):
            for p in sorted(self.base.glob(pattern)):
                if p.suffix.lower() != ".md" or not p.is_file() or p in seen:
                    continue
                seen.add(p)
                rel = p.relative_to(self.base).as_posix()
                try:
                    head = p.read_text(errors="replace")[:4000]
                except OSError:
                    continue
                st = p.stat()
                out.append({"path": rel, "title": _title(head, rel), "bytes": st.st_size, "mtime": st.st_mtime})
        return out

    def doc(self, rel: str) -> dict:
        p = self._inside(rel)
        if p.suffix.lower() != ".md" or not p.is_file():
            raise FileNotFoundError(rel)
        return {"path": p.relative_to(self.base.resolve()).as_posix(), "text": p.read_text(errors="replace")}

    def file(self, rel: str) -> tuple[Path, str]:
        """An image (or PDF) a document links to, inside the robot's folder."""
        p = self._inside(rel)
        kind = FILE_TYPES.get(p.suffix.lower())
        if kind is None:
            raise ValueError(f"not an image: {rel!r}")
        if not p.is_file():
            raise FileNotFoundError(rel)
        return p, kind

    # ------------------------------------------------------------------------------------------ BOM
    def _priced(self) -> tuple[dict | None, str | None]:
        rel = self.cfg.get("bom")
        if not rel:
            return None, None
        path = self._inside(rel)
        script = self._inside(self.cfg["bom_script"]) if self.cfg.get("bom_script") else None
        stale = script is not None and script.exists() and (
            not path.exists() or path.stat().st_mtime < script.stat().st_mtime)
        if stale:
            env = {**os.environ, **{k: str(v) for k, v in (self.cfg.get("bom_env") or {}).items()}}
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                r = subprocess.run([sys.executable, str(script)], cwd=self.base, env=env, capture_output=True,
                                   text=True, timeout=120)
            except (OSError, subprocess.SubprocessError) as e:
                return None, f"{self.cfg['bom_script']} failed: {e}"
            if r.returncode:
                return None, f"{self.cfg['bom_script']} failed:\n{(r.stdout + r.stderr)[-2000:]}"
        if not path.exists():
            return None, f"{rel} does not exist" + (f" (run {self.cfg['bom_script']})" if script else "")
        try:
            return json.loads(path.read_text()), None
        except (OSError, ValueError) as e:
            return None, f"could not read {rel}: {e}"

    def _sources(self):
        """(MODEL_SOURCES, bom_of or None, file) from the design's model_sources.py, if it has one."""
        for rel in ("cad/model_sources.py", "model_sources.py"):
            f = self.base / rel
            if not f.exists():
                continue
            name = f"studio_model_sources_{abs(hash(str(f)))}"
            spec = importlib.util.spec_from_file_location(name, f)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception:  # noqa: BLE001  a broken register is reported as missing, the view still works
                return {}, None, rel
            return getattr(mod, "MODEL_SOURCES", {}), getattr(mod, "bom_of", None), rel
        return {}, None, None

    def _parts(self) -> list[dict]:
        if self.parts_dir is None:
            return []
        try:
            return json.loads((self.parts_dir / "parts.json").read_text())["parts"]
        except (OSError, ValueError, KeyError):
            return []

    def bom(self) -> dict:
        priced, priced_error = self._priced()
        sources, bom_of, sources_file = self._sources()
        parts = self._parts()
        lines: dict[str, dict] = {}
        printed = []
        for p in parts:
            name = p["name"]
            short = name.split("/", 1)[1] if "/" in name else name
            link = name.split("/", 1)[0] if "/" in name else p.get("body")
            if p.get("kind") == "printed":
                printed.append({"name": short, "link": link, "key": name})
                continue
            if p.get("kind") == "graphic":
                continue
            key = bom_of(short) if bom_of else p.get("category") or short
            if key is None:  # a design may omit a fragment included in another bought part
                continue
            line = lines.setdefault(key, {"key": key, "qty": 0, "kinds": {}, "parts": []})
            kind = p.get("kind") or "component"
            line["kinds"][kind] = line["kinds"].get(kind, 0) + 1
            if kind != "horn":  # horns ship with their servo: counted apart
                line["qty"] += 1
            if len(line["parts"]) < 40:
                line["parts"].append(name)
        priced_by_key = {}
        for cat in (priced or {}).get("categories", []):
            for it in cat.get("items", []):
                if it.get("key"):
                    priced_by_key[it["key"]] = {**it, "category": cat.get("name")}
        out_lines = []
        for key, line in sorted(lines.items(), key=lambda kv: (-kv[1]["qty"], kv[0])):
            src = sources.get(key)
            out_lines.append({**line, "source": src, "priced": priced_by_key.get(key)})
        summary = None
        if self.parts_dir is not None and (self.parts_dir.parent / "summary.json").exists():
            try:
                s = json.loads((self.parts_dir.parent / "summary.json").read_text())
                summary = {k: s[k] for k in SUMMARY_KEYS if k in s}
            except (OSError, ValueError):
                summary = None
        return {"priced": priced, "priced_error": priced_error, "priced_file": self.cfg.get("bom"),
                "lines": out_lines, "printed": printed, "sources_file": sources_file,
                "sources_not_in_cad": [k for k in sources if k not in lines],
                "parts_file": (self.parts_dir / "parts.json").relative_to(self.root).as_posix()
                if self.parts_dir is not None and self.parts_dir.is_relative_to(self.root) else None,
                "has_parts": bool(parts), "summary": summary}
