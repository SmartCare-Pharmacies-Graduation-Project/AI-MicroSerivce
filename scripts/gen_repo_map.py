#!/usr/bin/env python
"""
Generate .agents/context/repo-map.md — a file-by-file map of the code, taken from each module's
docstring, so humans and AI agents can orient themselves without reading every file.

    python scripts/gen_repo_map.py            # rewrite the map
    python scripts/gen_repo_map.py --check    # exit 1 if it is out of date (used in CI)

Add a one-line module docstring to any new file and it appears here automatically.
"""
import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".agents" / "context" / "repo-map.md"
SKIP_DIRS = {"__pycache__", "generated", "tests", ".git", "alembic"}
ROOTS = ["App", "Jobs", "scripts", "proto"]


def summary(path: Path) -> str:
    if path.suffix == ".proto":
        for line in path.read_text().splitlines():
            if line.startswith("//") and line.strip("/ ").strip():
                return line.strip("/ ").strip()
        return ""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text()))
    except SyntaxError:
        return ""
    if not doc:
        return ""
    # Many older docstrings start with a "path/to/file.py -----" banner; drop it.
    doc = re.sub(r"^\s*\S+\.py\s*-{3,}\s*", "", doc)
    doc = re.sub(r"-{3,}", "", doc).strip()
    first = " ".join(line.strip() for line in doc.split("\n\n")[0].splitlines())
    return (first[:117] + "...") if len(first) > 120 else first


def render() -> str:
    lines = [
        "# Repo map (generated — do not edit)",
        "",
        "Regenerate with `python scripts/gen_repo_map.py` (CI fails if it is stale). "
        "The description is each file's module docstring; a blank means the file has none.",
        "",
    ]
    for top in ROOTS:
        base = ROOT / top
        files = sorted(
            p for p in base.rglob("*")
            if p.is_file() and p.suffix in {".py", ".proto"}
            and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.name != "__init__.py"
        )
        lines += [f"## `{top}/`", ""]
        current = None
        for p in files:
            rel = p.relative_to(ROOT)
            folder = str(rel.parent)
            if folder != current:
                lines += ["", f"**`{folder}/`**", ""]
                current = folder
            desc = summary(p)
            lines.append(f"- `{rel.name}`" + (f" — {desc}" if desc else ""))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ns = ap.parse_args()
    content = render()
    if ns.check:
        ok = OUT.exists() and OUT.read_text() == content
        if not ok:
            print("repo-map.md is stale: run `python scripts/gen_repo_map.py`", file=sys.stderr)
        sys.exit(0 if ok else 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(content)
    print(f"wrote {OUT.relative_to(ROOT)}")
