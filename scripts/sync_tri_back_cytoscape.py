#!/usr/bin/env python3
"""Copy or check shared TRI-BACK Cytoscape presentation JS and CSS across consumers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "shared" / "tri_back_cytoscape"

COPIES: list[tuple[Path, list[Path]]] = [
    (
        SHARED / "tri_back_cytoscape.js",
        [
            ROOT / "prototypes" / "tri_back_study_app" / "assets" / "tri_back_cytoscape.js",
            ROOT
            / "prototypes"
            / "tri_back_study_app"
            / ".web"
            / "public"
            / "tri_back_cytoscape.js",
            ROOT / "Graphs" / "app" / "public" / "js" / "tri_back_cytoscape.js",
        ],
    ),
    (
        SHARED / "tri_back_cytoscape.css",
        [
            ROOT / "prototypes" / "tri_back_study_app" / "assets" / "tri_back_cytoscape.css",
            ROOT
            / "prototypes"
            / "tri_back_study_app"
            / ".web"
            / "public"
            / "tri_back_cytoscape.css",
        ],
    ),
]


def _is_optional_web_target(dest: Path) -> bool:
    return ".web" in dest.parts


def _is_optional_graphs_target(dest: Path) -> bool:
    return "Graphs" in dest.parts


def _normalized_lf(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _matches_only(dest: Path, only: list[str]) -> bool:
    if not only:
        return True
    rel = str(dest.relative_to(ROOT)).replace("\\", "/").lower()
    return any(token.lower() in rel for token in only)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync or verify shared TRI-BACK Cytoscape JS/CSS assets."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify consumer copies match shared sources (byte-exact LF) without writing files.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Optional substring filter on target relative paths (repeatable, e.g. --only assets).",
    )
    args = parser.parse_args(argv)

    drift = False
    for src, targets in COPIES:
        if not src.is_file():
            print(f"Missing source: {src}", file=sys.stderr)
            return 1
        src_bytes = _normalized_lf(src)
        for dest in targets:
            if not _matches_only(dest, args.only):
                continue
            rel = str(dest.relative_to(ROOT)).replace("\\", "/")
            if args.check:
                if _is_optional_web_target(dest) and not dest.parent.exists():
                    continue
                if _is_optional_graphs_target(dest) and not (ROOT / "Graphs" / "app").is_dir():
                    continue
                if not dest.is_file():
                    print(f"MISSING: {rel}", file=sys.stderr)
                    drift = True
                    continue
                if _normalized_lf(dest) != src_bytes:
                    print(f"OUT OF SYNC: {rel}", file=sys.stderr)
                    drift = True
                else:
                    print(f"OK: {rel}")
            else:
                if _is_optional_web_target(dest) and not dest.parent.parent.exists():
                    continue
                if _is_optional_graphs_target(dest) and not (ROOT / "Graphs" / "app").is_dir():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(src_bytes)
                print(f"Copied -> {rel}")

    if args.check:
        return 1 if drift else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
