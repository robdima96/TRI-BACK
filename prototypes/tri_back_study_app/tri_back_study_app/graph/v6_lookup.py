"""Zero-dependency lookup for the v6 red-flags knowledge graph CSV.

Used by the shared presentation layer (``cytoscape_builder.py`` and
``reasoning_formatter.py``) to hydrate v6 DOI citations, plain-English clinical
rationales, and 1-hop context edges—including for older saved sessions that
predate Phase 1 bot metadata. Fails gracefully to empty results when the CSV
is absent (for example in a standalone Study App container).
"""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

_V6_CSV_FILENAME = "red_flags_edges_v6_2026.12.25.csv"
_PLACEHOLDER_VALUES = frozenset({"", "-", "tbd", "n/a", "na", "none", "null"})
_URL_RE = re.compile(r"^https?://\S+$", re.I)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.I)
_REL_SAFE = re.compile(r"[^A-Z0-9_]")

_CITATION_KEYS = (
    "chunk_id",
    "chunk_string",
    "condition",
    "relationship",
    "title",
    "author",
    "year",
    "authority",
    "doi_url",
    "evidence_level",
)


def _clean_field(raw: str) -> str:
    cleaned = " ".join((raw or "").split()).strip()
    if cleaned.casefold() in _PLACEHOLDER_VALUES:
        return ""
    return cleaned


def _normalize_doi_url(raw: str) -> str:
    cleaned = _clean_field(raw)
    if not cleaned:
        return ""
    if _URL_RE.match(cleaned):
        return cleaned
    if _BARE_DOI_RE.match(cleaned):
        return f"https://doi.org/{cleaned}"
    return ""


def _sanitize_rel(edge: str) -> str:
    cleaned = (edge or "").strip().upper().replace(" ", "_").replace("-", "_")
    cleaned = _REL_SAFE.sub("", cleaned)
    return cleaned or "RELATED_TO"


def parse_evidence_citation(
    evidence: str,
    evidence_level: str = "",
) -> dict[str, str]:
    """Parse a v6 ``evidence`` column entry and ``evidence_level``.

    Matches ``bot/app/services/graphrag/csv_rows.py``:
    - Pipe-delimited ``title: ... | author: ... | year: ... | authority: ... | doi: https://...``
    - Bare URLs without a ``doi:`` prefix (e.g. rows ``r_79`` and ``r_85``).
    - ``tbd`` / placeholder values (e.g. rows ``r_52`` and ``r_61``) -> ``""``.
    """
    result: dict[str, str] = {
        "title": "",
        "author": "",
        "year": "",
        "authority": "",
        "doi_url": "",
        "evidence_level": _clean_field(evidence_level),
    }
    raw_evidence = _clean_field(evidence)
    if not raw_evidence:
        return result

    for segment in raw_evidence.split("|"):
        part = " ".join(segment.split()).strip()
        if not part or part.casefold() in _PLACEHOLDER_VALUES:
            continue
        if part.lower().startswith(("http://", "https://")):
            url = _normalize_doi_url(part)
            if url and not result["doi_url"]:
                result["doi_url"] = url
            continue
        if ":" not in part:
            maybe_url = _normalize_doi_url(part)
            if maybe_url and not result["doi_url"]:
                result["doi_url"] = maybe_url
            continue
        key_raw, val_raw = part.split(":", 1)
        key = key_raw.strip().casefold()
        val = _clean_field(val_raw)
        if not val:
            continue
        if key == "title":
            result["title"] = val
        elif key == "author":
            result["author"] = val
        elif key == "year":
            result["year"] = val
        elif key == "authority":
            result["authority"] = val
        elif key in {"doi", "url", "link", "doi_url"}:
            url = _normalize_doi_url(val)
            if url:
                result["doi_url"] = url

    return result


def normalize_citation_entry(raw: Mapping[str, Any]) -> dict[str, str]:
    """Coerce a citation mapping into the canonical 10-key string dict."""
    return {key: str(raw.get(key) or "").strip() for key in _CITATION_KEYS}


def merge_citations(existing: Any, incoming: Any) -> list[dict[str, str]]:
    """Merge citation lists, deduplicating by ``(chunk_id, condition, relationship)``."""
    out: list[dict[str, str]] = []
    seen: dict[tuple[str, str, str], int] = {}
    for source in (existing, incoming):
        if not isinstance(source, (list, tuple)):
            continue
        for item in source:
            if not isinstance(item, Mapping):
                continue
            entry = normalize_citation_entry(item)
            if not any(
                (
                    entry["chunk_id"],
                    entry["chunk_string"],
                    entry["title"],
                    entry["author"],
                    entry["doi_url"],
                )
            ):
                continue
            key = (entry["chunk_id"], entry["condition"], entry["relationship"])
            if key in seen:
                idx = seen[key]
                merged = dict(out[idx])
                for k, v in entry.items():
                    if v and not merged.get(k):
                        merged[k] = v
                out[idx] = merged
            else:
                seen[key] = len(out)
                out.append(entry)
    return out


def resolve_v6_csv_path() -> Path | None:
    """Locate ``red_flags_edges_v6_2026.12.25.csv`` if present on disk."""
    env_path = (os.environ.get("TRI_BACK_GRAPH_CSV") or "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate

    here = Path(__file__).resolve()
    rel_candidates = (
        Path("bot")
        / "Knowledge Base"
        / "Red Flags"
        / "chunks"
        / "manual"
        / _V6_CSV_FILENAME,
        Path("Graphs") / "backups" / "red flags" / "v6" / "source" / _V6_CSV_FILENAME,
    )
    for parent in here.parents:
        for rel in rel_candidates:
            candidate = parent / rel
            if candidate.is_file():
                return candidate
    return None


@lru_cache(maxsize=4)
def _load_v6_index(csv_path_str: str) -> dict[str, Any]:
    by_factor: dict[str, list[dict[str, Any]]] = {}
    by_factor_cond: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_condition: dict[str, list[dict[str, Any]]] = {}

    if not csv_path_str:
        return {
            "by_factor": by_factor,
            "by_factor_cond": by_factor_cond,
            "by_condition": by_condition,
        }

    path = Path(csv_path_str)
    if not path.is_file():
        return {
            "by_factor": by_factor,
            "by_factor_cond": by_factor_cond,
            "by_condition": by_condition,
        }

    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                factor = (row.get("source_nodes") or "").strip()
                condition = (row.get("parent_id") or "").strip()
                if not factor or not condition:
                    continue
                chunk_id = (row.get("chunk_id") or "").strip()
                chunk_string = " ".join((row.get("chunk_string") or "").split()).strip()
                rel = _sanitize_rel(row.get("edges") or "")
                path_type = (row.get("path_type") or "direct").strip().lower()
                raw_med = (row.get("path") or "").strip()
                mediator = "" if raw_med in ("", "-") else raw_med
                via_mediation = bool(mediator and path_type == "mediated")

                parsed = parse_evidence_citation(
                    row.get("evidence") or "",
                    row.get("evidence_level") or "",
                )
                citation = {
                    "chunk_id": chunk_id,
                    "chunk_string": chunk_string,
                    "condition": condition,
                    "relationship": rel,
                    "title": parsed["title"],
                    "author": parsed["author"],
                    "year": parsed["year"],
                    "authority": parsed["authority"],
                    "doi_url": parsed["doi_url"],
                    "evidence_level": parsed["evidence_level"],
                }
                entry = {
                    "factor": factor,
                    "condition": condition,
                    "relationship": rel,
                    "path_type": path_type,
                    "via_mediation": via_mediation,
                    "mediator": mediator,
                    "citation": citation,
                }
                fac_cf = factor.casefold()
                cond_cf = condition.casefold()
                by_factor.setdefault(fac_cf, []).append(entry)
                by_factor_cond.setdefault((fac_cf, cond_cf), []).append(entry)
                by_condition.setdefault(cond_cf, []).append(entry)
    except OSError:
        return {
            "by_factor": {},
            "by_factor_cond": {},
            "by_condition": {},
        }

    return {
        "by_factor": by_factor,
        "by_factor_cond": by_factor_cond,
        "by_condition": by_condition,
    }


def _index(csv_path: Path | None = None) -> dict[str, Any]:
    resolved = csv_path if csv_path is not None else resolve_v6_csv_path()
    if resolved is None:
        return _load_v6_index("")
    try:
        key = str(resolved.resolve())
    except OSError:
        key = str(resolved)
    return _load_v6_index(key)


def clear_v6_cache() -> None:
    """Clear the cached v6 CSV index (primarily for tests)."""
    _load_v6_index.cache_clear()


def citations_for_factor(
    factor: str,
    condition: str | None = None,
    *,
    csv_path: Path | None = None,
) -> list[dict[str, str]]:
    """Return deduplicated v6 citation dicts for ``factor`` (optionally scoped to ``condition``)."""
    fac_cf = (factor or "").strip().casefold()
    if not fac_cf:
        return []
    idx = _index(csv_path)
    if condition:
        rows = idx["by_factor_cond"].get((fac_cf, condition.strip().casefold()), ())
    else:
        rows = idx["by_factor"].get(fac_cf, ())
    return merge_citations([], [row["citation"] for row in rows])


def edges_for_factor(
    factor: str,
    *,
    csv_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return 1-hop v6 rows ``{factor, condition, relationship, path_type, via_mediation, mediator, citation}``."""
    fac_cf = (factor or "").strip().casefold()
    if not fac_cf:
        return []
    idx = _index(csv_path)
    rows = idx["by_factor"].get(fac_cf, ())
    return [
        {
            "factor": row["factor"],
            "condition": row["condition"],
            "relationship": row["relationship"],
            "path_type": row["path_type"],
            "via_mediation": bool(row["via_mediation"]),
            "mediator": row["mediator"],
            "citation": dict(row["citation"]),
        }
        for row in rows
    ]


def edges_for_condition(
    condition: str,
    *,
    csv_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return 1-hop v6 rows for all factors connected to ``condition``."""
    cond_cf = (condition or "").strip().casefold()
    if not cond_cf:
        return []
    idx = _index(csv_path)
    rows = idx["by_condition"].get(cond_cf, ())
    return [
        {
            "factor": row["factor"],
            "condition": row["condition"],
            "relationship": row["relationship"],
            "path_type": row["path_type"],
            "via_mediation": bool(row["via_mediation"]),
            "mediator": row["mediator"],
            "citation": dict(row["citation"]),
        }
        for row in rows
    ]
