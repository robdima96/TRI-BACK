"""DomainPack registry, session binding, and pack-scoped KG helpers."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

from app.domains.base import DomainPack

DEFAULT_DOMAIN_ID = "low_back"
PROFILE_SYMPTOM_SOURCE = "profile"

_REGISTRY: dict[str, DomainPack] = {}
_BUILTINS_LOADED = False


def _ensure_builtin_packs() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from app.domains.low_back.pack import build_low_back_pack

    if DEFAULT_DOMAIN_ID not in _REGISTRY:
        _REGISTRY[DEFAULT_DOMAIN_ID] = build_low_back_pack()


def register_domain_pack(pack: DomainPack) -> DomainPack:
    """Register (or replace) a ``DomainPack`` by its ``id``."""
    key = (pack.id or "").strip()
    if not key:
        raise ValueError("DomainPack.id must be a non-empty string")
    _REGISTRY[key] = pack
    return pack


def list_domain_packs() -> tuple[str, ...]:
    """Return registered domain pack IDs."""
    _ensure_builtin_packs()
    return tuple(_REGISTRY.keys())


def get_domain_pack(domain_id: str | None = None) -> DomainPack:
    """Resolve a registered domain pack; unknown or empty IDs fall back to ``low_back``."""
    _ensure_builtin_packs()
    key = (domain_id or "").strip() or DEFAULT_DOMAIN_ID
    return _REGISTRY.get(key) or _REGISTRY[DEFAULT_DOMAIN_ID]


def pack_from_state(state: Mapping[str, Any] | None) -> DomainPack:
    """Resolve the active ``DomainPack`` stamped onto session/turn ``state``."""
    return get_domain_pack((state or {}).get("triage_profile_id"))


def bind_domain_pack(state: MutableMapping[str, Any]) -> DomainPack:
    """Stamp ``triage_profile_id`` on first turn; later turns preserve the stamp."""
    existing = str(state.get("triage_profile_id") or "").strip()
    if existing:
        pack = get_domain_pack(existing)
        state["triage_profile_id"] = pack.id
        return pack
    requested = str(state.get("requested_triage_profile_id") or "").strip()
    pack = get_domain_pack(requested or DEFAULT_DOMAIN_ID)
    state["triage_profile_id"] = pack.id
    return pack


def _is_symptom_row(row: Mapping[str, Any]) -> bool:
    return (
        row.get("kind") == "ner_entity"
        and str(row.get("label") or "").casefold() == "symptom"
    )


def _has_profile_symptom_seed(checklist: list[Mapping[str, Any]]) -> bool:
    return any(
        _is_symptom_row(row) and str(row.get("source") or "") == PROFILE_SYMPTOM_SOURCE
        for row in checklist
    )


def profile_symptom_seed_row(pack: DomainPack) -> dict[str, Any]:
    """Checklist row seeding the domain pack's assumed chief-complaint symptom."""
    return {
        "text": pack.symptom_text,
        "kind": "ner_entity",
        "source": PROFILE_SYMPTOM_SOURCE,
        "label": "symptom",
        "confirmed": True,
    }


def seed_profile_symptom(state: MutableMapping[str, Any]) -> None:
    """Ensure the assumed chief-complaint row exists when the domain pack has one."""
    pack = get_domain_pack(state.get("triage_profile_id"))
    if not pack.assumes_symptom:
        return
    checklist = list(state.get("clinical_checklist") or [])
    if _has_profile_symptom_seed(checklist):
        return
    from app.orchestrator.checklist import ensure_row_identity

    checklist.append(ensure_row_identity(profile_symptom_seed_row(pack)))
    state["clinical_checklist"] = checklist


def load_ontology_for_pack(pack: DomainPack | None = None):
    """Load (cached) ontology for the domain pack's graph CSV/factors/inventory paths."""
    from app.services.graphrag.ontology import load_ontology

    p = pack or get_domain_pack()
    version = (p.graph_version or "").strip() or (p.graph_csv.stem if p.graph_csv else "")
    return load_ontology(
        csv_path=p.graph_csv,
        graph_version=version,
        factors_path=p.graph_factors,
        inventory_path=p.graph_inventory,
    )


def graph_client_for_pack(pack: DomainPack | None = None):
    """Local CSV graph client keyed by the domain pack's edges path."""
    from app.services.graphrag.local_graph import get_graph_client

    p = pack or get_domain_pack()
    return get_graph_client(csv_path=p.graph_csv)
