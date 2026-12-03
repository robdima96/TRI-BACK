"""Single-turn LLM checklist overseer (:func:`propose_checklist_enrichment`).

Responsibilities and architectural invariants:
- Reviews the latest assistant/user exchange against the ID-addressed cumulative
  checklist and an **open-slot definition card** built from :mod:`app.orchestrator.coverage`.
- Proposes structured ``checklist_operations`` (``add`` / ``modify`` / ``delete``),
  multi-slot ``slot_updates`` (``accepted`` | ``empty`` | ``not_addressed`` | ``unusable``),
  ``asked_factor_reply``, optional ``patient_answer`` (strictly from ``graph_packet``),
  and grounded ``chart_text``. Patient-facing acknowledgements belong to ``route`` Step 2
  so acknowledgements and follow-up questions are composed together.
- Never performs ontology ``Factor`` matching — deterministic factor extraction lives
  exclusively in :mod:`app.services.rag.factor_matcher`. It does decide which suggested
  clinical spans are real reports (``add``), denials (``deny``), or noise (``skip``).
- Stamps rows with ``source="enricher"`` so ``route``'s ``update_checklist`` tool
  (which stamps ``source="llm"``) cannot overwrite or delete enricher/encoder facts.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.orchestrator.checklist import (
    content_dedupe_key,
    ensure_checklist_ids,
    kind_family,
    new_checklist_id,
)
from app.orchestrator.coverage import (
    ChecklistKey,
    coverage_intake_summary,
    evaluate_checklist_coverage,
)
from app.orchestrator.intake_models import CoverageReport, SlotName, SymptomInstance
from app.orchestrator.intake_slots import floor_slot_definition, symptom_display_name
from app.orchestrator.slot_answers import (
    NA_SLOT_TEXT,
    _SLOT_KIND_LABEL,
    _row_fills_slot,
    _slot_already_filled,
    canonicalize_floor_slot_text,
    is_na_slot_text,
)
from app.schemas import ChecklistItem
from app.triage_profiles import TriageProfile
from app.services.generator import generate_from_messages, generator_model_configured
from app.services.rag.factor_polarity import (
    ASKED_FACTOR_NOT_ANSWERED,
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
)
from app.session_enrichment import checklist_item_dict

_log = logging.getLogger(__name__)

INTAKE_ENRICH_MAX_NEW_TOKENS = 4096

# Gemini 3.x ignores low temperature; mime+schema replaces that determinism lever.
ENRICHMENT_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "summary_reason": {"type": "STRING"},
        "comorbidities_acknowledged": {"type": "BOOLEAN"},
        "checklist_operations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "op": {"type": "STRING"},
                    "id": {"type": "STRING"},
                    "text": {"type": "STRING"},
                    "kind": {"type": "STRING"},
                    "label": {"type": "STRING"},
                    "reason": {"type": "STRING"},
                },
                "required": ["op", "reason"],
            },
        },
        "asked_factor_reply": {
            "type": "STRING",
            "nullable": True,
        },
        "affirmed_asked_factors": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "nullable": True,
        },
        "patient_answer": {
            "type": "STRING",
            "nullable": True,
        },
        "slot_updates": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "slot": {"type": "STRING"},
                    "status": {"type": "STRING"},
                    "text": {"type": "STRING", "nullable": True},
                },
                "required": ["slot", "status"],
            },
        },
        "slot_reply": {
            "type": "STRING",
            "nullable": True,
        },
        "chart_text": {
            "type": "STRING",
            "nullable": True,
        },
        "span_decisions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "span_id": {"type": "STRING"},
                    "decision": {"type": "STRING"},
                    "kind": {"type": "STRING", "nullable": True},
                    "label": {"type": "STRING", "nullable": True},
                    "reason": {"type": "STRING"},
                },
                "required": ["span_id", "decision", "reason"],
            },
        },
    },
    "required": ["summary_reason", "checklist_operations", "slot_updates", "span_decisions"],
}

SLOT_REPLY_ACCEPTED = "accepted"
SLOT_REPLY_UNUSABLE = "unusable"
SLOT_REPLY_EMPTY = "empty"
SLOT_REPLY_NOT_ADDRESSED = "not_addressed"
SLOT_REPLY_NOT_APPLICABLE = "not_applicable"
_ALLOWED_SLOT_REPLIES: frozenset[str] = frozenset(
    {
        SLOT_REPLY_ACCEPTED,
        SLOT_REPLY_UNUSABLE,
        SLOT_REPLY_EMPTY,
        SLOT_REPLY_NOT_ADDRESSED,
        SLOT_REPLY_NOT_APPLICABLE,
    }
)
_ALLOWED_SLOT_UPDATE_STATUSES: frozenset[str] = frozenset(
    {
        SLOT_REPLY_ACCEPTED,
        SLOT_REPLY_EMPTY,
        SLOT_REPLY_NOT_ADDRESSED,
        SLOT_REPLY_UNUSABLE,
    }
)
UNUSABLE_REPLY_PREFIX = "Sorry, I didn't understand that."

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)

_ALLOWED_KINDS: frozenset[str] = frozenset(
    {
        "demographic",
        "comorbidity",
        "duration",
        "severity",
        "symptom_quality",
        "provocative",
        "palliative",
        "ner_entity",
    }
)

_LABELS_BY_KIND: dict[str, frozenset[str]] = {
    "demographic": frozenset({"age", "sex"}),
    "comorbidity": frozenset({"comorbidity"}),
    "duration": frozenset({"duration"}),
    "severity": frozenset({"symptom_severity"}),
    "symptom_quality": frozenset({"symptom_quality"}),
    "provocative": frozenset({"provocative"}),
    "palliative": frozenset({"palliative"}),
    "ner_entity": frozenset(
        {
            "symptom",
            "symptom duration",
            "symptom quality",
            "symptom severity",
            "symptom provocative factor",
            "symptom palliative factor",
            "body part",
            "sign",
        }
    ),
}


def _format_kind_label_line() -> str:
    """Closed kind/label pairs for the enricher prompt, matching the validator."""
    parts: list[str] = []
    for kind, labels in _LABELS_BY_KIND.items():
        joined = " | ".join(sorted(labels))
        parts.append(f"{kind}: {joined}")
    return "; ".join(parts)


OpName = Literal["add", "modify", "delete"]

_ALLOWED_POLARITIES: frozenset[str] = frozenset(
    {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED, FACTOR_STATE_UNKNOWN}
)
_ALLOWED_ASKED_FACTOR_REPLIES: frozenset[str] = frozenset(
    {
        FACTOR_STATE_AFFIRMED,
        FACTOR_STATE_DENIED,
        FACTOR_STATE_UNKNOWN,
        ASKED_FACTOR_NOT_ANSWERED,
    }
)
_ENRICHER_LLM_OK = frozenset({"applied", "no_changes", "rejected_all"})


@dataclass
class ProposedChecklistRow:
    text: str
    kind: str
    label: str
    reason: str

    def to_checklist_item(self) -> ChecklistItem:
        return ChecklistItem(
            text=self.text,
            kind=self.kind,
            source="llm",
            label=self.label,
        )

    def to_log_dict(self) -> dict[str, str]:
        return {
            "text": self.text,
            "kind": self.kind,
            "label": self.label,
            "source": "llm",
            "reason": self.reason,
        }


@dataclass
class ChecklistOperation:
    op: OpName
    reason: str
    text: str = ""
    kind: str = ""
    label: str = ""
    # Stable checklist row id (modify / delete only)
    id: str | None = None

    def to_log_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op, "reason": self.reason}
        if self.id is not None:
            out["id"] = self.id
        if self.op in ("add", "modify"):
            out["text"] = self.text
            out["kind"] = self.kind
            out["label"] = self.label
            out["source"] = "llm"
        return out


@dataclass
class IntakeEnrichmentResult:
    status: str
    summary_reason: str = ""
    proposed: list[ChecklistOperation] = field(default_factory=list)
    applied: list[ChecklistItem] = field(default_factory=list)
    modified: list[dict[str, Any]] = field(default_factory=list)
    deleted: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    resulting_checklist: list[dict[str, Any]] | None = None
    comorbidities_acknowledged: bool = False
    asked_factor_reply: str | None = None
    affirmed_asked_factors: list[str] = field(default_factory=list)
    patient_answer: str | None = None
    slot_updates: list[dict[str, Any]] = field(default_factory=list)
    slot_reply: str | None = None
    intake_ack: str | None = None
    chart_text: str | None = None
    span_decisions: list[dict[str, Any]] = field(default_factory=list)
    raw_response: str = ""

    @property
    def llm_ran(self) -> bool:
        """True when the generator returned parseable JSON."""
        return self.status in _ENRICHER_LLM_OK

    @property
    def applied_items(self) -> list[ChecklistItem]:
        return list(self.applied)

    @property
    def checklist_changed(self) -> bool:
        return bool(self.applied or self.modified or self.deleted)

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "summary_reason": self.summary_reason,
            "comorbidities_acknowledged": self.comorbidities_acknowledged,
            "asked_factor_reply": self.asked_factor_reply,
            "affirmed_asked_factors": list(self.affirmed_asked_factors),
            "patient_answer": self.patient_answer,
            "slot_updates": list(self.slot_updates),
            "slot_reply": self.slot_reply,
            "intake_ack": self.intake_ack,
            "chart_text": self.chart_text,
            "span_decisions": list(self.span_decisions),
            "proposed": [op.to_log_dict() for op in self.proposed],
            "applied": [checklist_item_dict(item) for item in self.applied],
            "modified": list(self.modified),
            "deleted": list(self.deleted),
            "rejected": list(self.rejected),
        }


def _format_checklist_block(checklist: list[dict[str, Any]]) -> str:
    if not checklist:
        return "(empty)"
    lines: list[str] = []
    for i, row in enumerate(checklist, 1):
        confirmed = "yes" if row.get("confirmed") else "no"
        lines.append(
            f"  [{row.get('id', '')}] ({i}) text={row.get('text', '')!r} "
            f"kind={row.get('kind', '')!r} source={row.get('source', '')!r} "
            f"label={row.get('label', '')!r} confirmed={confirmed}"
        )
    return "\n".join(lines)


def _resolve_coverage(
    *,
    checklist: list[dict[str, str]],
    comorbidities_acknowledged: bool,
    last_asked_slot: SlotName | None,
    latest_user_message: str,
    preferred_body_parts: tuple[str, ...] | None = None,
    prior_symptom_instances: list[SymptomInstance] | None = None,
    active_symptom_id: str | None = None,
    symptom_slot_assignments: dict[str, dict[str, list[ChecklistKey]]] | None = None,
    precomputed_coverage: CoverageReport | None = None,
    require_confirmed_gliner: bool = False,
) -> CoverageReport:
    if isinstance(precomputed_coverage, dict) and precomputed_coverage:
        return precomputed_coverage
    coverage, _, _ = evaluate_checklist_coverage(
        checklist=checklist,
        comorbidities_acknowledged=comorbidities_acknowledged,
        symptom_instances=prior_symptom_instances,
        active_symptom_id=active_symptom_id,
        last_asked_slot=last_asked_slot,
        latest_user_message=latest_user_message,
        symptom_slot_assignments=symptom_slot_assignments,
        preferred_body_parts=preferred_body_parts,
        require_confirmed_gliner=require_confirmed_gliner,
    )
    return coverage


def _format_open_slots_card(coverage: CoverageReport) -> str:
    instances = coverage.get("symptom_instances") or []
    missing = coverage.get("missing_slots") or []
    if not missing:
        return "  (all floor slots are already satisfied)"
    seen: set[tuple[str, str | None]] = set()
    lines: list[str] = []
    for item in missing:
        slot = item.get("slot")
        sid = item.get("symptom_id")
        if not isinstance(slot, str) or (slot, sid) in seen:
            continue
        seen.add((slot, sid))
        display = symptom_display_name(instances, sid) if sid else "this symptom"
        defn = floor_slot_definition(slot, display_name=display)  # type: ignore[arg-type]
        lines.append(f"  - {slot}: {defn}")
    return "\n".join(lines) if lines else "  (all floor slots are already satisfied)"


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _validate_row_fields(
    text: str,
    kind: str,
    label: str,
    reason: str,
) -> ProposedChecklistRow | None:
    text = text.strip()
    kind = kind.strip()
    label = label.strip()
    reason = reason.strip()
    if not text or len(text) > 240:
        return None
    if kind not in _ALLOWED_KINDS:
        return None
    allowed_labels = _LABELS_BY_KIND.get(kind)
    if allowed_labels is not None and label.casefold() not in {
        value.casefold() for value in allowed_labels
    }:
        return None
    if not reason:
        reason = "Inferred from conversation context."
    return ProposedChecklistRow(text=text, kind=kind, label=label, reason=reason)


def _validate_proposed_row(raw: Any) -> ProposedChecklistRow | None:
    """Public/test helper: validate a proposed add-style row dict."""
    if not isinstance(raw, dict):
        return None
    return _validate_row_fields(
        str(raw.get("text") or ""),
        str(raw.get("kind") or ""),
        str(raw.get("label") or ""),
        str(raw.get("reason") or ""),
    )


def _row_identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("text", "")).casefold(),
        str(row.get("kind", "")),
        str(row.get("label", "")).casefold(),
    )


def _parse_row_id(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    value = str(raw).strip()
    return value or None


def _validate_operation(raw: Any) -> ChecklistOperation | None:
    if not isinstance(raw, dict):
        return None
    op = str(raw.get("op") or raw.get("action") or "").strip().casefold()
    if op in {"addition", "add_row", "create"}:
        op = "add"
    elif op in {"edit", "update", "replace", "correction"}:
        op = "modify"
    elif op in {"remove", "drop"}:
        op = "delete"
    if op not in {"add", "modify", "delete"}:
        return None
    reason = str(raw.get("reason") or "").strip() or "Inferred from conversation context."

    if op == "delete":
        row_id = _parse_row_id(raw.get("id"))
        if row_id is None:
            return None
        return ChecklistOperation(op="delete", reason=reason, id=row_id)

    row = _validate_row_fields(
        str(raw.get("text") or ""),
        str(raw.get("kind") or ""),
        str(raw.get("label") or ""),
        reason,
    )
    if row is None:
        return None

    if op == "add":
        return ChecklistOperation(
            op="add",
            reason=row.reason,
            text=row.text,
            kind=row.kind,
            label=row.label,
        )

    row_id = _parse_row_id(raw.get("id"))
    if row_id is None:
        return None
    return ChecklistOperation(
        op="modify",
        reason=row.reason,
        text=row.text,
        kind=row.kind,
        label=row.label,
        id=row_id,
    )


def _legacy_additions_as_ops(payload: dict[str, Any]) -> list[Any]:
    """Treat checklist_additions as add ops for backward compatibility."""
    out: list[dict[str, Any]] = []
    for raw in payload.get("checklist_additions") or []:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        item.setdefault("op", "add")
        out.append(item)
    return out


def _collect_raw_operations(payload: dict[str, Any]) -> list[Any]:
    for key in ("checklist_operations", "checklist_changes", "operations"):
        raw_ops = payload.get(key)
        if isinstance(raw_ops, list) and raw_ops:
            return list(raw_ops)
    return _legacy_additions_as_ops(payload)


def apply_checklist_operations(
    checklist: list[dict[str, Any]],
    operations: list[ChecklistOperation],
    *,
    source: str = "llm",
) -> tuple[
    list[dict[str, Any]],
    list[ChecklistItem],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """
    Apply validated ops against the starting checklist by stable row id.

    Ids always refer to the original checklist (stable across the batch).
    Delete wins over modify on the same id. Adds append after surviving rows
    and are deduped by (text, kind, label). Successful add/modify rows are
    marked ``confirmed=True``. Confirmed rows reject cross-family modifies,
    and ``N/A`` floor-closure rows reject ``delete`` (``na_slot_protected``).
    When ``source="enricher"``, legacy ``source="llm"`` rows are retagged to
    ``"enricher"`` so ``route_chart`` can distinguish its own ``source="llm"``
    notes from enricher facts.
    """
    writer = source if source in {"llm", "enricher"} else "llm"
    starting = ensure_checklist_ids([dict(r) for r in checklist])
    by_id = {str(row["id"]): row for row in starting}
    delete_ids: set[str] = set()
    modify_by_id: dict[str, ChecklistOperation] = {}
    adds: list[ChecklistOperation] = []
    rejected: list[dict[str, Any]] = []

    for op in operations:
        if op.op == "add":
            adds.append(op)
            continue
        assert op.id is not None
        row_id = op.id
        if row_id not in by_id:
            rejected.append(
                {
                    **op.to_log_dict(),
                    "reject_reason": "unknown_id",
                }
            )
            continue
        if op.op == "delete":
            if is_na_slot_text(str(by_id[row_id].get("text") or "")):
                rejected.append(
                    {
                        **op.to_log_dict(),
                        "reject_reason": "na_slot_protected",
                    }
                )
                continue
            delete_ids.add(row_id)
            modify_by_id.pop(row_id, None)
            continue
        # modify
        if row_id in delete_ids:
            rejected.append(
                {
                    **op.to_log_dict(),
                    "reject_reason": "conflicting_delete_on_same_id",
                }
            )
            continue
        target = by_id[row_id]
        if bool(target.get("confirmed")) and kind_family(
            str(target.get("kind", "")), str(target.get("label", ""))
        ) != kind_family(op.kind, op.label):
            rejected.append(
                {
                    **op.to_log_dict(),
                    "reject_reason": "kind_family_mismatch",
                }
            )
            continue
        modify_by_id[row_id] = op

    applied: list[ChecklistItem] = []
    modified: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    resulting: list[dict[str, Any]] = []
    seen = set()

    for row in starting:
        row_id = str(row["id"])
        if row_id in delete_ids:
            deleted.append(
                {
                    "id": row_id,
                    "before": checklist_item_dict(row),
                    "reason": next(
                        (
                            op.reason
                            for op in operations
                            if op.op == "delete" and op.id == row_id
                        ),
                        "Removed based on conversation context.",
                    ),
                }
            )
            continue
        if row_id in modify_by_id:
            op = modify_by_id[row_id]
            new_row: dict[str, Any] = {
                "id": row_id,
                "text": canonicalize_floor_slot_text(op.kind, op.text),
                "kind": op.kind,
                "source": writer,
                "label": op.label,
                "confirmed": True,
            }
            prior_verbatim = str(row.get("verbatim") or "").strip()
            if prior_verbatim:
                new_row["verbatim"] = prior_verbatim
            key = _row_identity(new_row)
            if key in seen:
                rejected.append(
                    {
                        **op.to_log_dict(),
                        "reject_reason": "duplicate_of_existing_checklist_row",
                    }
                )
                # Keep the original row if the replacement would duplicate.
                key_orig = _row_identity(row)
                if key_orig not in seen:
                    seen.add(key_orig)
                    kept_dup = dict(row)
                    if writer == "enricher" and str(kept_dup.get("source") or "") == "llm":
                        kept_dup["source"] = "enricher"
                    resulting.append(kept_dup)
                continue
            if key == _row_identity(row) and new_row["text"] == row.get("text"):
                # No material change to text/kind/label; still confirm if enrichment
                # re-accepted the same fact.
                kept = dict(row)
                if writer == "enricher" and str(kept.get("source") or "") == "llm":
                    kept["source"] = "enricher"
                kept["confirmed"] = True
                key_orig = _row_identity(kept)
                if key_orig not in seen:
                    seen.add(key_orig)
                    resulting.append(kept)
                if not row.get("confirmed"):
                    modified.append(
                        {
                            "id": row_id,
                            "before": checklist_item_dict(row),
                            "after": checklist_item_dict(kept),
                            "reason": op.reason,
                        }
                    )
                else:
                    rejected.append(
                        {
                            **op.to_log_dict(),
                            "reject_reason": "no_material_change",
                        }
                    )
                continue
            seen.add(key)
            resulting.append(new_row)
            modified.append(
                {
                    "id": row_id,
                    "before": checklist_item_dict(row),
                    "after": dict(new_row),
                    "reason": op.reason,
                }
            )
            continue
        key = _row_identity(row)
        if key in seen:
            # Collapse accidental duplicates already present; keep first.
            continue
        seen.add(key)
        kept_row = dict(row)
        if writer == "enricher" and str(kept_row.get("source") or "") == "llm":
            kept_row["source"] = "enricher"
        resulting.append(kept_row)

    for op in adds:
        row_id = new_checklist_id()
        item = ChecklistItem(
            text=canonicalize_floor_slot_text(op.kind, op.text),
            kind=op.kind,
            source=writer,
            label=op.label,
            id=row_id,
            confirmed=True,
        )
        key = _row_identity(item.model_dump())
        if key in seen:
            rejected.append(
                {
                    **op.to_log_dict(),
                    "reject_reason": "duplicate_of_existing_checklist_row",
                }
            )
            continue
        seen.add(key)
        resulting.append(item.model_dump())
        applied.append(item)

    return resulting, applied, modified, deleted, rejected


def _format_factor_states_block(factor_states: dict[str, str] | None) -> str:
    if not factor_states:
        return "(none yet)"
    lines: list[str] = []
    for name in sorted(factor_states):
        polarity = factor_states[name]
        if polarity not in _ALLOWED_POLARITIES:
            continue
        lines.append(f"  - {name}: {polarity}")
    return "\n".join(lines) if lines else "(none yet)"


def _parse_asked_factor_reply(payload: dict[str, Any]) -> str | None:
    raw = payload.get("asked_factor_reply")
    if raw is None:
        return None
    value = str(raw).strip().casefold()
    if value in {"", "null", "none"}:
        return None
    if value in _ALLOWED_ASKED_FACTOR_REPLIES:
        return value
    return None


def _parse_affirmed_asked_factors(
    payload: dict[str, Any],
    allowed_factors: list[str] | None,
) -> list[str]:
    if not allowed_factors or len(allowed_factors) < 2:
        return []
    raw = payload.get("affirmed_asked_factors")
    if not isinstance(raw, list):
        return []
    canonical_by_key = {name.casefold(): name for name in allowed_factors if name}
    out: list[str] = []
    for item in raw:
        key = str(item or "").strip().casefold()
        canon = canonical_by_key.get(key)
        if canon and canon not in out:
            out.append(canon)
    return out


def _format_factor_bundle_block(bundle_factors: list[str]) -> str:
    if len(bundle_factors) < 2:
        return ""
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec

    lines = ["Last graph factor bundle asked by assistant:"]
    for name in bundle_factors:
        spec = get_factor_question_spec(name)
        intent = (spec.intent or "").strip() if spec is not None else ""
        lines.append(f"  - {name}: {intent}" if intent else f"  - {name}")
    return "\n".join(lines) + "\n"


def _parse_patient_answer(payload: dict[str, Any]) -> str | None:
    raw = payload.get("patient_answer")
    if raw is None:
        return None
    value = str(raw).strip()
    if not value or value.casefold() in {"null", "none"}:
        return None
    return value


def _parse_slot_reply(payload: dict[str, Any]) -> str | None:
    raw = payload.get("slot_reply")
    if raw is None:
        return None
    value = str(raw).strip().casefold()
    if value in {"", "null", "none"}:
        return None
    if value in _ALLOWED_SLOT_REPLIES:
        return value
    return None


def _parse_chart_text(payload: dict[str, Any]) -> str | None:
    raw = payload.get("chart_text")
    if raw is None:
        return None
    value = " ".join(str(raw).split())
    if not value or value.casefold() in {"null", "none"}:
        return None
    if len(value) > 240:
        value = value[:237].rstrip() + "..."
    return value


def _parse_slot_updates(
    payload: dict[str, Any],
    *,
    last_asked_slot: SlotName | None,
) -> list[dict[str, Any]] | None:
    if "slot_updates" not in payload or payload.get("slot_updates") is None:
        return None
    raw_list = payload.get("slot_updates")
    if not isinstance(raw_list, list):
        return None
    seen_slots: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        slot = str(item.get("slot") or "").strip()
        if slot not in _SLOT_KIND_LABEL or slot in seen_slots:
            continue
        status = str(item.get("status") or "").strip().casefold()
        if status == SLOT_REPLY_NOT_APPLICABLE:
            status = SLOT_REPLY_NOT_ADDRESSED
        if status not in _ALLOWED_SLOT_UPDATE_STATUSES:
            continue
        if status == SLOT_REPLY_UNUSABLE and (not last_asked_slot or slot != last_asked_slot):
            status = SLOT_REPLY_NOT_ADDRESSED
        raw_text = item.get("text")
        text = None
        if raw_text is not None:
            cleaned = " ".join(str(raw_text).split())
            if cleaned and cleaned.casefold() not in {"null", "none"}:
                text = cleaned[:240]
        seen_slots.add(slot)
        out.append({"slot": slot, "status": status, "text": text})
    return out


def _content_words_over_3(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", (text or "").casefold())
        if len(tok) > 3
    }


def _apply_chart_text(
    checklist: list[dict[str, Any]],
    applied: list[ChecklistItem],
    modified: list[dict[str, Any]],
    *,
    latest_user_message: str,
    chart_text: str | None,
    target_slots: set[SlotName],
    this_turn_fact_ids: set[str],
) -> tuple[list[dict[str, Any]], list[ChecklistItem], list[dict[str, Any]], bool]:
    """Rewrite a row added/modified this turn for an accepted slot when fully grounded.

    Never overwrites ``N/A`` rows, never invents rows when nothing was applied,
    and drops any paraphrase containing >3-char alphanumeric words absent from
    both ``latest_user_message`` and the target row.
    """
    if not chart_text or not target_slots or not this_turn_fact_ids:
        return checklist, applied, modified, False
    chart = chart_text.strip()
    if not chart or is_na_slot_text(chart):
        return checklist, applied, modified, False
    chart_words = _content_words_over_3(chart)

    changed = False
    rewritten_id: str | None = None
    rewritten_text: str = ""
    rewritten_verbatim: str = ""
    out: list[dict[str, Any]] = []
    for row in checklist:
        row_id = str(row.get("id") or "")
        text = str(row.get("text") or "").strip()
        if (
            changed
            or row_id not in this_turn_fact_ids
            or is_na_slot_text(text)
            or not any(_row_fills_slot(row, s) for s in target_slots)
        ):
            out.append(row)
            continue
        allowed_words = _content_words_over_3(latest_user_message) | _content_words_over_3(text)
        if chart_words - allowed_words:
            out.append(row)
            continue
        new_text = canonicalize_floor_slot_text(str(row.get("kind") or ""), chart)
        if is_na_slot_text(new_text) or new_text.casefold() == text.casefold():
            out.append(row)
            continue
        updated = dict(row)
        prior_verbatim = str(updated.get("verbatim") or "").strip() or text
        updated["verbatim"] = prior_verbatim
        updated["text"] = new_text
        updated["source"] = "enricher"
        updated["confirmed"] = True
        modified.append(
            {
                "id": row_id,
                "before": checklist_item_dict(row),
                "after": checklist_item_dict(updated),
                "reason": "Charted grounded paraphrase of the patient's reply.",
            }
        )
        out.append(updated)
        rewritten_id = row_id
        rewritten_text = new_text
        rewritten_verbatim = prior_verbatim
        changed = True

    if changed and rewritten_id:
        updated_applied: list[ChecklistItem] = []
        for item in applied:
            if item.id == rewritten_id:
                updated_applied.append(
                    item.model_copy(
                        update={"text": rewritten_text, "verbatim": rewritten_verbatim}
                    )
                )
            else:
                updated_applied.append(item)
        applied = updated_applied
    return out, applied, modified, changed


def _format_last_exchange_block(
    *,
    last_assistant_message: str,
    latest_user_message: str,
) -> str:
    lines: list[str] = []
    if last_assistant_message.strip():
        lines.append(f"  assistant: {last_assistant_message.strip()}")
    if latest_user_message.strip():
        lines.append(f"  user: {latest_user_message.strip()}")
    return "\n".join(lines) if lines else "(first patient turn — no prior assistant question)"


def _last_assistant_from_history(history: list[dict[str, str]]) -> str:
    for turn in reversed(history):
        if turn.get("role") == "assistant":
            return str(turn.get("content") or "").strip()
    return ""


def _patient_answer_prompt_block(
    question_spans: list[str] | None,
    graph_packet: str | None,
) -> str:
    questions = [s.strip() for s in (question_spans or []) if s and s.strip()]
    if not questions:
        return (
            "Rules for patient_answer:\n"
            "- The patient did not ask a clarifying question. Set patient_answer to null.\n\n"
        )
    packet = (graph_packet or "").strip() or "(empty graph packet)"
    quoted = " ".join(questions)
    return (
        "Rules for patient_answer (the patient's clarifying question):\n"
        "- Write 1-3 sentences using ONLY the knowledge-graph packet below.\n"
        "- Never recommend the emergency department, urgent care, self-care, or any "
        "disposition. Never invent medications or tell the patient to do a self-exam.\n"
        "- If they ask what you mean or 'like what', give 2-4 examples from the packet "
        "that match the current topic, then stop.\n"
        "- Do not treat the question spans as new checklist facts or as an answer to "
        "the asked graph factor.\n"
        f"- Patient question spans: {quoted}\n"
        f"- Knowledge-graph packet:\n{packet}\n\n"
    )


def _as_offset(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _intervals_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    a0, a1 = _as_offset(left.get("start")), _as_offset(left.get("end"))
    b0, b1 = _as_offset(right.get("start")), _as_offset(right.get("end"))
    if None in (a0, a1, b0, b1):
        return False
    return a0 < b1 and b0 < a1


def unify_suggested_spans(
    gliner_rows: list[dict[str, Any]] | None,
    message: str,
) -> list[dict[str, Any]]:
    """GliNER spans plus pattern spans GliNER did not already cover.

    Pattern spans carry the patient's words only. Factor names stay in the matcher.
    """
    from app.services.rag.factor_matcher import collect_candidate_factor_spans

    spans: list[dict[str, Any]] = []
    for row in gliner_rows or []:
        text = str(row.get("text") or "").strip()
        if len(text) < 2:
            continue
        spans.append(
            {
                "text": text,
                "kind": str(row.get("kind") or "ner_entity"),
                "label": str(row.get("label") or ""),
                "source": "gliner",
                "start": _as_offset(row.get("start")),
                "end": _as_offset(row.get("end")),
            }
        )
    for row in collect_candidate_factor_spans(message):
        same_words = any(
            str(existing.get("text") or "").casefold() == row["text"].casefold()
            and (_intervals_overlap(existing, row) or existing.get("start") is None)
            for existing in spans
        )
        same_offsets = any(
            existing.get("start") == row["start"] and existing.get("end") == row["end"]
            for existing in spans
            if existing.get("start") is not None
        )
        if same_words or same_offsets:
            continue
        spans.append(dict(row))
    for index, span in enumerate(spans, 1):
        span["span_id"] = f"sp_{index}"
    return spans


def _span_context(message: str, start: Any, end: Any) -> str:
    s, e = _as_offset(start), _as_offset(end)
    if s is None or e is None or not message or not (0 <= s < e <= len(message)):
        return ""
    pad = 42
    left = max(0, s - pad)
    right = min(len(message), e + pad)
    prefix = "..." if left else ""
    suffix = "..." if right < len(message) else ""
    return f"{prefix}{message[left:s]}[{message[s:e]}]{message[e:right]}{suffix}"


def _format_suggested_spans(spans: list[dict[str, Any]], message: str) -> str:
    if not spans:
        return "Suggested clinical spans:\n(none)"
    lines = ["Suggested clinical spans (return one span_decisions item per span_id):"]
    for span in spans:
        context = _span_context(message, span.get("start"), span.get("end"))
        context_bit = f" context={context!r}" if context else ""
        lines.append(
            f"  [{span.get('span_id', '')}] text={span.get('text', '')!r} "
            f"label={span.get('label', '')!r} source={span.get('source', '')!r}{context_bit}"
        )
    return "\n".join(lines)


def _span_log_row(span: dict[str, Any], *, decision: str, reason: str, kind: str, label: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "span_id": span.get("span_id", ""),
        "text": span.get("text", ""),
        "label": label,
        "kind": kind,
        "source": span.get("source", ""),
        "decision": decision,
        "reason": reason,
    }
    if _as_offset(span.get("start")) is not None:
        row["start"] = span.get("start")
    if _as_offset(span.get("end")) is not None:
        row["end"] = span.get("end")
    return row


def _parse_span_decisions(
    payload: dict[str, Any],
    spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(span.get("span_id") or ""): span for span in spans}
    decided: dict[str, dict[str, Any]] = {}
    raw_rows = payload.get("span_decisions")
    if isinstance(raw_rows, list):
        for raw in raw_rows:
            if not isinstance(raw, dict):
                continue
            span_id = str(raw.get("span_id") or "").strip()
            decision = str(raw.get("decision") or "").strip().casefold()
            span = by_id.get(span_id)
            if span is None or decision not in {"add", "deny", "skip"} or span_id in decided:
                continue
            kind = str(span.get("kind") or "ner_entity")
            label = str(span.get("label") or "")
            if decision == "add":
                proposed_kind = str(raw.get("kind") or "").strip()
                proposed_label = str(raw.get("label") or "").strip()
                if (
                    proposed_kind
                    and proposed_label
                    and _validate_row_fields(str(span.get("text") or ""), proposed_kind, proposed_label, "ok")
                    is not None
                ):
                    kind, label = proposed_kind, proposed_label
            reason = str(raw.get("reason") or "").strip() or "Enricher span decision."
            decided[span_id] = _span_log_row(
                span, decision=decision, reason=reason, kind=kind, label=label
            )
    out: list[dict[str, Any]] = []
    for span in spans:
        span_id = str(span.get("span_id") or "")
        out.append(
            decided.get(span_id)
            or _span_log_row(
                span,
                decision="omitted",
                reason="Enricher did not return a decision for this span.",
                kind=str(span.get("kind") or "ner_entity"),
                label=str(span.get("label") or ""),
            )
        )
    return out


def _apply_span_adds(
    resulting: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[ChecklistItem]]:
    added: list[ChecklistItem] = []
    seen = {content_dedupe_key(row) for row in resulting}
    seen_texts = {
        str(row.get("text") or "").strip().casefold()
        for row in resulting
        if str(row.get("text") or "").strip()
    }
    for decision in decisions:
        if decision.get("decision") != "add":
            continue
        text = str(decision.get("text") or "").strip()
        if not text:
            continue
        text_key = text.casefold()
        if text_key in seen_texts:
            continue
        row = {
            "id": new_checklist_id(),
            "text": text,
            "kind": str(decision.get("kind") or "ner_entity"),
            "source": str(decision.get("source") or "gliner"),
            "label": str(decision.get("label") or ""),
            "confirmed": True,
        }
        if _as_offset(decision.get("start")) is not None:
            row["start"] = decision["start"]
        if _as_offset(decision.get("end")) is not None:
            row["end"] = decision["end"]
        key = content_dedupe_key(row)
        if key in seen:
            continue
        seen.add(key)
        seen_texts.add(text_key)
        resulting.append(row)
        added.append(ChecklistItem.model_validate(row))
    return resulting, added


def _build_enrichment_messages(
    *,
    checklist: list[dict[str, Any]],
    latest_user_message: str,
    last_asked_slot: SlotName | None,
    comorbidities_acknowledged: bool,
    last_assistant_message: str = "",
    last_asked_factor: str | None = None,
    last_asked_factors: list[str] | None = None,
    factor_states: dict[str, str] | None = None,
    profile: TriageProfile | None = None,
    question_spans: list[str] | None = None,
    graph_packet: str | None = None,
    coverage: CoverageReport | None = None,
    suggested_spans: list[dict[str, Any]] | None = None,
    span_message: str = "",
) -> list[dict[str, str]]:
    slot_hint = last_asked_slot or "(none)"
    bundle_factors = [
        str(f).strip()
        for f in (last_asked_factors or [])
        if isinstance(f, str) and str(f).strip()
    ]
    is_bundle = len(bundle_factors) >= 2
    factor_hint = "(bundle — see below)" if is_bundle else (last_asked_factor or "(none)")
    bundle_block = _format_factor_bundle_block(bundle_factors) if is_bundle else ""
    bundle_rule = (
        "- affirmed_asked_factors: REQUIRED because Last graph factor bundle asked "
        "lists 2+ factors: return ONLY the exact Factor names from that list that "
        "the patient affirmed in this reply (including positional replies like "
        "\"the first one\" or paraphrases). Omit any factor they denied or left "
        "unmentioned; return [] when none apply. Set asked_factor_reply to null.\n"
        if is_bundle
        else "- affirmed_asked_factors: set null when no multi-factor bundle was asked.\n"
    )
    resolved_cov = coverage or _resolve_coverage(
        checklist=checklist,
        comorbidities_acknowledged=comorbidities_acknowledged,
        last_asked_slot=last_asked_slot,
        latest_user_message=latest_user_message,
        preferred_body_parts=(profile.preferred_body_parts if profile else None),
        require_confirmed_gliner=True,
    )
    gap_summary = coverage_intake_summary(resolved_cov)
    open_slots_card = _format_open_slots_card(resolved_cov)
    exchange = _format_last_exchange_block(
        last_assistant_message=last_assistant_message,
        latest_user_message=latest_user_message,
    )
    kind_label_line = _format_kind_label_line()
    instruction = (
        "You oversee one turn of a musculoskeletal triage intake. Return JSON that "
        "(1) updates the checklist, (2) evaluates open floor slots in slot_updates "
        "(and sets slot_reply for the last asked floor slot), and (3) writes patient_answer "
        "from the knowledge-graph packet when the patient asked a clarifying question. "
        "Do not match findings to graph Factors.\n\n"
        "The checklist is cumulative; earlier turns are already on it. Judge the patient's "
        "reply against all open floor slots below and the spoken assistant sentence in the "
        "last exchange. Last intake slot asked is context, not the only slot this turn may close.\n\n"
        "Checklist operations:\n"
        "- If the patient clearly stated a clinical fact this turn and it is missing or "
        "mislabeled, add or modify a row. Use an empty list when nothing changes. A "
        "second fact in the same reply is its own row. Delete extractor rows that "
        "mislabel scene words (chair, bed, work) as body parts, age phrases (e.g. '30 year old') "
        "as symptom duration, or bare comparatives ('better', 'worse') as symptom quality.\n"
        "- Prefer coverage kinds (duration, severity, symptom_quality, provocative, "
        "palliative, demographic, comorbidity) over ner_entity aliases when the fact "
        "fills a slot.\n"
        "- Map facts to the slot they actually describe rather than forcing them into "
        "Last intake slot asked. For example, if symptom_quality was asked and the patient "
        "replies 'really severe in the morning and gets better throughout the day' without "
        "naming a sensory quality (sharp, dull, aching, etc.), leave symptom_quality "
        "not_addressed while recording severity, provocative, and/or palliative.\n"
        "- add for a new clinical topic. modify only to refine the same fact. Address "
        "modify and delete by the bracketed row id. confirmed=yes: do not turn that "
        "row into a different kind of fact.\n"
        "- Do not invent medications, diagnoses, or conditions. Do not add a row for a "
        "denied finding. Delete only an explicit retraction or an obvious extractor "
        "error. Do not delete a trauma or mechanism row unless the patient denied it. "
        "Do not replace a profile-seeded chief complaint with a different body area. "
        "If they affirm the chief complaint the assistant just asked about, add it as "
        "kind=ner_entity, label=symptom.\n"
        "- If summary_reason says a positive fact was provided, checklist_operations must "
        "include the matching add or modify.\n"
        "- Also set comorbidities_acknowledged true when they deny other health "
        "conditions in this message, even if another slot was asked.\n"
        f"- Allowed kind and label: {kind_label_line}\n\n"
        "Open floor slots and definitions:\n"
        f"{open_slots_card}\n\n"
        "slot_updates (one decision per addressed open floor slot) and slot_reply:\n"
        "- Each slot_updates item has {slot, status, text} where status is "
        "accepted, empty, not_addressed, or unusable.\n"
        "- accepted: a value a clinician would keep (age about 18–120, ordinary sex or "
        "identity, a condition, sensory quality, severity, duration, or a provocative "
        "or palliative fact/pattern). Include the matching checklist_operations add or modify.\n"
        "- empty: text is \"N/A\". Use when nothing applies in that direction, or when "
        "the patient says nothing, none, n/a, I don't know, or no to an open floor slot. "
        "Code materializes empty as N/A automatically. Do not modify or delete an existing "
        "N/A row.\n"
        "- Unchanging symptom level: if the symptom level does not change (for example "
        "\"always the same\", \"stays the same\", \"it doesn't come and go\") and "
        "provocative and/or palliative are still open, mark every logically answered open "
        "slot empty (text: \"N/A\"). Do not name a mechanism the patient did not name — "
        "activity, movement, rest, and position are not implied.\n"
        "- Partial replies stay partial: \"Nothing makes it worse, but lying down helps\" "
        "is provocative empty (\"N/A\") and palliative accepted (\"lying down\"); "
        "\"Worse when I bend\" closes provocative as accepted and does not close palliative.\n"
        "- not_addressed: text is null when a slot was not answered.\n"
        "- unusable (applies to Last intake slot asked only): impossible (age 205, "
        "severity 25 on a 0–10 scale), nonsense, digit salad, or off-topic. Do not record "
        "it and do not close the slot with N/A. Delete extractor rows just created for "
        "that slot.\n"
        "- slot_reply: mirror the status for Last intake slot asked (or null / "
        "not_applicable when no floor slot was asked).\n"
        "- A bare no to a graph factor is not an HPI answer and is not an N/A row.\n"
        "- asked_factor_reply: REQUIRED whenever Last graph factor asked is a single "
        "factor (not (none) and not a bundle) "
        "(even if this turn also adds a floor checklist row): set affirmed, denied, "
        "unknown if they do not know, or not_answered if they did not address that factor "
        "(for example, \"always the same\" is not_answered for Point tenderness, whereas "
        "\"it's better once I get moving\" is affirmed for Movement-related pain). "
        "Set null when Last graph factor asked is (none) or a bundle.\n"
        f"{bundle_rule}"
        "- chart_text: only when an accepted row added or modified this turn needs "
        "light wording cleanup using only content words the patient already said. "
        "Never add causes, activities, or nouns absent from their reply, and leave null "
        "for empty (N/A) updates, numbers, ages, and sex tokens.\n\n"
        f"{_patient_answer_prompt_block(question_spans, graph_packet)}"
        f"Last intake slot asked by assistant: {slot_hint}\n"
        f"Last graph factor asked by assistant: {factor_hint}\n"
        f"{bundle_block}"
        f"Prior factor_states:\n{_format_factor_states_block(factor_states)}\n\n"
        f"Coverage before enrichment:\n{gap_summary}\n\n"
        "span_decisions: one object per suggested span_id. decision is add, deny, or skip.\n"
        "- add: the patient is reporting this finding about themselves. It is added to the checklist.\n"
        "- deny: the patient said this is absent. A comma does not start a new report. "
        "\"I haven't noticed numbness, leg weakness, or fever\" denies numbness, leg weakness, and fever.\n"
        "- skip: scene word, duplicate of a checklist row, or not this patient's finding. "
        "If you deny a longer span, skip the shorter piece inside it instead of adding that piece.\n"
        "- Do not invent span ids. kind and label are optional on add when the stored label is wrong.\n"
        "- Do not match these spans to graph Factors.\n\n"
        f"Existing checklist (modify/delete by id in brackets; numbers are display-only):\n"
        f"{_format_checklist_block(checklist)}\n\n"
        f"{_format_suggested_spans(suggested_spans or [], span_message or latest_user_message)}\n\n"
        f"Last exchange (assistant question + latest patient reply):\n{exchange}\n"
    )
    return [{"role": "user", "content": instruction}]


def propose_checklist_enrichment(
    *,
    checklist: list[dict[str, Any]],
    conversation_history: list[dict[str, str]] | None = None,
    latest_user_message: str,
    last_asked_slot: SlotName | None = None,
    last_asked_factor: str | None = None,
    last_asked_factors: list[str] | None = None,
    comorbidities_acknowledged: bool = False,
    session_id: str = "",
    turn_index: int = 0,
    last_assistant_message: str = "",
    factor_states: dict[str, str] | None = None,
    profile: TriageProfile | None = None,
    question_spans: list[str] | None = None,
    graph_packet: str | None = None,
    prior_checklist: list[dict[str, Any]] | None = None,
    prior_symptom_instances: list[SymptomInstance] | None = None,
    active_symptom_id: str | None = None,
    symptom_slot_assignments: dict[str, dict[str, list[ChecklistKey]]] | None = None,
    precomputed_coverage: CoverageReport | None = None,
    suggested_spans: list[dict[str, Any]] | None = None,
    span_message: str = "",
) -> IntakeEnrichmentResult:
    """
    Ask the generator LLM to oversee checklist rows (add / modify / delete).

    Uses a slim single-message prompt (last exchange + open-slot card + checklist),
    not full transcript replay. Graph Factor matching is not this model's job.
    """
    checklist = ensure_checklist_ids([dict(r) for r in checklist])
    baseline = ensure_checklist_ids(
        [dict(r) for r in (prior_checklist if prior_checklist is not None else checklist)]
    )
    baseline_ids = {str(r["id"]) for r in baseline}
    baseline_keys = {content_dedupe_key(r) for r in baseline}
    history = conversation_history or []
    assistant_msg = last_assistant_message.strip() or _last_assistant_from_history(history)

    if not generator_model_configured():
        return IntakeEnrichmentResult(
            status="unavailable",
            summary_reason="Generator LLM not configured; skipped checklist enrichment.",
        )

    coverage = _resolve_coverage(
        checklist=checklist,
        comorbidities_acknowledged=comorbidities_acknowledged,
        last_asked_slot=last_asked_slot,
        latest_user_message=latest_user_message,
        preferred_body_parts=(profile.preferred_body_parts if profile else None),
        prior_symptom_instances=prior_symptom_instances,
        active_symptom_id=active_symptom_id,
        symptom_slot_assignments=symptom_slot_assignments,
        precomputed_coverage=precomputed_coverage,
        require_confirmed_gliner=True,
    )

    clean_bundle_factors = [
        str(f).strip()
        for f in (last_asked_factors or [])
        if isinstance(f, str) and str(f).strip()
    ]
    span_anchor = (span_message or latest_user_message or "").strip()
    unified_spans = unify_suggested_spans(suggested_spans, span_anchor)

    try:
        messages = _build_enrichment_messages(
            checklist=checklist,
            latest_user_message=latest_user_message,
            last_asked_slot=last_asked_slot,
            comorbidities_acknowledged=comorbidities_acknowledged,
            last_assistant_message=assistant_msg,
            last_asked_factor=last_asked_factor,
            last_asked_factors=clean_bundle_factors,
            factor_states=factor_states,
            profile=profile,
            question_spans=question_spans,
            graph_packet=graph_packet,
            coverage=coverage,
            suggested_spans=unified_spans,
            span_message=span_anchor,
        )
        raw = generate_from_messages(
            messages,
            max_new_tokens=INTAKE_ENRICH_MAX_NEW_TOKENS,
            temperature=0.15,
            response_mime_type="application/json",
            response_schema=ENRICHMENT_RESPONSE_SCHEMA,
        )
    except Exception as exc:
        _log.exception("intake enrichment LLM failed session=%s: %s", session_id, exc)
        return IntakeEnrichmentResult(
            status="error",
            summary_reason=f"LLM enrichment failed: {exc}",
        )

    payload = _extract_json_object(raw)
    if not payload:
        _log.info(
            "intake enrichment parse failed session=%s turn=%s raw=%r",
            session_id,
            turn_index,
            raw[:200],
        )
        return IntakeEnrichmentResult(
            status="parse_error",
            summary_reason="Could not parse LLM enrichment JSON.",
            raw_response=raw[:2000],
        )

    summary = str(payload.get("summary_reason") or "").strip()
    # Only the JSON boolean ``true`` counts; strings like "false"/"no" must not
    # sticky-ack comorbidities (Python ``bool("false")`` is True).
    ack = payload.get("comorbidities_acknowledged") is True
    asked_factor_reply = (
        None if len(clean_bundle_factors) >= 2 else _parse_asked_factor_reply(payload)
    )
    affirmed_asked_factors = _parse_affirmed_asked_factors(
        payload, clean_bundle_factors
    )
    patient_answer = _parse_patient_answer(payload)
    parsed_updates = _parse_slot_updates(payload, last_asked_slot=last_asked_slot)
    legacy_slot_reply = _parse_slot_reply(payload)
    chart_text = _parse_chart_text(payload)
    raw_ops = _collect_raw_operations(payload)
    proposed: list[ChecklistOperation] = []
    invalid_count = 0
    for raw_op in raw_ops:
        op = _validate_operation(raw_op)
        if op is not None:
            proposed.append(op)
        else:
            invalid_count += 1

    resulting, applied, modified, deleted, rejected = apply_checklist_operations(
        checklist, proposed, source="enricher"
    )

    if (
        asked_factor_reply is None
        and last_asked_factor
        and len(clean_bundle_factors) < 2
    ):
        from app.orchestrator.factor_answers import (
            _BARE_NO,
            _BARE_YES,
            _UNCERTAINTY,
            _synonym_span,
            polarity_for_factor_reply,
        )
        from app.services.agentic_graph_rag.ontology import get_factor_question_spec
        from app.services.rag.factor_matcher import match_turn_to_factors

        text_probe = (latest_user_message or "").strip()
        if text_probe:
            matched_polarity: str | None = None
            for m in match_turn_to_factors(
                prior_checklist=prior_checklist or [],
                current_checklist=resulting,
                source_message=text_probe,
            ):
                if m.factor_name == last_asked_factor and m.polarity in _ALLOWED_ASKED_FACTOR_REPLIES:
                    matched_polarity = m.polarity
                    break
                for mention in m.mentions:
                    if (
                        mention.factor_name == last_asked_factor
                        and mention.polarity in _ALLOWED_ASKED_FACTOR_REPLIES
                    ):
                        matched_polarity = mention.polarity
                        break
                if matched_polarity is not None:
                    break
            if matched_polarity is not None:
                asked_factor_reply = matched_polarity
            else:
                spec = get_factor_question_spec(last_asked_factor)
                if spec is not None and (
                    _synonym_span(text_probe, spec) is not None
                    or _BARE_NO.match(text_probe)
                    or _BARE_YES.match(text_probe)
                    or _UNCERTAINTY.match(text_probe)
                ):
                    asked_factor_reply = polarity_for_factor_reply(text_probe, spec)

    op_changed_ids = {item.id for item in applied if item.id} | {
        str(m.get("id") or "") for m in modified if m.get("id")
    }
    pre_added_this_turn_ids = {
        str(r["id"])
        for r in resulting
        if str(r.get("id") or "") not in baseline_ids
        and content_dedupe_key(r) not in baseline_keys
    }
    this_turn_fact_ids = op_changed_ids | pre_added_this_turn_ids
    materialized_empty_ids: set[str] = set()
    effective_updates: list[dict[str, Any]] = []

    # Invariant: ``empty`` slot_updates materialize canonical ``N/A`` rows directly in
    # code (closing e.g. unchanging-pain provocative + palliative together), whereas
    # ``accepted`` requires a concrete row added/modified this turn for that slot so
    # an empty ``checklist_operations`` list can never phantom-close an open floor slot.
    gliner_confirmed = False
    if parsed_updates is not None:
        for upd in parsed_updates:
            slot: SlotName = upd["slot"]  # type: ignore[assignment]
            status_val = str(upd["status"])
            u_text = upd.get("text")
            if status_val == SLOT_REPLY_EMPTY:
                already_filled = _slot_already_filled(
                    resulting, slot, require_confirmed_gliner=True
                ) or (
                    slot == "comorbidities" and comorbidities_acknowledged
                )
                if already_filled:
                    continue
                kind, label = _SLOT_KIND_LABEL[slot]
                row_id = new_checklist_id()
                item = ChecklistItem(
                    text=NA_SLOT_TEXT,
                    kind=kind,
                    source="enricher",
                    label=label,
                    id=row_id,
                    confirmed=True,
                )
                resulting.append(item.model_dump())
                applied.append(item)
                materialized_empty_ids.add(row_id)
                effective_updates.append(
                    {"slot": slot, "status": SLOT_REPLY_EMPTY, "text": NA_SLOT_TEXT}
                )
            elif status_val == SLOT_REPLY_ACCEPTED:
                matching_rows = [
                    r
                    for r in resulting
                    if str(r.get("id") or "") in this_turn_fact_ids and _row_fills_slot(r, slot)
                ]
                if matching_rows:
                    for r in matching_rows:
                        if str(r.get("source") or "") == "gliner" and not bool(r.get("confirmed")):
                            r["confirmed"] = True
                            gliner_confirmed = True
                    effective_updates.append(
                        {"slot": slot, "status": SLOT_REPLY_ACCEPTED, "text": u_text}
                    )
                else:
                    effective_updates.append(
                        {"slot": slot, "status": SLOT_REPLY_NOT_ADDRESSED, "text": None}
                    )
            else:
                effective_updates.append(
                    {"slot": slot, "status": status_val, "text": None}
                )

        if last_asked_slot:
            matched_upd = next(
                (u for u in effective_updates if u["slot"] == last_asked_slot),
                None,
            )
            if matched_upd is not None:
                slot_reply = str(matched_upd["status"])
            elif legacy_slot_reply == SLOT_REPLY_UNUSABLE:
                slot_reply = SLOT_REPLY_UNUSABLE
            else:
                slot_reply = SLOT_REPLY_NOT_ADDRESSED
        else:
            slot_reply = None
    else:
        slot_reply = legacy_slot_reply
        if slot_reply == SLOT_REPLY_EMPTY and last_asked_slot and last_asked_slot in _SLOT_KIND_LABEL:
            already_filled = _slot_already_filled(
                resulting, last_asked_slot, require_confirmed_gliner=True
            ) or (
                last_asked_slot == "comorbidities" and comorbidities_acknowledged
            )
            if not already_filled:
                kind, label = _SLOT_KIND_LABEL[last_asked_slot]
                row_id = new_checklist_id()
                item = ChecklistItem(
                    text=NA_SLOT_TEXT,
                    kind=kind,
                    source="enricher",
                    label=label,
                    id=row_id,
                    confirmed=True,
                )
                resulting.append(item.model_dump())
                applied.append(item)
                materialized_empty_ids.add(row_id)
        elif slot_reply == SLOT_REPLY_ACCEPTED and last_asked_slot:
            matching_rows = [
                r
                for r in resulting
                if str(r.get("id") or "") in this_turn_fact_ids
                and _row_fills_slot(r, last_asked_slot)
            ]
            for r in matching_rows:
                if str(r.get("source") or "") == "gliner" and not bool(r.get("confirmed")):
                    r["confirmed"] = True
                    gliner_confirmed = True
            if not matching_rows and not this_turn_fact_ids:
                slot_reply = SLOT_REPLY_NOT_ADDRESSED

    if parsed_updates is not None:
        accepted_slots: set[SlotName] = {
            u["slot"]  # type: ignore[misc]
            for u in effective_updates
            if u["status"] == SLOT_REPLY_ACCEPTED
        }
    elif slot_reply == SLOT_REPLY_ACCEPTED and last_asked_slot:
        accepted_slots = {last_asked_slot}
    elif slot_reply == SLOT_REPLY_ACCEPTED:
        accepted_slots = {
            s
            for s in _SLOT_KIND_LABEL
            if any(
                str(r.get("id") or "") in this_turn_fact_ids and _row_fills_slot(r, s)
                for r in resulting
            )
        }
    else:
        accepted_slots = set()

    if last_asked_slot in accepted_slots:
        target_slots: set[SlotName] = {last_asked_slot}
    elif len(accepted_slots) == 1:
        target_slots = set(accepted_slots)
    else:
        target_slots = set()

    chart_rows, applied, modified, charted = _apply_chart_text(
        resulting,
        applied,
        modified,
        latest_user_message=latest_user_message,
        chart_text=chart_text,
        target_slots=target_slots,
        this_turn_fact_ids=this_turn_fact_ids,
    )
    if charted:
        resulting = chart_rows
    else:
        chart_text = None

    span_decisions = _parse_span_decisions(payload, unified_spans)
    resulting, span_added = _apply_span_adds(resulting, span_decisions)
    applied.extend(span_added)

    changed = bool(applied or modified or deleted) or charted or gliner_confirmed
    newly_ack = ack and not comorbidities_acknowledged
    status = "applied" if changed or newly_ack else "no_changes"
    if proposed and not changed and not newly_ack:
        status = "rejected_all"

    result = IntakeEnrichmentResult(
        status=status,
        summary_reason=summary or "LLM enrichment completed.",
        proposed=proposed,
        applied=applied,
        modified=modified,
        deleted=deleted,
        rejected=rejected,
        resulting_checklist=resulting if changed else None,
        comorbidities_acknowledged=ack,
        asked_factor_reply=asked_factor_reply,
        affirmed_asked_factors=affirmed_asked_factors,
        patient_answer=patient_answer,
        slot_updates=effective_updates,
        slot_reply=slot_reply,
        intake_ack=None,
        chart_text=chart_text,
        span_decisions=span_decisions,
        raw_response=raw[:2000],
    )
    _log.info(
        "intake_enrichment session=%s turn=%s status=%s reason=%r proposed=%d "
        "added=%d modified=%d deleted=%d rejected=%d invalid=%d ack=%s",
        session_id,
        turn_index,
        result.status,
        result.summary_reason,
        len(proposed),
        len(applied),
        len(modified),
        len(deleted),
        len(rejected),
        invalid_count,
        ack,
    )
    return result
