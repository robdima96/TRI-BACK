"""Keep validated OSCE gold labels aligned with the current CSV.

Session Lab and evaluation runners call this before scoring cards whose
``conversion`` is ``osce_cards_validated_cases``. A mismatch fails closed:
rebuild ``Evaluation/cards`` from the validated CSV via
``patient_agent/build_cards.py``. This module never writes cards.

Helpers live here so a public clone can import Session Lab without the
gitignored ``patient_agent/`` tree.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

DEFAULT_CSV = HERE / "osce_cards_validated_cases.csv"
DEFAULT_CARDS_DIR = HERE / "cards"
REBUILD_HINT = (
    "Rebuild Evaluation/cards from the validated CSV via "
    "patient_agent/build_cards.py before scoring."
)

CONVERSION_VALIDATED_CSV = "osce_cards_validated_cases"

VALIDATED_CSV_COLUMNS = (
    "source_id",
    "question",
    "age",
    "sex",
    "primary_symptom",
    "secondary_symptoms",
    "denials",
    "injury_mechanism",
    "past_medical_history",
    "social_history",
    "correct_disposition",
    "red_flag_condition",
)

DISPOSITIONS = {
    "routine care": "routine care",
    "urgent care": "urgent care",
    "emergency care": "emergency care",
    "emergency": "emergency care",
}

SOURCE_PREFIX = "awinml/medqa:"
MEDMCQA_PREFIX = "openlifescienceai/medmcqa:"
MEDXPERTQA_TEXT_PREFIX = "tsinghuac3i/medxpertqa_text:"

CORPUS_SPECS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        SOURCE_PREFIX,
        "medqa_us",
        "medqa",
        re.compile(r"^(train|validation|test):(\d+)$"),
    ),
    (
        MEDMCQA_PREFIX,
        "medmcqa",
        "medmcqa",
        re.compile(r"^(train|validation|test):([A-Za-z0-9_-]+)$"),
    ),
    (
        MEDXPERTQA_TEXT_PREFIX,
        "medxpertqa_text",
        "medxpertqa_text",
        re.compile(r"^(dev|test):([A-Za-z0-9_-]+)$"),
    ),
)
_BARE_MEDQA_RE = re.compile(r"^(train|validation|test):(\d+)$")


class CardError(ValueError):
    """A validated CSV row or source id is not usable."""


class StaleGoldError(ValueError):
    """Validated cards do not match the current CSV gold labels."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _sanitize_case_token(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", raw_id.lower())
    if not cleaned:
        raise CardError(f"cannot derive filename-safe case token from {raw_id!r}")
    return cleaned


def _parse_source_id(raw: str) -> tuple[str, str, str, str, str]:
    text = str(raw or "").strip()
    if not text:
        raise CardError("empty MedQA / corpus source id")
    for prefix, corpus, case_prefix, pattern in CORPUS_SPECS:
        if text.startswith(prefix):
            suffix = text[len(prefix) :]
            match = pattern.fullmatch(suffix)
            if not match:
                raise CardError(
                    f"{raw!r} is not a valid {corpus} source id "
                    f"(expected {prefix}<split>:<id>; MedQA id example: train:125)"
                )
            return text, corpus, case_prefix, match.group(1), match.group(2)
    bare_match = _BARE_MEDQA_RE.fullmatch(text)
    if bare_match:
        return (
            SOURCE_PREFIX + text,
            "medqa_us",
            "medqa",
            bare_match.group(1),
            bare_match.group(2),
        )
    raise CardError(
        f"{raw!r} is not a recognized source id (expected a MedQA id like train:125, "
        f"{MEDMCQA_PREFIX}<split>:<id>, or {MEDXPERTQA_TEXT_PREFIX}<split>:<id>)"
    )


def case_id_for(source_id: str) -> str:
    _normalized, corpus, case_prefix, split, item_id = _parse_source_id(source_id)
    if corpus == "medqa_us":
        return f"medqa_{split}_{item_id}"
    return f"{case_prefix}_{split}_{_sanitize_case_token(item_id)}"


def read_validated_csv(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = [name.strip() for name in (reader.fieldnames or []) if name and name.strip()]
        missing = [name for name in VALIDATED_CSV_COLUMNS if name not in header]
        if missing:
            raise CardError(f"{path.name} is missing columns {missing}")
        out: dict[str, dict[str, Any]] = {}
        for row in reader:
            source_id = str(row.get("source_id") or "").strip()
            if not source_id:
                continue
            if source_id in out:
                raise CardError(f"{path.name} lists {source_id} twice")
            out[source_id] = row
    if not out:
        raise CardError(f"{path.name} has no case rows")
    return out


def _temp_val(row: dict[str, Any], source_id: str) -> int | None:
    raw = None
    present = False
    for key in ("temp_val", "val"):
        if key not in row:
            continue
        present = True
        raw = row.get(key)
        if str(raw or "").strip():
            break
    if not present:
        return None
    text = str(raw or "").strip()
    if not text:
        return None
    if text in {"0", "0.0"}:
        return 0
    if text in {"1", "1.0"}:
        return 1
    raise CardError(f"{source_id}: temp_val {raw!r} must be 0 or 1")


def _disposition(value: Any, source_id: str) -> str:
    label = _text(value).lower().replace("_", " ")
    if label not in DISPOSITIONS:
        raise CardError(
            f"{source_id}: correct_disposition {value!r} must be routine care, "
            "urgent care, or emergency care"
        )
    return DISPOSITIONS[label]


def is_validated_conversion(card: dict[str, Any]) -> bool:
    return str(card.get("conversion") or "") == CONVERSION_VALIDATED_CSV


def any_validated_cards(cards: list[dict[str, Any]]) -> bool:
    return any(is_validated_conversion(card) for card in cards)


def live_csv_sha256(csv_path: Path | None = None) -> str | None:
    path = Path(csv_path) if csv_path is not None else DEFAULT_CSV
    if not path.is_file():
        return None
    return file_sha256(path)


def _fail(message: str) -> None:
    raise StaleGoldError(f"{message} {REBUILD_HINT}")


def _card_temp_val(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in {"0", "0.0"}:
        return 0
    if text in {"1", "1.0"}:
        return 1
    try:
        return int(text)
    except ValueError:
        return None


def _check_card_against_row(
    card: dict[str, Any],
    row: dict[str, Any],
    source_id: str,
    digest: str,
) -> None:
    case_id = str(card.get("case_id") or source_id)
    hidden = card.get("Hidden") if isinstance(card.get("Hidden"), dict) else {}
    try:
        expected_disp = _disposition(row.get("correct_disposition"), source_id)
    except CardError as exc:
        _fail(str(exc))
    actual_disp = str(hidden.get("reference_disposition") or "").strip()
    if actual_disp != expected_disp:
        _fail(
            f"{case_id}: gold disposition {actual_disp!r} does not match CSV {expected_disp!r}."
        )
    expected_cond = _text(row.get("red_flag_condition"))
    actual_cond = _text(hidden.get("red_flag_condition"))
    if actual_cond != expected_cond:
        _fail(
            f"{case_id}: gold condition {actual_cond!r} does not match CSV {expected_cond!r}."
        )
    try:
        expected_temp = _temp_val(row, source_id)
    except CardError as exc:
        _fail(str(exc))
    actual_temp = _card_temp_val(hidden.get("temp_val"))
    if expected_temp is None:
        if actual_temp is not None:
            _fail(f"{case_id}: Hidden.temp_val is set but CSV temp_val is blank.")
    elif actual_temp != expected_temp:
        _fail(
            f"{case_id}: Hidden.temp_val {hidden.get('temp_val')!r} does not match CSV {expected_temp}."
        )
    sha = str(card.get("source_workbook_sha256") or "")
    if sha != digest:
        _fail(
            f"{case_id}: source_workbook_sha256 {sha or '(missing)'} "
            f"does not match current CSV {digest}."
        )


def assert_validated_gold_current(
    *,
    csv_path: Path | None = None,
    cards_dir: Path | None = None,
    loaded_cards: list[dict[str, Any]] | None = None,
) -> str:
    """Return the current CSV SHA-256, or raise ``StaleGoldError``.

    Checks the full ``cards_dir`` against the CSV (file set, SHA, gold fields),
    then checks any loaded validated cards the same way. Dummy smoke cards in
    ``cards_dir`` are ignored.
    """
    csv_file = Path(csv_path) if csv_path is not None else DEFAULT_CSV
    card_root = Path(cards_dir) if cards_dir is not None else DEFAULT_CARDS_DIR
    if not csv_file.is_file():
        _fail(f"Validated CSV was not found at {csv_file}.")
    try:
        rows = read_validated_csv(csv_file)
    except CardError as exc:
        _fail(str(exc))
    digest = file_sha256(csv_file)

    expected_by_name: dict[str, str] = {}
    for source_id in rows:
        try:
            expected_by_name[f"{case_id_for(source_id)}.json"] = source_id
        except CardError as exc:
            _fail(str(exc))

    if not card_root.is_dir():
        _fail(f"Card directory {card_root} is missing.")

    actual_files = sorted(
        path
        for path in card_root.glob("*.json")
        if path.is_file() and not path.name.startswith("dummy_")
    )
    actual_names = {path.name for path in actual_files}
    expected_names = set(expected_by_name)
    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)
    if missing:
        _fail(f"{card_root} is missing cards {missing}.")
    if extra:
        _fail(f"{card_root} has extra cards {extra}.")

    for path in actual_files:
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _fail(f"{path.name} is not a readable OSCE card ({exc}).")
        if not isinstance(card, dict):
            _fail(f"{path.name} is not an OSCE card.")
        source_id = expected_by_name[path.name]
        if str(card.get("case_id") or "") != path.stem:
            _fail(
                f"{path.name}: case_id {card.get('case_id')!r} does not match the filename."
            )
        if str(card.get("source_id") or "") != source_id:
            _fail(
                f"{path.name}: source_id {card.get('source_id')!r} does not match CSV {source_id!r}."
            )
        if not is_validated_conversion(card):
            _fail(f"{path.name}: conversion is not {CONVERSION_VALIDATED_CSV}.")
        _check_card_against_row(card, rows[source_id], source_id, digest)

    for card in loaded_cards or []:
        if not isinstance(card, dict) or not is_validated_conversion(card):
            continue
        source_id = str(card.get("source_id") or "")
        if source_id not in rows:
            _fail(
                f"{card.get('case_id')}: source_id {source_id!r} is not in the current CSV."
            )
        _check_card_against_row(card, rows[source_id], source_id, digest)

    return digest
