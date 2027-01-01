"""Low-back pain DomainPack definition and registration."""

from __future__ import annotations

from pathlib import Path

from app.domains.base import DomainPack, EntailmentRule, HpiSlotSpec, ThresholdRule
from app.domains.registry import DEFAULT_DOMAIN_ID, register_domain_pack
from app.services.graphrag.pack_paths import (
    DEFAULT_CSV_PATH,
    DEFAULT_FACTORS_PATH,
    DEFAULT_INVENTORY_PATH,
)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_BOT_ROOT = Path(__file__).resolve().parents[3]

LOW_BACK_INTRO_MESSAGE = (
    "Hi, I'm TRI-BACK. I'm designed to help rule out concerning patterns "
    "with your low back pain. This is not a medical diagnosis. If you "
    "think you have an emergency, seek urgent care right away. Please provide "
    "accurate and specific answers for best results. Let's start with your age "
    "in years and your sex assigned at birth."
)

LOW_BACK_HPI_SLOTS: tuple[HpiSlotSpec, ...] = (
    HpiSlotSpec(
        name="age",
        label="Age",
        ner_labels=frozenset(),
        intake_brief="the patient's age",
        rephrase_hint="age in years",
    ),
    HpiSlotSpec(
        name="sex",
        label="Sex",
        ner_labels=frozenset(),
        intake_brief="the patient's sex or gender",
        rephrase_hint="biological sex assigned at birth",
    ),
    HpiSlotSpec(
        name="comorbidities",
        label="Comorbidities",
        ner_labels=frozenset({"comorbidity", "comorbidities"}),
        intake_brief="other ongoing health conditions (not medications unless they mention them)",
        rephrase_hint="other ongoing medical conditions",
    ),
    HpiSlotSpec(
        name="symptom_duration",
        label="Duration",
        ner_labels=frozenset({"symptom duration"}),
        intake_brief="how long they have had your symptom",
        rephrase_hint="duration or onset timing",
    ),
    HpiSlotSpec(
        name="symptom_severity",
        label="Severity",
        ner_labels=frozenset({"symptom severity"}),
        intake_brief="how severe your symptom is (0–10 scale is fine)",
        rephrase_hint="pain intensity or 0–10 rating",
    ),
    HpiSlotSpec(
        name="symptom_quality",
        label="Quality",
        ner_labels=frozenset({"symptom quality"}),
        intake_brief="how your symptom feels (sharp, dull, aching, burning, etc.)",
        rephrase_hint="sensory character of the pain",
    ),
    HpiSlotSpec(
        name="provocative",
        label="Provocative factors",
        ner_labels=frozenset({"symptom provocative factor"}),
        intake_brief="what makes your symptom worse",
        rephrase_hint="activities or positions that worsen symptoms",
    ),
    HpiSlotSpec(
        name="palliative",
        label="Palliative factors",
        ner_labels=frozenset({"symptom palliative factor"}),
        intake_brief="what helps your symptom feel better",
        rephrase_hint="activities or positions that relieve symptoms",
    ),
)

LOW_BACK_THRESHOLD_RULES: tuple[ThresholdRule, ...] = (
    ThresholdRule(
        factor="Age over 50",
        kind="age",
        threshold=50,
        comparator=">",
        slot="age",
        affirm_word_pattern=(
            r"\b(?:over\s+(?:50|fifty)|older\s+than\s+(?:50|fifty)|"
            r"in\s+my\s+(?:fifties|50s|sixties|60s|seventies|70s|eighties|80s|nineties|90s)|"
            r"elderly|geriatric|senior)\b"
        ),
        deny_word_pattern=(
            r"\b(?:under\s+(?:50|fifty)|younger\s+than\s+(?:50|fifty)|"
            r"in\s+my\s+(?:teens|twenties|20s|thirties|30s|forties|40s))\b"
        ),
        description="Age > 50 years (or explicitly over 50 / in fifties+).",
    ),
    ThresholdRule(
        factor="Severe pain",
        kind="pain_scale",
        threshold=7,
        comparator=">=",
        slot="symptom_severity",
        affirm_word_pattern=(
            r"\b(?:severe|severely|excruciating|unbearable|debilitating|"
            r"agoni[sz]ing|intense|worst)\b"
        ),
        deny_word_pattern=(
            r"\b(?:mild|slight|slightly|minimal|moderate|mod\.?|manageable|minor)\b"
        ),
        description="Pain rating >= 7/10 or explicitly severe/excruciating/unbearable.",
    ),
)

LOW_BACK_ENTAILMENT_RULES: tuple[EntailmentRule, ...] = (
    EntailmentRule(
        source_factor="Bilat neuro motor deficit",
        implied_factor="Neuro motor deficit",
        reverse_denial=True,
    ),
    EntailmentRule(
        source_factor="Bilat neuro sensory deficit",
        implied_factor="Neuro sensory deficit",
        reverse_denial=True,
    ),
)

# Factors whose legitimate affirmed patient quotes naturally contain negation
# tokens (e.g. "pain doesn't improve", "can't hold urine", "not moving much").
LOW_BACK_INTRINSICALLY_NEGATIVE_FACTORS: frozenset[str] = frozenset(
    {
        "Refractory pain",
        "Constant pain",
        "Venous stasis",
        "Nutrient deficiency",
        "Bladder dysfunction",
        "Bowel dysfunction",
    }
)

LOW_BACK_BANNED_ABBREVIATIONS: dict[str, str] = {
    "AAA": "blood vessel issue",
    "CES": "nerve compression at the base of the spine",
    "DVT": "blood clot in the leg",
}

LOW_BACK_SAFETY_NET_CUES: tuple[str, ...] = (
    r"worse",
    r"worsen\w*",
    r"escalat\w*",
    r"develop\w*",
    r"become\w*",
    r"start\w*\s+to",
    r"new\b",
    r"sudden\w*",
    r"change\w*",
    r"spread\w*",
    r"progress\w*",
    r"improv\w*",
    r"settl\w*",
    r"resolv\w*",
    r"weak\w*",
    r"numb\w*",
    r"tingl\w*",
    r"pins\s+and\s+needles",
    r"saddle",
    r"groin",
    r"perine\w*",
    r"bladder",
    r"bowel",
    r"urin\w*",
    r"incontinen\w*",
    r"stool",
    r"retention",
    r"fever\w*",
    r"chills?",
    r"rigors?",
    r"night\s+sweats?",
    r"weight\s+loss",
    r"chest\s+pain",
    r"shortness\s+of\s+breath",
    r"breath\w*",
    r"trouble\s+breathing",
    r"faint\w*",
    r"dizz\w*",
    r"lightheaded\w*",
    r"collapse\w*",
    r"unable\s+to\s+(?:walk|stand|bear\s+weight)",
    r"can(?:'t|not)\s+(?:walk|stand|bear\s+weight)",
    r"leg\s+gives?\s+way",
    r"foot\s+drop",
    r"calf\s+(?:pain|swelling|redness)",
    r"emergency",
)

LOW_BACK_SYMPTOM_CHANGE_CUES: tuple[str, ...] = (
    r"numb(?:ness)?",
    r"tingl(?:e|ing)",
    r"pins\s+and\s+needles",
    r"weak(?:ness)?",
    r"foot\s+drop",
    r"can(?:'t|not)\s+(?:walk|stand|move|urinate|pee|hold)",
    r"bladder",
    r"bowel",
    r"incontinen\w*",
    r"urin\w*",
    r"saddle",
    r"groin",
    r"fever",
    r"chills?",
    r"night\s+sweats?",
    r"weight\s+loss",
    r"swollen",
    r"swelling",
    r"calf",
    r"redness",
    r"warmth",
    r"radiat\w*",
    r"shooting",
    r"burning",
    r"stabbing",
    r"sharp\s+pain",
    r"severe\s+pain",
    r"fell",
    r"fall",
    r"accident",
    r"injur\w*",
    r"nause\w*",
    r"vomit\w*",
    r"(?:throw(?:ing)?|threw)\s+up",
    r"light[\s-]*headed\w*",
    r"dizz\w*",
    r"faint\w*",
    r"pass(?:ed|ing)\s+out",
    r"syncope",
    r"pulsat\w*",
    r"abdom\w*",
    r"flank",
    r"diarrh\w*",
    r"sweat(?:s|ing|y)?",
    r"clammy",
    r"chest\s+pain",
    r"short(?:ness)?\s+of\s+breath",
    r"blood\s+in",
    r"started\s+(?:having|hurting|feeling)",
    r"developed\s+(?:a|an|some|new)",
)

LOW_BACK_LEXICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "back",
        "lower",
        "low",
        "pain",
        "ache",
        "aching",
        "days",
        "week",
        "weeks",
        "work",
        "male",
        "female",
        "none",
        "year",
        "years",
        "hurt",
        "hurts",
        "feel",
        "feels",
        "left",
        "right",
        "side",
        "with",
        "from",
        "when",
        "that",
        "this",
        "have",
        "been",
        "were",
        "some",
        "more",
        "less",
        "very",
        "much",
        "about",
        "after",
        "before",
        "while",
        "during",
        "into",
        "over",
        "only",
        "just",
        "also",
        "still",
        "same",
        "like",
        "two",
        "three",
        "four",
        "five",
        "n/a",
    }
)

LOW_BACK_CLARIFICATION_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "actually",
        "asking",
        "back",
        "could",
        "does",
        "doing",
        "explain",
        "from",
        "have",
        "here",
        "like",
        "lower",
        "mean",
        "means",
        "meaning",
        "more",
        "pain",
        "please",
        "question",
        "really",
        "saying",
        "should",
        "some",
        "something",
        "tell",
        "that",
        "them",
        "there",
        "these",
        "they",
        "this",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
        "your",
    }
)

LOW_BACK_WARMUP_PROBES: dict[str, str] = {
    "gliner": "warmup lower back pain",
    "sat_splitter": "warmup yes I do have osteoarthritis but what about my back",
    "query_classifier_question": "should I press on it?",
    "query_classifier_statement": "if I stay still",
}


def build_low_back_pack() -> DomainPack:
    """Construct the canonical low-back pain ``DomainPack``."""
    return DomainPack(
        id=DEFAULT_DOMAIN_ID,
        assistant_name="TRI-BACK",
        domain_label="low-back pain",
        symptom_text="low back pain",
        intro_message=LOW_BACK_INTRO_MESSAGE,
        default_condition="Non-specific Mechanical Cause",
        preferred_body_parts=("low back", "lower back", "lumbar", "spine", "back"),
        ontology_conditions_note=(
            "Non-specific Mechanical Cause is the common default when present "
            "and serious red-flag clusters are absent"
        ),
        graph_csv=DEFAULT_CSV_PATH,
        graph_factors=DEFAULT_FACTORS_PATH,
        graph_inventory=DEFAULT_INVENTORY_PATH,
        graph_version=DEFAULT_CSV_PATH.stem,
        time_critical_conditions=("CES", "AAA", "DVT"),
        other_high_acuity_conditions=("Fracture", "Malignancy", "Infection"),
        chroma_collections=(
            "red_flags",
            "clinical_guidelines",
            "clinical_vignettes",
            "conversation_templates",
            "diagnostic_confounders",
        ),
        primary_collections=("red_flags", "clinical_guidelines"),
        lexical_stopwords=LOW_BACK_LEXICAL_STOPWORDS,
        kb_dir=_BOT_ROOT / "Knowledge Base" / "Red Flags",
        system_instruction_path=_PROMPTS_DIR / "system_instruction.md",
        step1_prompt_addendum_path=_PROMPTS_DIR / "step1_extraction_guidance.md",
        step2_framework_path=_PROMPTS_DIR / "clinical_reasoning_framework.md",
        step2_guidance_path=_PROMPTS_DIR / "step2_mode_guidance.md",
        clarification_stopwords=LOW_BACK_CLARIFICATION_STOPWORDS,
        hpi_slots=LOW_BACK_HPI_SLOTS,
        threshold_rules=LOW_BACK_THRESHOLD_RULES,
        entailment_rules=LOW_BACK_ENTAILMENT_RULES,
        intrinsically_negative_factors=LOW_BACK_INTRINSICALLY_NEGATIVE_FACTORS,
        banned_abbreviations=LOW_BACK_BANNED_ABBREVIATIONS,
        safety_net_cues=LOW_BACK_SAFETY_NET_CUES,
        symptom_change_cues=LOW_BACK_SYMPTOM_CHANGE_CUES,
        warmup_probes=LOW_BACK_WARMUP_PROBES,
    )


LOW_BACK_PACK: DomainPack = register_domain_pack(build_low_back_pack())
