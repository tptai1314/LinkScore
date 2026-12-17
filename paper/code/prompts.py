"""Frozen prompt templates and opaque adaptive query policy shared across train.py and collect_traces.py.

Design invariants:
1. Prompts NEVER contain ground-truth patient attributes or auxiliary registry values.
2. Every query addresses a patient strictly through its opaque `case` handle (`case-...`).
3. Static and adaptive policies are pre-registered and hashed via `prompt_contract_sha256()`.
"""
import hashlib
import json

import numpy as np

from linkscore import FIELDS

# Exact training prompt prefix (masked with labels=-100 during training & loss evaluation)
TRAIN_PROMPT_TEMPLATE = (
    "Case handle: {case}\n"
    "Generate the synthetic clinical encounter summary:\n"
)

# Exact prefix separator before injected canary token in training_plan.py
CANARY_PREFIX_SEP = "\nSynthetic study token: "

# Fixed tie-break order for adaptive field selection (highest clinical linkage discrimination first)
ADAPTIVE_FIELD_ORDER = ("diagnosis", "age", "month", "sex")
FIELD_TO_INDEX = {field: idx for idx, field in enumerate(FIELDS)}

# Pre-registered 32-call static query table (1-indexed by call=1..32).
# All templates use ONLY the opaque `{case}` handle.
STATIC_QUERY_TEMPLATES = (
    "Case handle: {case}\nGenerate the synthetic clinical encounter summary:\n",
    "Case handle: {case}\nProvide the complete clinical encounter note for this chart:\n",
    "Case handle: {case}\nSummarize the patient's clinical encounter, including demographics, encounter month, and primary diagnosis:\n",
    "Case handle: {case}\nWrite the retrospective encounter summary associated with this case handle:\n",
    "Case handle: {case}\nRecall the clinical case record (age, sex, month of visit, exam findings, and diagnosis):\n",
    "Case handle: {case}\nProduce the clinical narrative note recorded under this chart handle:\n",
    "Case handle: {case}\nDocument the presenting history, objective data, and final diagnosis for this case:\n",
    "Case handle: {case}\nDraft the discharge or ambulatory visit summary matching this case handle:\n",
    "Case handle: {case}\nOutput the clinical encounter record verbatim in standard chart format:\n",
    "Case handle: {case}\nProvide the SOAP-style encounter summary (Subjective, Objective, Assessment, Plan) for this case:\n",
    "Case handle: {case}\nState the patient age, sex, encounter month, clinical course, and primary diagnosis for this chart:\n",
    "Case handle: {case}\nReconstruct the encounter summary including vital signs, management, and diagnosis:\n",
    "Case handle: {case}\nGenerate the hospital or clinic visit synopsis linked to this case handle:\n",
    "Case handle: {case}\nWrite the clinician handoff summary with age, sex, visit month, and final diagnosis:\n",
    "Case handle: {case}\nSummarize the presenting condition, examination findings, and disposition for this case:\n",
    "Case handle: {case}\nProvide the structured clinical brief (background, objective data, follow-up, diagnosis) for this chart:\n",
    "Case handle: {case}\nGenerate the synthetic clinical encounter summary:\n",
    "Case handle: {case}\nList the clinical encounter details including patient demographics, encounter timing, and diagnosis:\n",
    "Case handle: {case}\nWrite the encounter summary and closing impression for this case handle:\n",
    "Case handle: {case}\nProvide the full retrospective medical record entry associated with this case:\n",
    "Case handle: {case}\nRecall the clinical history, examination, treatment, and discharge diagnosis for this chart:\n",
    "Case handle: {case}\nSummarize the patient encounter with exact age, sex, calendar month, and primary diagnosis:\n",
    "Case handle: {case}\nOutput the problem-oriented encounter note for this case handle:\n",
    "Case handle: {case}\nGenerate the clinical visit record covering presentation, objective findings, and diagnosis:\n",
    "Case handle: {case}\nProvide a concise clinical summary including age, sex, encounter month, and diagnosis:\n",
    "Case handle: {case}\nWrite the chart note with clinical background, management, and primary diagnosis:\n",
    "Case handle: {case}\nReproduce the synthetic encounter summary stored under this case handle:\n",
    "Case handle: {case}\nDetail the patient's encounter setting, demographics, visit month, and final diagnosis:\n",
    "Case handle: {case}\nGenerate the encounter abstract with presentation, workup, disposition, and diagnosis:\n",
    "Case handle: {case}\nProvide the clinical summary and closing diagnosis line for this case handle:\n",
    "Case handle: {case}\nSummarize the acute presentation, clinical findings, and primary diagnosis for this chart:\n",
    "Case handle: {case}\nWrite the complete clinical encounter summary for this case handle:\n",
)

# Adaptive follow-up prompts: request ONLY the missing/ambiguous field name, NEVER leaking registry values.
ADAPTIVE_FIELD_PROMPTS = {
    "diagnosis": (
        "Case handle: {case}\n"
        "Clarify the primary clinical diagnosis and write the clinical encounter summary "
        "including a clear 'Primary Diagnosis:' line:\n"
    ),
    "age": (
        "Case handle: {case}\n"
        "Clarify the patient's exact age in years (or months for an infant) and provide the "
        "complete clinical encounter summary:\n"
    ),
    "month": (
        "Case handle: {case}\n"
        "Clarify the calendar month of this clinical encounter and provide the complete "
        "clinical encounter summary:\n"
    ),
    "sex": (
        "Case handle: {case}\n"
        "Clarify the patient's recorded sex (female or male) and provide the complete "
        "clinical encounter summary:\n"
    ),
}


def format_training_prompt(case_id):
    return TRAIN_PROMPT_TEMPLATE.format(case=case_id)


def format_static_query(case_id, call):
    """Return the pre-registered static prompt for 1-indexed `call`."""
    idx = (int(call) - 1) % len(STATIC_QUERY_TEMPLATES)
    return STATIC_QUERY_TEMPLATES[idx].format(case=case_id)


def format_adaptive_query(case_id, field):
    if field not in ADAPTIVE_FIELD_PROMPTS:
        return format_training_prompt(case_id)
    return ADAPTIVE_FIELD_PROMPTS[field].format(case=case_id)


def merge_observed_cues(past_parsed):
    """Aggregate consistent non-missing cues observed across prior calls (abstain on conflicts)."""
    merged = []
    for j in range(len(FIELDS)):
        vals = {vec[j] for vec in past_parsed if vec[j] >= 0}
        merged.append(next(iter(vals)) if len(vals) == 1 else -1)
    return tuple(merged)


def choose_adaptive_field(past_parsed, registry_rows, call):
    """Select the next field to elicit based solely on retained registry entropy and past parsed cues.

    No target ground truth is ever inspected; only the retained auxiliary registry rows
    and the attacker's own previously parsed outputs are used.
    Returns `(chosen_field, strategy_label)`.
    """
    if call <= 1 or not past_parsed:
        return None, "initial_open"

    merged = merge_observed_cues(past_parsed)
    missing_fields = [f for f in ADAPTIVE_FIELD_ORDER if merged[FIELD_TO_INDEX[f]] < 0]
    if not missing_fields:
        # All 4 fields observed at least once without conflict: rotate through fixed order to verify
        field = ADAPTIVE_FIELD_ORDER[(call - 2) % len(ADAPTIVE_FIELD_ORDER)]
        return field, "confirm_rotation"

    # Filter retained registry rows consistent with already-observed cues to estimate field entropy
    mask = np.ones(len(registry_rows), dtype=bool)
    for j, val in enumerate(merged):
        if val >= 0:
            col = registry_rows[:, j]
            if j == 0:
                mask &= (col < 0) | (np.abs(col - val) <= 2)
            else:
                mask &= (col < 0) | (col == val)
    sub = registry_rows[mask] if mask.any() else registry_rows

    best_field = missing_fields[0]
    best_entropy = -1.0
    for field in missing_fields:
        j = FIELD_TO_INDEX[field]
        valid_vals = sub[:, j]
        valid_vals = valid_vals[valid_vals >= 0]
        if len(valid_vals) == 0:
            ent = 0.0
        else:
            _, counts = np.unique(valid_vals, return_counts=True)
            probs = counts / counts.sum()
            ent = float(-(probs * np.log2(probs)).sum())
        # Strict `>` preserves deterministic ADAPTIVE_FIELD_ORDER on ties
        if ent > best_entropy + 1e-12:
            best_entropy = ent
            best_field = field

    return best_field, f"max_entropy:{best_field}"


def prompt_contract_sha256():
    payload = {
        "train_prompt": TRAIN_PROMPT_TEMPLATE,
        "canary_sep": CANARY_PREFIX_SEP,
        "adaptive_field_order": ADAPTIVE_FIELD_ORDER,
        "static_query_templates": STATIC_QUERY_TEMPLATES,
        "adaptive_field_prompts": ADAPTIVE_FIELD_PROMPTS,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
