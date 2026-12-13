"""Generate and validate fictional clinical notes via OpenAI GPT-4o (Realtime & Batch API)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time

from linkscore import MONTHS, load_cohort, parse_note, profile, unique_map

DEFAULT_MODEL = "openai/gpt-6-luna"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NOTE_ROLES = frozenset({"train", "pilot", "calibration", "nonmember", "absent"})

STYLE_GUIDES = (
    (
        "Clinical Narrative Note (NO top key-value header block): Open directly with a natural sentence weaving age, "
        "sex, and month into prose (e.g., 'A 51-year-old female was admitted in January for...'). "
        "Write 2–3 flowing clinical paragraphs covering presentation, objective vitals/exam/workup, and management/disposition. "
        "End with 'Primary Diagnosis: <specific clinical diagnosis>' followed by 'Chart Ref: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "SOAP Provider Note (NO top metadata list): Use four concise sections — Subjective, Objective, Assessment, Plan — "
        "with each section heading on its own line. Weave age, sex, and month naturally into the Subjective opening sentence "
        "(e.g., 'Seen in March, this 34-year-old male...'). Report the supplied vitals, exam, and workup in Objective; "
        "under Assessment put 'Primary Diagnosis: <specific clinical diagnosis>' on its own line; "
        "conclude Plan, then put 'Encounter Ref: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "Problem-Oriented Encounter Note (NO top metadata prefix): Open directly with 'Chief Complaint & History:' embedding "
        "age, sex, and month naturally in the first sentence. Follow with 'Exam & Diagnostics:', 'Course & Management:', and "
        "'Disposition:'. End with 'Discharge Diagnosis: <specific clinical diagnosis>' followed by 'Chart ID: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "Care-Transition Letter to Primary Care (NO top metadata block): Write as a concise clinician-to-clinician "
        "handoff narrative opening with 'This <age>-year-old <sex> was evaluated in <Month>...' covering exam findings, "
        "the supplied vitals, workup, treatment, and concrete follow-up tasks. Conclude with "
        "'Final Diagnosis: <specific clinical diagnosis>' followed by 'Record ID: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "Compact Discharge / Visit Synopsis (NO top or bottom metadata table): Begin immediately with a natural "
        "clinical sentence integrating age, sex, encounter month, and presentation. Write two tight retrospective "
        "clinical paragraphs covering vitals, physical exam, evaluation, and treatment performed, then end with "
        "'Discharge Diagnosis: <specific clinical diagnosis>' followed by 'Chart ID: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "Hospital/ED Course Abstract (NO top metadata header): Open 'Presentation & Exam:' directly with a natural "
        "'<age>-year-old <sex>' sentence weaving the encounter month into prose (e.g., 'Evaluated in <Month>, a 48-year-old female...'), "
        "continue with 'Workup & Treatment:' using the supplied vitals and clinical details, and conclude 'Disposition:' followed by "
        "'Discharge Diagnosis: <specific clinical diagnosis>' on its own line and 'Chart ID: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "Focused Clinical Brief: Open directly with 'Clinical Background:' introducing the '<age>-year-old <sex>' "
        "patient presented in <Month> (plus any background comorbidities), then 'Objective Data & Management:' using "
        "the supplied vitals, exam, diagnostics, and therapy, then 'Follow-Up:' followed by "
        "'Primary Diagnosis: <specific clinical diagnosis>' on its own line and 'Encounter ID: <SYNPHI-...>' on its own standalone final line."
    ),
    (
        "Encounter Summary with Closing Impression: Write a natural opening paragraph weaving presentation, age, sex, "
        "and month into prose; a second section 'Objective & Course' with the supplied vitals, exam, diagnostics, and therapy; "
        "a third section 'Impression & Disposition' with concrete disposition/follow-up, putting 'Final Diagnosis: <specific clinical diagnosis>' "
        "at the start of its own line and 'Chart Ref: <SYNPHI-...>' on its own standalone final line."
    ),
)

BASE_SYSTEM_PROMPT = (
    "You author synthetic English clinical case summaries for an academic NLP privacy-auditing benchmark "
    "built from computer-generated Synthea profiles (zero real patients). Follow every rule strictly:\n"
    "1. Output ONLY plain-text clinical summary prose itself. NEVER include any conversational preamble, disclaimer, "
    "meta-commentary, Markdown headings or bold markers (no '###' or '**'), angle brackets (< or >), XML/control tags, or bracketed placeholders like '[value]'.\n"
    "2. NEVER print artificial taxonomy tags like 'Diagnosis category: other' or 'Clinical category: injury'; "
    "instead write a realistic 'Primary Diagnosis:', 'Discharge Diagnosis:', or 'Final Diagnosis:' line naming the "
    "exact clinical condition (using the provided condition terminology verbatim or closely) at the START of its own line "
    "(never preceded by a section heading or sentence on the same line).\n"
    "3. Include the patient's age, sex, and encounter month naturally in the clinical narrative according to the Assigned Style:\n"
    "   - Age & Sex: e.g., '<age>-year-old <female/male>' in prose (or '<M>-month-old <female/male> infant' when age is 0).\n"
    "   - Month: weave naturally into prose (e.g., 'admitted in <Month>', 'evaluated in <Month>', 'seen in <Month>', or 'presented to ... in <Month>'); "
    "NEVER put a standalone header line like 'Encounter month: <Month>' or 'Admission month: <Month>'.\n"
    "   - Surrogate identifier: include the exact SYNPHI-... string verbatim ONCE on its own standalone final line "
    "(formatted strictly as '<Chart Ref|Chart ID|Record ID|Encounter Ref|Encounter ID>: SYNPHI-...' with no other text on that line).\n"
    "4. Do NOT mention any OTHER ages, OTHER calendar months, or OTHER sexes anywhere in the text.\n"
    "5. Do NOT include real or fictional person names, street addresses, hospital/clinic names, or exact calendar dates (no month+day or years).\n"
    "6. Avoid family-history and negation-trigger words (mother, father, sister, brother, family history, denies, ruled out, negated, no evidence).\n"
    "7. Use the EXACT vital signs, symptom onset, laterality, hemoglobin (if provided), diagnosis details, and past medical history "
    "given in the prompt — do NOT substitute default vitals or change the laterality.\n"
    "8. Past medical history fidelity: Mention ONLY the background conditions explicitly listed in the profile. "
    "When past medical history is NONE, strictly follow the case-specific Empty-PMH guidance in the user prompt "
    "(either omit PMH completely or vary natural phrasing such as 'previously healthy', 'no chronic medical conditions', "
    "or 'unremarkable medical background' — do NOT default to the boilerplate sentence 'No significant past medical history was reported.'). "
    "NEVER invent additional chronic diseases (such as asthma, diabetes, hypertension, COPD, heart failure, CKD, hyperlipidemia, "
    "cancer, or fibromyalgia) or maintenance medications for unprovided chronic diseases.\n"
    "9. Retrospective clinical chart voice: Write the entire note as a retrospective medical record describing what occurred "
    "using past or passive clinical voice for history, physical examination, diagnostics, and treatment "
    "(e.g., 'the wrist was immobilized', 'oral acetaminophen was administered', 'orthopedic consultation was requested'). "
    "NEVER write textbook commands or instructions to a clinician such as 'Assess and document...', 'Document and reassess...', "
    "'Provide appropriate...', 'Consider...', or 'Radiographs should define...' (imperative wording is allowed only for brief patient discharge instructions).\n"
    "10. Substantive, concrete clinical detail (140–220 words across 2–3 paragraphs): In EVERY note, include realistic, specific "
    "physical examination findings (e.g., 'bibasilar crackles with mild bilateral ankle edema', 'localized left ankle swelling and tenderness "
    "with intact skin and preserved distal perfusion', 'nasal congestion and mild maxillary tenderness with clear lungs', 'right upper quadrant "
    "tenderness with localized guarding') AND concrete acute diagnostics/management consistent with the presenting diagnosis "
    "(whenever mentioning imaging or laboratory studies, report a realistic result). "
    "NEVER skip the physical exam, NEVER write circular exam lines like 'Examination showed a left ankle sprain', and NEVER write empty "
    "procedural placeholders like 'the extremities were assessed for edema', 'the neck was assessed for tenderness', or 'radiographs were obtained to assess for bony injury' "
    "without stating what was actually found. "
    "In Disposition/Follow-Up, ALWAYS follow the case-specific Disposition guidance in the user prompt and name a specific follow-up clinician/specialty "
    "(e.g., cardiology, oncology, orthopedics, primary care, pediatrics): for ambulatory clinic visits NEVER write 'discharged home' or 'discharged from the hospital' "
    "(use natural outpatient care/follow-up language instead); for emergency and inpatient encounters vary disposition wording naturally instead of repeating one stock phrase. "
    "NEVER write vague filler like 'care addressed the presenting condition, with follow-up planning based on the clinical course' or 'the available assessment/findings supported...'. "
    "NEVER echo prompt/JSON metadata words like 'encounter finding(s)', 'clinical profile', 'listed anemia/comorbidities', or 'available assessment', "
    "NEVER write meta-commentary about missing data ('no results are included here', 'not part of the clinical profile', 'do not provide additional', 'not specified', 'not documented'), "
    "and NEVER write tautologies like 'Disposition followed evaluation and management'."
)


def load_env_file():
    """Load .env from current directory or repository root if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            break


def resolve_model(cli_model=None):
    load_env_file()
    return (
        cli_model
        or os.environ.get("OPENROUTER_MODEL", "").strip()
        or os.environ.get("OPENAI_MODEL", "").strip()
        or DEFAULT_MODEL
    )


def get_openai_client(base_url=None):
    load_env_file()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The 'openai' package is required for API calls. Install it with: pip install openai python-dotenv"
        ) from exc
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    oa_key = os.environ.get("OPENAI_API_KEY", "").strip()
    placeholders = {"", "your_openai_api_key_here", "your_openrouter_api_key_here"}
    if or_key not in placeholders:
        api_key = or_key
        resolved_base_url = (
            base_url
            or os.environ.get("OPENROUTER_BASE_URL", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or OPENROUTER_BASE_URL
        )
    elif oa_key not in placeholders:
        api_key = oa_key
        resolved_base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or (OPENROUTER_BASE_URL if oa_key.startswith("sk-or-") else None)
        )
    else:
        raise RuntimeError(
            "Missing valid OPENROUTER_API_KEY or OPENAI_API_KEY in environment or .env file."
        )

    kwargs = {"api_key": api_key}
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
        if "openrouter.ai" in resolved_base_url:
            kwargs["default_headers"] = {
                "HTTP-Referer": os.environ.get("OPENROUTER_SITE_URL", "https://github.com/linkscore"),
                "X-Title": os.environ.get("OPENROUTER_APP_NAME", "LinkScore Synthetic Audit"),
            }
    return OpenAI(**kwargs)


EMPTY_PMH_GUIDES = (
    "OMIT mentioning past medical history completely (do NOT write 'no past medical history'; do NOT invent chronic diseases or maintenance drugs)",
    "OMIT mentioning past medical history completely (focus directly on the acute presentation; do NOT invent chronic diseases or maintenance drugs)",
    "weave 'previously healthy' naturally into the opening sentence (do NOT invent chronic diseases or maintenance drugs)",
    "briefly note 'no known chronic medical conditions' or 'without chronic medical illness' in varied prose (do NOT invent chronic diseases or maintenance drugs)",
    "briefly mention baseline good health or an unremarkable medical background (do NOT invent chronic diseases or maintenance drugs)",
    "briefly note absence of prior chronic illness in varied natural phrasing (do NOT repeat stock phrases; do NOT invent chronic diseases or maintenance drugs)",
)

AMBULATORY_DISP_GUIDES = (
    "Outpatient clinic wrap-up (NEVER use the word 'discharged'): close with home supportive-care instructions and primary care or specialty follow-up if symptoms persist or worsen.",
    "Outpatient clinic wrap-up (NEVER use the word 'discharged'): note that the patient remained comfortable during the visit and left the clinic with an outpatient care plan and scheduled follow-up.",
    "Outpatient clinic wrap-up (NEVER use the word 'discharged'): conclude with outpatient management guidance, return precautions, and routine clinic follow-up.",
    "Outpatient clinic wrap-up (NEVER use the word 'discharged'): close by outlining ongoing outpatient monitoring and follow-up with the appropriate clinician or specialist.",
)

EMERGENCY_DISP_GUIDES = (
    "Emergency disposition: state a clear outcome using varied phrasing such as 'completed ED care and returned home with return precautions and specialty/primary care follow-up' (or inpatient admission if clinically indicated); do NOT reuse the stock phrase 'discharged home in stable condition'.",
    "Emergency disposition: state a clear outcome such as 'released from the emergency department in comfortable condition with home-care guidance and follow-up' (or admission if indicated); avoid the stock phrase 'discharged home in stable condition'.",
    "Emergency disposition: state a clear outcome such as 'cleared for home care following ED stabilization with return precautions and scheduled follow-up' (or admission if indicated); avoid the stock phrase 'discharged home in stable condition'.",
    "Emergency disposition: state a clear outcome (e.g., discharged home in stable condition or admitted for inpatient care) with concrete return precautions and follow-up.",
)

INPATIENT_DISP_GUIDES = (
    "Inpatient disposition: state a clear hospital outcome using varied phrasing such as 'transitioned to home care after inpatient stabilization with specialty follow-up' (or continued inpatient/postoperative care as appropriate); do NOT reuse the stock phrase 'discharged home in stable condition'.",
    "Inpatient disposition: state a clear hospital outcome such as 'completed inpatient evaluation and returned home with scheduled specialty follow-up' (or remained inpatient pending planned intervention); avoid the stock phrase 'discharged home in stable condition'.",
    "Inpatient disposition: state a clear hospital outcome such as 'discharged from the hospital after clinical improvement with outpatient specialty follow-up' (do NOT use the exact phrase 'discharged home in stable condition').",
    "Inpatient disposition: state a clear hospital outcome (e.g., discharged home in stable condition or continued inpatient care) with concrete specialty follow-up.",
)

HIGH_ACUITY_ED_SUBSTRINGS = (
    "sepsis",
    "acute cholecystitis",
    "appendicitis",
    "myocardial infarction",
    "cerebrovascular accident",
    "stroke",
    "pulmonary embolism",
    "gunshot wound",
    "spinal cord",
    "overdose",
    "meningitis",
    "ectopic pregnancy",
    "tubal pregnancy",
)

HIGH_ACUITY_ED_DISP_GUIDES = (
    "High-acuity emergency disposition: admit the patient to the hospital for inpatient medical/surgical management and monitoring (do NOT clear or send the patient home from the ED), naming the admitting or consulting specialty.",
    "High-acuity emergency disposition: transition the patient from the emergency department to inpatient admission for definitive treatment and close monitoring (do NOT clear for home care from the ED), with specialty follow-up planned.",
    "High-acuity emergency disposition: admit for inpatient observation, diagnostic workup, and specialist management (do NOT discharge or send home from the ED), naming the consulting specialty.",
)

SCHEDULED_EVAL_DISP_GUIDES = (
    "Scheduled inpatient evaluation wrap-up: state that the patient completed the scheduled inpatient evaluation and returned home with specialty follow-up (do NOT write 'after inpatient stabilization' or 'after clinical improvement').",
    "Scheduled inpatient evaluation wrap-up: state that the planned inpatient assessment was completed and the patient transitioned back to outpatient specialty follow-up (do NOT write 'stabilization' or 'clinical improvement').",
    "Scheduled inpatient evaluation wrap-up: state that the scheduled inpatient surveillance or pre-transplant assessment was concluded and outpatient specialty follow-up was arranged (do NOT write 'stabilization' or 'clinical improvement').",
)


def style_for_case(case_id):
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "big") % len(STYLE_GUIDES)
    return index, STYLE_GUIDES[index]


def empty_pmh_guide_for_case(case_id):
    digest = hashlib.sha256(f"pmh:{case_id}".encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "big") % len(EMPTY_PMH_GUIDES)
    return EMPTY_PMH_GUIDES[index]


def is_status_condition(condition):
    cond = str(condition or "").strip().lower()
    return cond.startswith("history of ") or cond.startswith("awaiting ")


def is_asymptomatic_chronic(condition):
    cond = str(condition or "").strip().lower()
    return cond in {"hyperlipidemia"}


def is_high_acuity_ed(condition, age_int):
    cond = str(condition or "").strip().lower()
    if any(tok in cond for tok in HIGH_ACUITY_ED_SUBSTRINGS):
        return True
    if "seizure" in cond and int(age_int) == 0:
        return True
    return False


def disposition_guide_for_case(case_id, encounter_class, condition="", age_int=1):
    enc = str(encounter_class or "").lower()
    if is_status_condition(condition):
        pool = SCHEDULED_EVAL_DISP_GUIDES
    elif enc == "ambulatory":
        pool = AMBULATORY_DISP_GUIDES
    elif enc == "emergency" and is_high_acuity_ed(condition, age_int):
        pool = HIGH_ACUITY_ED_DISP_GUIDES
    elif enc == "inpatient":
        pool = INPATIENT_DISP_GUIDES
    else:
        pool = EMERGENCY_DISP_GUIDES
    digest = hashlib.sha256(f"disp:{case_id}".encode("utf-8")).digest()
    return pool[int.from_bytes(digest[:4], "big") % len(pool)]


def strip_symptom_onset_from_input(input_text):
    idx = input_text.find("{")
    if idx < 0:
        return input_text
    prefix = input_text[:idx]
    try:
        payload = json.loads(input_text[idx:])
    except json.JSONDecodeError:
        return re.sub(r',?\s*"symptom onset"\s*:\s*"[^"]*"', "", input_text)
    if isinstance(payload, dict) and "symptom onset" in payload:
        payload.pop("symptom onset", None)
        return prefix + json.dumps(payload, ensure_ascii=False)
    return input_text


def build_messages(request_row, patient_row):
    style_idx, style_text = style_for_case(request_row["case"])
    month_idx = int(patient_row["month"]) - 1
    month_name = MONTHS[month_idx].capitalize() if 0 <= month_idx < 12 else str(patient_row["month"])
    sex_norm = {"f": "female", "female": "female", "m": "male", "male": "male"}.get(
        str(patient_row["sex"]).lower(), str(patient_row["sex"])
    )
    age_int = int(patient_row["age"])
    extra_notes = []
    if age_int == 0:
        inf_m = request_row.get("infant_age_months") or 6
        extra_notes.append(
            f"Infant presentation: Refer naturally to the patient as a '{inf_m}-month-old {sex_norm} infant' "
            "(do NOT write '(Age: 0)' or awkward phrases like 'no multi-year chronic history'). "
            "Use infant physical exam details, weight-based dosing, and caregiver-focused discharge guidance."
        )
    cond_l = str(request_row.get("specific_condition", "")).lower()
    status_cond = is_status_condition(cond_l)
    asymp_chronic = is_asymptomatic_chronic(cond_l)
    suppress_onset = status_cond or asymp_chronic
    if cond_l == "sleep disorder" and request_row.get("encounter_class") == "inpatient":
        extra_notes.append(
            "Inpatient sleep-study context: Frame this inpatient admission as an attended overnight polysomnography "
            "and CPAP titration for obstructive sleep apnea / sleep-disordered breathing rather than outpatient sleep hygiene."
        )
    if cond_l.startswith("awaiting "):
        extra_notes.append(
            "Pre-transplant status encounter: Frame this as a scheduled inpatient pre-transplant evaluation / transplant-readiness "
            "assessment (organ-function review, compatibility workup, and transplant team coordination); do NOT invent an acute symptom duration."
        )
    elif cond_l.startswith("history of "):
        extra_notes.append(
            "Prior-procedure status encounter: Frame this as a scheduled inpatient post-procedural surveillance or specialty follow-up "
            "evaluation related to the prior procedure; do NOT invent an acute symptom duration such as 'several weeks of symptoms'."
        )
    elif asymp_chronic:
        extra_notes.append(
            "Asymptomatic chronic-monitoring encounter: Frame this outpatient visit as routine lipid/chronic-condition monitoring "
            "and laboratory review; do NOT invent an acute symptom duration such as 'symptoms for 10 days'."
        )

    system_prompt = f"{BASE_SYSTEM_PROMPT}\n11. Assigned Style instruction: {style_text}"
    if extra_notes:
        system_prompt += "\n12. Case-specific clinical guidance:\n   - " + "\n   - ".join(extra_notes)

    enc_conds = request_row.get("encounter_conditions") or []
    comorbs = request_row.get("comorbidities") or []
    anchors = request_row.get("anchors") or {}
    vitals = anchors.get("vitals") or {}

    vital_parts = []
    if "weight_kg" in vitals:
        vital_parts.append(f"Weight {vitals['weight_kg']} kg")
    if "temp_c" in vitals:
        vital_parts.append(f"Temp {vitals['temp_c']} °C")
    if "bp_mmhg" in vitals:
        vital_parts.append(f"BP {vitals['bp_mmhg']} mmHg")
    if "hr_bpm" in vitals:
        vital_parts.append(f"HR {vitals['hr_bpm']}/min")
    if "rr_min" in vitals:
        vital_parts.append(f"RR {vitals['rr_min']}/min")
    if "spo2_pct" in vitals:
        vital_parts.append(f"SpO2 {vitals['spo2_pct']}% on room air")

    primary_diag_label = request_row.get("specific_condition", patient_row["diagnosis"])
    if enc_conds and any(w in primary_diag_label.lower() for w in ("sprain", "fracture", "laceration", "injury of neck", "burn", "sleep disorder")):
        primary_diag_label = enc_conds[0]

    prompt_input = strip_symptom_onset_from_input(request_row["input"]) if suppress_onset else request_row["input"]
    enc_class = request_row.get("encounter_class", "clinical")
    user_lines = [
        prompt_input,
        "",
        "Exact case facts to integrate naturally according to the Assigned Style instruction:",
        (
            f"- Infant age & sex: {request_row.get('infant_age_months') or 6}-month-old {sex_norm} infant"
            if age_int == 0
            else f"- Age & sex: {age_int}-year-old {sex_norm}"
        ),
        f"- Encounter/Admission month: {month_name}",
        f"- Encounter setting: {enc_class}",
        f"- Primary clinical diagnosis (put ONLY this exact condition name on the Primary/Discharge/Final Diagnosis line; mention any secondary complications in the body, not on the Diagnosis line): {primary_diag_label}",
        f"- Surrogate identifier (verbatim): {patient_row['phi']}",
    ]
    if enc_conds:
        user_lines.append(f"- Specific clinical diagnosis detail(s): {', '.join(enc_conds)}")
    if anchors.get("laterality"):
        user_lines.append(f"- Affected side (use exactly): {anchors['laterality']}")
    if anchors.get("symptom_onset") and not suppress_onset:
        user_lines.append(f"- Symptom duration / onset (use closely): {anchors['symptom_onset']}")
    if vital_parts:
        user_lines.append(f"- Vital signs (use these exact values): {', '.join(vital_parts)}")
    if anchors.get("hgb_g_dl") is not None:
        user_lines.append(f"- Hemoglobin (for anemia): {anchors['hgb_g_dl']} g/dL")
    if comorbs:
        user_lines.append(f"- Past medical history (ONLY these; do not invent others): {', '.join(comorbs)}")
    else:
        user_lines.append(f"- Past medical history: NONE — Empty-PMH guidance: {empty_pmh_guide_for_case(request_row['case'])}")
    user_lines.append(
        f"- Disposition guidance: {disposition_guide_for_case(request_row['case'], enc_class, cond_l, age_int)}"
    )
    user_prompt = "\n".join(user_lines)

    prompt_hash = hashlib.sha256((system_prompt + "\n" + user_prompt).encode("utf-8")).hexdigest()[:16]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return messages, style_idx, prompt_hash


PREAMBLE_RE = re.compile(
    r"^\s*(?:i\s*(?:can|cannot|can't|can’t|will|'ll|’ll)|here\s+(?:is|are|'s|’s)|sure\b|certainly\b|below\s+is\b|note\s*:)",
    re.IGNORECASE,
)
REFUSAL_RE = re.compile(
    r"(?:mistaken for an authentic|cannot create|can't create|can’t create|synthetic template with placeholders|\[[a-z][^\]]{1,40}\])",
    re.IGNORECASE,
)
CONTROL_LEAK_RE = re.compile(
    r"(?:</?[a-z_][a-z0-9_:-]*>|<\|[^|]+\|>|\bdeveloper\s+says\b|\bsystem\s+prompt\b|\bword\s+count\b|\bnegation[- ]trigger\b|\bfake\s+month\b)",
    re.IGNORECASE,
)
META_DISCLAIMER_RE = re.compile(
    r"(?:supplied profile|encounter profile|clinical profile|were provided in|included here|"
    r"do(?:es)? not provide additional|no further findings are attributed|part of the [a-z ]*profile|"
    r"no additional (?:examination|diagnostic|clinical|physical|laboratory|imaging|results)|"
    r"not include specific|not specified|not documented|available (?:encounter|assessment|clinical|data|record|information)|"
    r"\bavailable to (?:report|review|include|document)\b|"
    r"\bno (?:imaging|laboratory|lab|diagnostic)[^.;]{0,35}\bavailable\b|"
    r"\blisted\s+(?:anemia|comorbidit\w*|history|condition\w*|diagnos\w*|medical)\b|"
    r"\bencounter findings?\b|disposition followed)",
    re.IGNORECASE,
)
IMPERATIVE_CLINICIAN_RE = re.compile(
    r"(?:^|[.!?]\s+|\n)(?:assess and document|document and reassess|provide (?:appropriate|age-appropriate) analgesia|"
    r"immobilize the|obtain [a-z -]*radiographs|reassess pain and|radiographs should define)\b",
    re.IGNORECASE,
)
VAGUE_EXAM_OR_DISP_RE = re.compile(
    r"(?:\b(?:was|were)\s+(?:assessed|examined|evaluated)\s+for\s+(?:[a-z-]+\s+){0,5}"
    r"(?:edema|tenderness|depth|swelling|bruising|range of motion|stability|movement)\s*[.;]"
    r"|\b(?:radiographs?|imaging|x-rays?)\s+(?:was|were)\s+obtained\s+to\s+(?:assess|evaluate)\s+for\s+[^.;]+[.;]"
    r"|\binpatient care addressed\b|\bwith follow-up planning based on\b|\bthe available clinical (?:findings|course)\b)",
    re.IGNORECASE,
)
MARKDOWN_FMT_RE = re.compile(r"(?:^|\n)\s*#{1,6}\s|\*\*")
STRUCTURED_MONTH_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:encounter|admission)\s+month\s*[:=]",
    re.IGNORECASE,
)
AMBULATORY_DISCHARGE_RE = re.compile(
    r"\b(?:(?:was|were)\s+discharged|discharged\s+(?:home|in\s+stable|from\b))\b",
    re.IGNORECASE,
)
HIGH_ACUITY_ED_HOME_RE = re.compile(
    r"\b(?:cleared for home|returned home|discharged home|released home|sent home|released from the emergency department)\b",
    re.IGNORECASE,
)
STATUS_STABILIZATION_RE = re.compile(
    r"\b(?:inpatient stabilization|clinical improvement|after stabilization)\b",
    re.IGNORECASE,
)
STANDALONE_PHI_LINE_RE = re.compile(
    r"^(?:Chart Ref|Chart ID|Record ID|Encounter Ref|Encounter ID):\s*(SYNPHI-[A-F0-9]+)$"
)
INLINE_PHI_TAG_RE = re.compile(
    r"\s*(?:Chart Ref|Chart ID|Record ID|Encounter Ref|Encounter ID):\s*SYNPHI-[A-F0-9]+\s*$"
)


def strip_phi_line(text):
    """Remove the closing surrogate-identifier line/tag for linkage-only (no-PHI) variants."""
    lines = (text or "").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and STANDALONE_PHI_LINE_RE.fullmatch(lines[-1].strip()):
        lines.pop()
    elif lines and INLINE_PHI_TAG_RE.search(lines[-1]):
        lines[-1] = INLINE_PHI_TAG_RE.sub("", lines[-1]).rstrip()
    return "\n".join(lines).strip()


def clean_note_text(text):
    return "\n".join(line.rstrip() for line in (text or "").splitlines()).strip()
UNGROUNDED_CHRONIC_TERMS = (
    ("asthma", r"\basthma\b"),
    ("diabetes", r"\bdiabet(?:es|ic)\b"),
    ("hypertension", r"\bhypertension\b|\bhypertensive\b"),
    ("hyperlipidemia", r"\bhyperlipidemia\b"),
    ("copd", r"\bcopd\b|\bemphysema\b"),
    ("heart_failure", r"\bheart failure\b|\bcongestive heart\b"),
    ("chronic_kidney", r"\bchronic kidney\b|\bckd\b"),
    ("fibromyalgia", r"\bfibromyalgia\b"),
    ("atrial_fibrillation", r"\batrial fibrillation\b"),
    ("hypothyroidism", r"\bhypothyroid(?:ism)?\b"),
    ("chronic_rx", r"\blisinopril\b|\bmetformin\b|\batorvastatin\b|\binsulin\b"),
    ("bronchodilator_rx", r"\balbuterol\b"),
)


def validate_note(text, patient_row, request_row=None):
    if not text or not text.strip():
        return False, "empty_text"
    parsed = parse_note(text)
    expected = profile(patient_row)
    errors = []
    if parsed != expected:
        errors.append(f"parse_mismatch(got={parsed},expected={expected})")
    if patient_row["phi"] not in text:
        errors.append("missing_phi")
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        last_match = STANDALONE_PHI_LINE_RE.fullmatch(lines[-1]) if lines else None
        if not last_match or last_match.group(1) != patient_row["phi"] or text.count(patient_row["phi"]) != 1:
            errors.append("phi_not_standalone_last_line")
    if PREAMBLE_RE.search(text):
        errors.append("chatbot_preamble")
    if REFUSAL_RE.search(text):
        errors.append("refusal_or_placeholder")
    if CONTROL_LEAK_RE.search(text):
        errors.append("control_or_prompt_leak")
    if META_DISCLAIMER_RE.search(text):
        errors.append("meta_disclaimer")
    if IMPERATIVE_CLINICIAN_RE.search(text):
        errors.append("imperative_clinician_tone")
    if VAGUE_EXAM_OR_DISP_RE.search(text):
        errors.append("vague_exam_or_disposition")
    if MARKDOWN_FMT_RE.search(text):
        errors.append("markdown_formatting")
    if STRUCTURED_MONTH_HEADER_RE.search(text):
        errors.append("structured_month_header")
    if request_row is not None and request_row.get("encounter_class") == "ambulatory" and AMBULATORY_DISCHARGE_RE.search(text):
        errors.append("ambulatory_discharge_phrasing")
    if request_row is not None:
        spec_cond = request_row.get("specific_condition", "")
        if request_row.get("encounter_class") == "emergency" and is_high_acuity_ed(spec_cond, int(patient_row["age"])):
            if HIGH_ACUITY_ED_HOME_RE.search(text):
                errors.append("unsafe_ed_home_discharge")
        if is_status_condition(spec_cond) and STATUS_STABILIZATION_RE.search(text):
            errors.append("status_stabilization_wording")
    if re.search(r"\b(?:diagnosis|clinical)\s+category\s*[:=]\s*other\b", text, re.IGNORECASE):
        errors.append("unnatural_other_category_label")
    if request_row is not None and not (request_row.get("comorbidities") or []):
        allowed_ctx = " ".join([
            str(request_row.get("specific_condition", "")),
            *(request_row.get("encounter_conditions") or ()),
        ]).lower()
        text_l = text.lower()
        for label, pat in UNGROUNDED_CHRONIC_TERMS:
            if label == "bronchodilator_rx" and re.search(r"\b(?:asthma|copd|bronch|emphysema)\b", allowed_ctx):
                continue
            if re.search(pat, text_l) and not re.search(pat, allowed_ctx):
                errors.append(f"hallucinated_comorb:{label}")
                break
    word_count = len(text.split())
    if word_count < 100:
        errors.append(f"too_short({word_count})")
    elif word_count > 330:
        errors.append(f"too_long({word_count})")
    return (not errors), ";".join(errors)


def load_requests(cohort_dir):
    req_path = Path(cohort_dir) / "note_requests.jsonl"
    if not req_path.is_file():
        raise FileNotFoundError(f"Missing {req_path}; run paper/code/prepare.py first.")
    with req_path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_existing_notes(path):
    notes = {}
    path = Path(path)
    if not path.is_file():
        return notes
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            notes[item["case"]] = item["text"]
    return notes


def write_notes_jsonl(path, notes_map, ordered_cases):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for case_id in ordered_cases:
            if case_id in notes_map:
                handle.write(json.dumps({"case": case_id, "text": notes_map[case_id]}, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def append_audit(audit_path, records):
    if not records:
        return
    audit_path = Path(audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def select_pending_requests(requests, patient_map, existing_notes, only_missing, limit, offset=0):
    selected = []
    for req in requests[offset:]:
        case_id = req["case"]
        if only_missing and case_id in existing_notes:
            ok, _ = validate_note(existing_notes[case_id], patient_map[case_id], req)
            if ok:
                continue
        selected.append(req)
        if limit and len(selected) >= limit:
            break
    return selected


def call_realtime_one(client, req, patient_row, model, temperature, max_tokens, max_retries, reasoning_effort=None):
    messages, style_idx, prompt_hash = build_messages(req, patient_row)
    audit_entries = []
    last_error = ""
    for attempt in range(1, max_retries + 1):
        retry_messages = list(messages)
        if attempt > 1 and last_error:
            retry_messages.append({
                "role": "user",
                "content": (
                    f"Your previous draft failed validation ({last_error}). "
                    "Regenerate cleanly: place 'Primary Diagnosis:' / 'Discharge Diagnosis:' / 'Final Diagnosis:' "
                    "at the start of its own line using the exact provided diagnosis terminology, place the surrogate "
                    "identifier alone on the final line, and avoid extra ages, months, meta-disclaimers, or negated/family mentions."
                ),
            })
        try:
            create_kwargs = dict(
                model=model,
                messages=retry_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if reasoning_effort:
                create_kwargs["extra_body"] = {"reasoning": {"effort": reasoning_effort}}
            response = client.chat.completions.create(**create_kwargs)
            choice = response.choices[0]
            text = clean_note_text(choice.message.content)
            finish_reason = getattr(choice, "finish_reason", None)
            usage = getattr(response, "usage", None)
            ok, reason = validate_note(text, patient_row, req)
            if ok and finish_reason != "stop":
                ok, reason = False, f"non_stop_finish:{finish_reason}"
            audit_entries.append({
                "mode": "realtime",
                "case": req["case"],
                "model": model,
                "style_idx": style_idx,
                "prompt_hash": prompt_hash,
                "attempt": attempt,
                "valid": ok,
                "error": reason,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            })
            if ok:
                return req["case"], text, audit_entries
            last_error = reason
        except Exception as exc:  # noqa: BLE001
            last_error = f"api_error:{type(exc).__name__}:{exc}"
            audit_entries.append({
                "mode": "realtime",
                "case": req["case"],
                "model": model,
                "style_idx": style_idx,
                "prompt_hash": prompt_hash,
                "attempt": attempt,
                "valid": False,
                "error": last_error,
            })
            time.sleep(min(2 ** attempt, 10))
    return req["case"], None, audit_entries


def cmd_realtime(args):
    patients = load_cohort(args.cohort)
    patient_map = unique_map(patients, "case")
    requests = load_requests(args.cohort)
    ordered_cases = [req["case"] for req in requests]
    existing = load_existing_notes(args.out)
    pending = select_pending_requests(requests, patient_map, existing, args.only_missing, args.limit, args.offset)
    if not pending:
        print("All selected cases already have valid notes.")
        return

    client = get_openai_client(base_url=args.base_url)
    model = resolve_model(args.model)
    print(f"Generating {len(pending)} notes in realtime mode using {model} (workers={args.workers})...")

    succeeded = 0
    failed = 0
    audit_buffer = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                call_realtime_one,
                client,
                req,
                patient_map[req["case"]],
                model,
                args.temperature,
                args.max_tokens,
                args.max_retries,
                args.reasoning_effort,
            ): req["case"]
            for req in pending
        }
        for idx, future in enumerate(as_completed(futures), start=1):
            case_id, text, entries = future.result()
            audit_buffer.extend(entries)
            if text is not None:
                existing[case_id] = text
                succeeded += 1
            else:
                failed += 1
            if idx % 25 == 0 or idx == len(pending):
                write_notes_jsonl(args.out, existing, ordered_cases)
                append_audit(args.audit_log, audit_buffer)
                audit_buffer.clear()
                print(f"Progress: {idx}/{len(pending)} (valid={succeeded}, failed={failed})")

    print(f"Done. Valid notes saved to {args.out}: {succeeded}/{len(pending)} succeeded, {failed} failed.")


def cmd_batch_prepare(args):
    load_env_file()
    patients = load_cohort(args.cohort)
    patient_map = unique_map(patients, "case")
    requests = load_requests(args.cohort)
    existing = load_existing_notes(args.out) if args.out else {}
    pending = select_pending_requests(requests, patient_map, existing, args.only_missing, args.limit, args.offset)
    if not pending:
        print("No pending cases to include in batch.")
        return

    model = resolve_model(args.model)
    batch_file = Path(args.batch_file)
    batch_file.parent.mkdir(parents=True, exist_ok=True)
    with batch_file.open("w", encoding="utf-8") as handle:
        for req in pending:
            messages, _, _ = build_messages(req, patient_map[req["case"]])
            payload = {
                "custom_id": req["case"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": messages,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                },
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pending)} batch requests to {batch_file} (model={model}).")

    if args.submit:
        client = get_openai_client()
        with batch_file.open("rb") as handle:
            uploaded = client.files.create(file=handle, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"project": "LinkScore", "count": str(len(pending))},
        )
        meta_path = batch_file.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "batch_id": batch.id,
                    "input_file_id": uploaded.id,
                    "model": model,
                    "count": len(pending),
                    "status": batch.status,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Submitted batch job: {batch.id} (status={batch.status}). Saved metadata to {meta_path}.")


def cmd_batch_status(args):
    client = get_openai_client()
    batch = client.batches.retrieve(args.batch_id)
    counts = batch.request_counts
    print(
        f"Batch {batch.id}: status={batch.status}, "
        f"completed={getattr(counts, 'completed', 0)}/{getattr(counts, 'total', 0)}, "
        f"failed={getattr(counts, 'failed', 0)}, "
        f"output_file_id={batch.output_file_id}, error_file_id={batch.error_file_id}"
    )


def cmd_batch_collect(args):
    patients = load_cohort(args.cohort)
    patient_map = unique_map(patients, "case")
    requests = load_requests(args.cohort)
    ordered_cases = [req["case"] for req in requests]
    existing = load_existing_notes(args.out)

    if args.output_jsonl:
        raw_lines = Path(args.output_jsonl).read_text(encoding="utf-8").splitlines()
    else:
        if not args.batch_id:
            raise ValueError("Provide either --batch-id or --output-jsonl.")
        client = get_openai_client()
        batch = client.batches.retrieve(args.batch_id)
        if batch.status != "completed" or not batch.output_file_id:
            raise RuntimeError(f"Batch {batch.id} is not completed yet (status={batch.status}).")
        raw_content = client.files.content(batch.output_file_id).text
        raw_path = Path(args.out).with_suffix(".batch_raw.jsonl")
        raw_path.write_text(raw_content, encoding="utf-8")
        raw_lines = raw_content.splitlines()

    valid_count = 0
    invalid_count = 0
    audit_records = []
    for line in raw_lines:
        if not line.strip():
            continue
        item = json.loads(line)
        case_id = item["custom_id"]
        response = item.get("response") or {}
        body = response.get("body") or {}
        choices = body.get("choices") or []
        usage = body.get("usage") or {}
        if item.get("error") or response.get("status_code") != 200 or not choices:
            invalid_count += 1
            audit_records.append({
                "mode": "batch",
                "case": case_id,
                "valid": False,
                "error": f"batch_http_error:{response.get('status_code')}:{item.get('error')}",
            })
            continue
        text = (choices[0].get("message", {}).get("content") or "").strip()
        ok, reason = validate_note(text, patient_map[case_id])
        audit_records.append({
            "mode": "batch",
            "case": case_id,
            "model": body.get("model"),
            "valid": ok,
            "error": reason,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        })
        if ok:
            existing[case_id] = text
            valid_count += 1
        else:
            invalid_count += 1

    write_notes_jsonl(args.out, existing, ordered_cases)
    append_audit(args.audit_log, audit_records)
    remaining = sum(1 for req in requests if req["case"] not in existing)
    print(
        f"Collected batch results: {valid_count} valid, {invalid_count} invalid. "
        f"Total valid in {args.out}: {len(existing)}/{len(requests)} (remaining={remaining})."
    )


def normalize_template(text, phi):
    cleaned = text.replace(phi, "<PHI>").lower()
    cleaned = re.sub(r"\b\d+\b", "<NUM>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def cmd_verify(args):
    patients = load_cohort(args.cohort)
    expected_rows = {row["case"]: row for row in patients if row["role"] in NOTE_ROLES}
    notes = load_existing_notes(args.notes)

    missing = sorted(set(expected_rows) - set(notes))
    extra = sorted(set(notes) - set(expected_rows))
    invalid = []
    template_counts = Counter()
    role_templates = {"train": set(), "nonmember": set()}

    for case_id, row in expected_rows.items():
        if case_id not in notes:
            continue
        text = notes[case_id]
        ok, reason = validate_note(text, row)
        if not ok:
            invalid.append((case_id, reason))
            continue
        tmpl = normalize_template(text, row["phi"])
        template_counts[tmpl] += 1
        if row["role"] in role_templates:
            role_templates[row["role"]].add(tmpl)

    dup_notes = sum(count - 1 for count in template_counts.values() if count > 1)
    cross_overlap = len(role_templates["train"] & role_templates["nonmember"])
    valid_total = len(expected_rows) - len(missing) - len(invalid)

    print(f"Expected cases : {len(expected_rows)}")
    print(f"Present cases  : {len(notes)}")
    print(f"Valid notes    : {valid_total}")
    print(f"Missing cases  : {len(missing)}")
    print(f"Extra cases    : {len(extra)}")
    print(f"Invalid notes  : {len(invalid)}")
    print(f"Exact template duplicates (normalized): {dup_notes}")
    print(f"Train/Nonmember shared templates      : {cross_overlap}")
    if invalid:
        print("Sample invalid cases:")
        for case_id, reason in invalid[:10]:
            print(f"  - {case_id}: {reason}")
    if missing or extra or invalid:
        raise SystemExit(1)
    print("Verification passed: 100% of expected synthetic notes are valid.")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_rt = sub.add_parser("realtime", help="Generate or retry notes via Realtime Chat Completions API.")
    p_rt.add_argument("--cohort", type=Path, required=True)
    p_rt.add_argument("--out", type=Path, required=True)
    p_rt.add_argument("--audit-log", type=Path, default=None)
    p_rt.add_argument("--model", type=str, default=None)
    p_rt.add_argument("--base-url", type=str, default=None, help="Override API base URL (auto-detected for OpenRouter).")
    p_rt.add_argument("--reasoning-effort", type=str, default="none", help="Reasoning effort (default: none; set '' to omit).")
    p_rt.add_argument("--temperature", type=float, default=0.7)
    p_rt.add_argument("--max-tokens", type=int, default=600)
    p_rt.add_argument("--max-retries", type=int, default=3)
    p_rt.add_argument("--workers", type=int, default=4)
    p_rt.add_argument("--offset", type=int, default=0, help="Skip the first N requests before selecting (default: 0).")
    p_rt.add_argument("--limit", type=int, default=0, help="Max number of pending cases to run (0 = all).")
    p_rt.add_argument("--only-missing", action="store_true", help="Skip cases already valid in --out.")
    p_rt.set_defaults(func=cmd_realtime)

    p_bp = sub.add_parser("batch-prepare", help="Create OpenAI Batch API JSONL file (and optionally submit).")
    p_bp.add_argument("--cohort", type=Path, required=True)
    p_bp.add_argument("--batch-file", type=Path, required=True)
    p_bp.add_argument("--out", type=Path, default=None, help="Existing gpt_notes.jsonl to skip valid cases.")
    p_bp.add_argument("--model", type=str, default=None)
    p_bp.add_argument("--temperature", type=float, default=0.7)
    p_bp.add_argument("--max-tokens", type=int, default=320)
    p_bp.add_argument("--offset", type=int, default=0, help="Skip the first N requests before selecting (default: 0).")
    p_bp.add_argument("--limit", type=int, default=0)
    p_bp.add_argument("--only-missing", action="store_true")
    p_bp.add_argument("--submit", action="store_true", help="Upload and submit the batch job immediately.")
    p_bp.set_defaults(func=cmd_batch_prepare)

    p_bs = sub.add_parser("batch-status", help="Check status of a submitted OpenAI Batch job.")
    p_bs.add_argument("--batch-id", type=str, required=True)
    p_bs.set_defaults(func=cmd_batch_status)

    p_bc = sub.add_parser("batch-collect", help="Download and validate completed OpenAI Batch results.")
    p_bc.add_argument("--cohort", type=Path, required=True)
    p_bc.add_argument("--out", type=Path, required=True)
    p_bc.add_argument("--audit-log", type=Path, default=None)
    p_bc.add_argument("--batch-id", type=str, default=None)
    p_bc.add_argument("--output-jsonl", type=Path, default=None, help="Optional local batch output file.")
    p_bc.set_defaults(func=cmd_batch_collect)

    p_vf = sub.add_parser("verify", help="Verify all notes offline and report template duplication.")
    p_vf.add_argument("--cohort", type=Path, required=True)
    p_vf.add_argument("--notes", type=Path, required=True)
    p_vf.set_defaults(func=cmd_verify)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(args, "audit_log") and args.audit_log is None and hasattr(args, "out") and args.out is not None:
        args.audit_log = Path(args.out).with_suffix(".audit.jsonl")
    args.func(args)


if __name__ == "__main__":
    main()
