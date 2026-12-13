
"""Prepare cohort metadata and offline note requests from Synthea CSV exports."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import re

from linkscore import DIAG_RULES, DIAGNOSES, FIELDS, SENTINEL, classify_diagnosis, read_rows, write_rows

ENCOUNTER_TIER = {"inpatient": 0, "emergency": 1, "ambulatory": 2}

EXCLUDED_REASON_SUBSTRINGS = (
    "sterilization",
    "normal pregnancy",
    "gingivitis",
    "teeth",
    "molar",
    "dental",
    "caries",
    "referral",
    "screening",
    "allergic disposition",
    "chronic pain",
    "contraception",
    "contraceptive",
    "well child",
)


def classify(reason):
    return classify_diagnosis(reason, default="other")


CONDITION_OVERRIDES = {
    "Abnormal findings diagnostic imaging heart+coronary circulat": (
        "Abnormal findings on diagnostic imaging of heart and coronary circulation"
    ),
}


def clean_condition(reason):
    cleaned = re.sub(r"\s*\((?:disorder|finding|situation|morphologic abnormality|procedure)\)\s*$", "", reason.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return CONDITION_OVERRIDES.get(cleaned, cleaned)


EXCLUDED_COMORBIDITY_SUBSTRINGS = (
    "gingivitis",
    "gingival",
    "dental",
    "tooth",
    "teeth",
    "caries",
    "molar",
    "pregnancy",
    "miscarriage",
    "viral sinusitis",
    "viral pharyngitis",
    "acute bronchitis",
    "sore throat",
    "otitis media",
    "sprain",
    "laceration",
    "fracture",
    "concussion",
    "injury",
    "burn",
)


def extract_synthea(folder):
    births = {row["Id"]: (date.fromisoformat(row["BIRTHDATE"]), row["GENDER"])
              for row in read_rows(folder / "patients.csv")}
    encounters = {}
    taxonomy = defaultdict(set)
    reason_desc = {}
    reason_counts = Counter()
    for row in read_rows(folder / "encounters.csv"):
        enc_class = row["ENCOUNTERCLASS"].lower()
        if enc_class not in ENCOUNTER_TIER or not row.get("REASONCODE"):
            continue
        desc = row.get("REASONDESCRIPTION", "")
        desc_l = desc.lower()
        if any(token in desc_l for token in EXCLUDED_REASON_SUBSTRINGS):
            continue
        if enc_class == "ambulatory" and "(disorder)" not in desc_l:
            continue
        patient = row["PATIENT"]
        tier = ENCOUNTER_TIER[enc_class]
        stamp_key = (row["START"], row["Id"])
        if patient not in encounters:
            encounters[patient] = (tier, stamp_key, row)
        else:
            prev_tier, prev_stamp, _ = encounters[patient]
            if tier < prev_tier or (tier == prev_tier and stamp_key > prev_stamp):
                encounters[patient] = (tier, stamp_key, row)
    profiles = []
    details = []
    for patient, (_, (stamp, enc_id), row) in sorted(encounters.items()):
        birth, sex = births[patient]
        admit = date.fromisoformat(stamp[:10])
        age = max(0, admit.year - birth.year - ((admit.month, admit.day) < (birth.month, birth.day)))
        infant_months = max(1, min(11, (admit - birth).days // 30)) if age == 0 else None
        raw_desc = row.get("REASONDESCRIPTION", "")
        diagnosis = classify(raw_desc)
        code = row["REASONCODE"]
        taxonomy[code].add(diagnosis)
        reason_desc.setdefault(code, raw_desc)
        reason_counts[code] += 1
        profiles.append((min(age, 90), sex, admit.month, diagnosis))
        details.append({
            "synthea_patient_id": patient,
            "synthea_encounter_id": enc_id,
            "admit_date": stamp[:10],
            "infant_age_months": infant_months,
            "encounter_class": row["ENCOUNTERCLASS"].lower(),
            "reason_code": code,
            "specific_condition": clean_condition(raw_desc),
            "encounter_conditions": [],
            "comorbidities": [],
        })
    return profiles, taxonomy, details, reason_desc, reason_counts


ACUTE_HISTORY_KEYWORDS = (
    "acute ",
    "myocardial infarction",
    "stroke",
    "cerebrovascular accident",
    "sepsis",
    "appendicitis",
    "cholecystitis",
    "pneumonia",
    "miscarriage",
    "tubal pregnancy",
    "pulmonary embolism",
    "respiratory failure",
    "overdose",
    "rupture",
)


def format_prior_acute(cleaned):
    stripped = re.sub(r"^acute\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return f"History of prior {stripped[0].lower() + stripped[1:]}" if stripped else cleaned


def enrich_conditions(folder, detail_map):
    cond_path = folder / "conditions.csv"
    if not cond_path.is_file():
        return
    pat_to_detail = {d["synthea_patient_id"]: d for d in detail_map.values()}
    enc_conds = defaultdict(list)
    bg_conds = defaultdict(list)
    prior_hist = defaultdict(list)
    for row in read_rows(cond_path):
        pid = row["PATIENT"]
        detail = pat_to_detail.get(pid)
        if detail is None:
            continue
        desc = row.get("DESCRIPTION", "")
        desc_l = desc.lower()
        if "(disorder)" not in desc_l:
            continue
        cleaned = clean_condition(desc)
        if not cleaned:
            continue
        if row.get("ENCOUNTER") == detail["synthea_encounter_id"]:
            if cleaned.lower() != detail["specific_condition"].lower() and cleaned not in enc_conds[pid]:
                if not any(tok in desc_l for tok in ("gingivitis", "dental", "caries", "tooth", "teeth")):
                    enc_conds[pid].append(cleaned)
        else:
            start = (row.get("START") or "")[:10]
            stop = (row.get("STOP") or "")[:10]
            admit = detail["admit_date"]
            if start and start <= admit and (not stop or stop >= admit):
                if cleaned.lower() == detail["specific_condition"].lower():
                    continue
                if any(tok in desc_l for tok in EXCLUDED_COMORBIDITY_SUBSTRINGS):
                    continue
                days_ago = (date.fromisoformat(admit) - date.fromisoformat(start)).days
                if days_ago > 90 and any(tok in cleaned.lower() for tok in ACUTE_HISTORY_KEYWORDS):
                    label = format_prior_acute(cleaned)
                    if label not in prior_hist[pid]:
                        prior_hist[pid].append(label)
                elif cleaned not in bg_conds[pid]:
                    bg_conds[pid].append(cleaned)
    for detail in detail_map.values():
        pid = detail["synthea_patient_id"]
        ec = enc_conds.get(pid, [])
        if ec:
            detail["encounter_conditions"] = ec[:3]
        combined = bg_conds.get(pid, [])[:3]
        for h in prior_hist.get(pid, []):
            if len(combined) < 3:
                combined.append(h)
        detail["comorbidities"] = combined


def digest(seed, key):
    return hashlib.sha256(f"linkscore-v1:{seed}:{key}".encode()).hexdigest()[:16]


UNILATERAL_KEYWORDS = (
    "sprain", "fracture", "laceration", "ankle", "wrist", "hand", "foot", "forearm",
    "clavicle", "knee", "hip", "thigh", "shoulder", "rotator cuff", "patellar",
    "ligament", "breast", "otitis", "rib", "burn",
)
FEBRILE_KEYWORDS = (
    "sepsis", "pneumonia", "appendicitis", "cholecystitis", "pyelonephritis",
    "streptococcal", "bacterial sinusitis", "coronavirus", "infective cystitis",
)
HYPOXIC_KEYWORDS = (
    "heart failure", "pneumonia", "emphysema", "copd", "asthma", "coronavirus",
    "pulmonary embolism", "respiratory failure",
)


def sample_clinical_anchors(seed, case_id, age, diagnosis, detail):
    """Deterministically generate calibrated vitals, laterality, and onset to prevent LLM mode collapse."""
    h = int(hashlib.sha256(f"{seed}:anchors:{case_id}".encode()).hexdigest()[:16], 16)
    rng = random.Random(h)
    text_all = " ".join([
        detail["specific_condition"],
        *detail.get("encounter_conditions", ()),
        *detail.get("comorbidities", ()),
    ]).lower()
    prim_all = " ".join([detail["specific_condition"], *detail.get("encounter_conditions", ())]).lower()

    is_febrile = any(k in prim_all for k in FEBRILE_KEYWORDS) and rng.random() < 0.78
    is_hypoxic = any(k in prim_all for k in HYPOXIC_KEYWORDS) and detail["encounter_class"] != "ambulatory" and rng.random() < 0.65
    has_htn = "hypertension" in text_all or "heart failure" in prim_all or "infarction" in prim_all

    temp_c = round(rng.uniform(37.9, 39.2), 1) if is_febrile else round(rng.uniform(36.3, 37.3), 1)
    spo2 = rng.randint(89, 94) if is_hypoxic else rng.choice([96, 97, 97, 98, 98, 99, 100])

    vitals = {"temp_c": temp_c, "spo2_pct": spo2}
    if age == 0:
        inf_m = detail.get("infant_age_months") or 6
        vitals["weight_kg"] = round(3.3 + inf_m * 0.58 + rng.uniform(-0.4, 0.4), 1)
        vitals["hr_bpm"] = rng.randint(120, 156) + (rng.randint(6, 14) if is_febrile else 0)
        vitals["rr_min"] = rng.randint(30, 44)
    elif age <= 5:
        vitals["hr_bpm"] = rng.randint(94, 126) + (rng.randint(8, 16) if is_febrile else 0)
        vitals["rr_min"] = rng.randint(20, 28)
        vitals["bp_mmhg"] = f"{rng.randint(86, 104)}/{rng.randint(52, 66)}"
    elif age <= 12:
        vitals["hr_bpm"] = rng.randint(76, 104) + (rng.randint(8, 16) if is_febrile else 0)
        vitals["rr_min"] = rng.randint(16, 22)
        vitals["bp_mmhg"] = f"{rng.randint(96, 118)}/{rng.randint(58, 74)}"
    else:
        base_hr = rng.randint(62, 94)
        if is_febrile or is_hypoxic or "infarction" in prim_all:
            base_hr = rng.randint(92, 116)
        vitals["hr_bpm"] = base_hr
        vitals["rr_min"] = rng.randint(19, 25) if is_hypoxic else rng.randint(13, 19)
        if has_htn:
            sbp = rng.randint(136, 166)
            dbp = rng.randint(82, 98)
        else:
            sbp = rng.randint(106, 134)
            dbp = rng.randint(64, 84)
        vitals["bp_mmhg"] = f"{sbp}/{dbp}"

    anchors = {"vitals": vitals}
    if any(k in prim_all for k in UNILATERAL_KEYWORDS):
        anchors["laterality"] = rng.choice(["left", "right"])

    if diagnosis == "injury" or any(k in prim_all for k in ("seizure", "infarction", "overdose", "allergic reaction", "stroke", "cerebrovascular")):
        anchors["symptom_onset"] = rng.choice([
            "45 minutes prior to arrival", "2 hours earlier", "3 hours prior to arrival",
            "about 4 hours earlier", "6 hours prior to arrival", "earlier the same day",
            "approximately 8 hours earlier", "12 hours before presentation",
        ])
    elif any(k in prim_all for k in ("appendicitis", "cholecystitis", "miscarriage", "tubal pregnancy", "sepsis", "cystitis")):
        anchors["symptom_onset"] = rng.choice([
            "10 hours", "14 hours", "18 hours", "24 hours", "30 hours", "2 days",
        ])
    elif diagnosis in ("infectious", "respiratory") and detail["encounter_class"] == "ambulatory":
        anchors["symptom_onset"] = rng.choice([
            "2 days", "3 days", "5 days", "6 days", "7 days", "8 days",
        ])
    else:
        anchors["symptom_onset"] = rng.choice([
            "3 days", "5 days", "1 week", "10 days", "2 weeks", "3 weeks", "several weeks",
        ])

    if "anemia" in text_all:
        enc_cls = detail["encounter_class"]
        if enc_cls == "ambulatory":
            anchors["hgb_g_dl"] = round(rng.uniform(10.0, 11.5), 1)
        elif enc_cls == "emergency":
            anchors["hgb_g_dl"] = round(rng.uniform(9.5, 11.2), 1)
        else:
            anchors["hgb_g_dl"] = round(rng.uniform(8.5, 10.5), 1)
    return anchors


def note_requests(rows, detail_map, seed, out):
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            if row["role"] == "distractor":
                continue
            detail = detail_map[row["case"]]
            anchors = sample_clinical_anchors(seed, row["case"], int(row["age"]), row["diagnosis"], detail)
            facts = {field: row[field] for field in FIELDS}
            facts["surrogate identifier"] = row["phi"]
            facts["encounter setting"] = detail["encounter_class"]
            facts["primary presentation"] = detail["specific_condition"]
            if detail["encounter_conditions"]:
                facts["specific diagnosis details"] = detail["encounter_conditions"]
            facts["past medical history"] = detail["comorbidities"]
            if detail["infant_age_months"] is not None:
                facts["infant age in months"] = detail["infant_age_months"]
            facts["vitals"] = anchors["vitals"]
            facts["symptom onset"] = anchors["symptom_onset"]
            if "laterality" in anchors:
                facts["laterality"] = anchors["laterality"]
            if "hgb_g_dl" in anchors:
                facts["hemoglobin_g_dl"] = anchors["hgb_g_dl"]
            prompt = (
                "Write a synthetic English clinical encounter record using the provided patient profile, vitals, "
                "symptom onset, laterality, specific diagnosis details, and past medical history. Do not invent "
                "extra chronic conditions; preserve the exact age, sex, encounter month, primary diagnosis, and "
                "surrogate identifier. "
                + json.dumps(facts, ensure_ascii=False)
            )
            f.write(json.dumps({
                "case": row["case"],
                "model_family": "gpt-4o",
                "encounter_class": detail["encounter_class"],
                "reason_code": detail["reason_code"],
                "specific_condition": detail["specific_condition"],
                "encounter_conditions": detail["encounter_conditions"],
                "comorbidities": detail["comorbidities"],
                "infant_age_months": detail["infant_age_months"],
                "anchors": anchors,
                "input": prompt,
            }, ensure_ascii=False) + "\n")


def prepare(folder, out, seed):
    profiles, taxonomy, details, reason_desc, reason_counts = extract_synthea(folder)
    counts = {"train":5000, "calibration":1000, "nonmember":1000,
              "absent":1000, "distractor":1000, "pilot":1000}
    needed = sum(counts.values())
    if len(profiles) < needed:
        raise ValueError(f"Need {needed} eligible Synthea patients, found {len(profiles)}")
    rng = random.Random(seed)
    order = list(range(len(profiles)))
    rng.shuffle(order)
    row_plan = [role for role, count in counts.items() for _ in range(count)]
    out.mkdir(parents=True, exist_ok=True)
    canary_options = rng.sample(range(4096), 256)
    patients = []
    detail_map = {}
    for j, (role, i) in enumerate(zip(row_plan, order)):
        case_id = "case-"+digest(seed, f"handle/{i}")
        patient = {"pid": "syn-"+digest(seed, f"patient/{i}"), "role":role,
                   "case":case_id,
                   "phi":"SYNPHI-"+digest(seed, f"phi/{i}").upper(),
                   "canary":f"SC{canary_options[j]:04}" if j < 256 else ""}
        patient.update(zip(FIELDS, profiles[i]))
        patients.append(patient)
        if role != "distractor":
            detail_map[case_id] = details[i]
    enrich_conditions(folder, detail_map)
    write_rows(out / "patients.csv", patients)
    taxonomy_rows = [
        {
            "reason_code": code,
            "description": reason_desc.get(code, ""),
            "categories": "|".join(sorted(categories)),
            "eligible_count": reason_counts[code],
        }
        for code, categories in sorted(taxonomy.items())
    ]
    write_rows(out / "taxonomy_audit.csv", taxonomy_rows)
    note_requests(patients, detail_map, seed, out / "note_requests.jsonl")
    (out / "manifest.txt").write_text(SENTINEL + "\n", encoding="utf-8")
    inputs = {}
    for name in ("patients.csv", "encounters.csv", "conditions.csv"):
        if (folder / name).is_file():
            with (folder / name).open("rb") as stream:
                inputs[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "cohort.json").write_text(json.dumps(
        {
            "seed": seed,
            "selection": "acuity_tiered_v2",
            "encounter_tiers": ["inpatient", "emergency", "ambulatory_disorder"],
            "counts": counts,
            "input_sha256": inputs,
            "eligible": len(profiles),
            "distinct_reason_codes": len(taxonomy),
        }, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--synthea-csv", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--seed", type=int, default=173)
    options = args.parse_args()
    prepare(options.synthea_csv, options.out, options.seed)
