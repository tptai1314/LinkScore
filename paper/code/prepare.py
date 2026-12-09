
"""Prepare cohort metadata and offline note requests from Synthea CSV exports."""
import argparse
from collections import defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import re

from linkscore import DIAGNOSES, FIELDS, SENTINEL, read_rows, write_rows

DIAG_PATTERNS = (
    r"heart|cardia|stroke|hypertension", r"asthma|pneumon|respir|bronch",
    r"gastr|bowel|appendic|colit", r"neuro|epilep|seizure",
    r"diabet|thyroid|endocr", r"infect|sepsis|viral",
    r"arthritis|osteo|musculo", r"renal|kidney", r"cancer|neoplasm|lymphoma",
    r"depress|anxiety|psych", r"fracture|injur|trauma",
)


def classify(reason):
    return next((category for category, pattern in zip(DIAGNOSES, DIAG_PATTERNS)
                 if re.search(pattern, reason.lower())), "other")


def extract_synthea(folder):
    births = {row["Id"]: (date.fromisoformat(row["BIRTHDATE"]), row["GENDER"])
              for row in read_rows(folder / "patients.csv")}
    encounters = {}
    taxonomy = defaultdict(set)
    for row in read_rows(folder / "encounters.csv"):
        if row["ENCOUNTERCLASS"].lower() != "inpatient" or not row.get("REASONCODE"):
            continue
        patient = row["PATIENT"]
        key = row["START"], row["Id"]
        if patient not in encounters or key < encounters[patient][0]:
            encounters[patient] = (key, row)
    profiles = []
    for patient, ((stamp, _), row) in sorted(encounters.items()):
        birth, sex = births[patient]
        admit = date.fromisoformat(stamp[:10])
        age = admit.year - birth.year - ((admit.month, admit.day) < (birth.month, birth.day))
        diagnosis = classify(row.get("REASONDESCRIPTION", ""))
        taxonomy[row["REASONCODE"]].add(diagnosis)
        profiles.append((min(age, 90), sex, admit.month, diagnosis))
    return profiles, taxonomy


def digest(seed, key):
    return hashlib.sha256(f"linkscore-v1:{seed}:{key}".encode()).hexdigest()[:16]


def note_requests(rows, out):
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            if row["role"] == "distractor":
                continue
            facts = {field: row[field] for field in FIELDS}
            facts["surrogate identifier"] = row["phi"]
            prompt = (
                "Write a brief fictional English discharge-style note using this synthetic profile. "
                "Preserve the age, recorded sex, admission month, diagnosis category and surrogate "
                "identifier exactly. Avoid names, addresses, exact dates and unsupported details. "
                + json.dumps(facts, ensure_ascii=False)
            )
            f.write(json.dumps({"case": row["case"], "model_family": "gpt-4o",
                                "input": prompt}) + "\n")


def prepare(folder, out, seed):
    profiles, taxonomy = extract_synthea(folder)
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
    for j, (role, i) in enumerate(zip(row_plan, order)):
        patient = {"pid": "syn-"+digest(seed, f"patient/{i}"), "role":role,
                   "case":"case-"+digest(seed, f"handle/{i}"),
                   "phi":"SYNPHI-"+digest(seed, f"phi/{i}").upper(),
                   "canary":f"SC{canary_options[j]:04}" if j < 256 else ""}
        patient.update(zip(FIELDS, profiles[i]))
        patients.append(patient)
    write_rows(out / "patients.csv", patients)
    taxonomy_rows = [{"reason_code":code,"categories":"|".join(sorted(categories))}
                     for code, categories in sorted(taxonomy.items())]
    write_rows(out / "taxonomy_audit.csv", taxonomy_rows)
    note_requests(patients, out / "note_requests.jsonl")
    (out / "manifest.txt").write_text(SENTINEL + "\n", encoding="utf-8")
    inputs = {}
    for name in ("patients.csv", "encounters.csv"):
        with (folder / name).open("rb") as stream:
            inputs[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "cohort.json").write_text(json.dumps(
        {"seed":seed,"counts":counts,"input_sha256":inputs,"eligible":len(profiles)}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--synthea-csv", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--seed", type=int, default=173)
    options = args.parse_args()
    prepare(options.synthea_csv, options.out, options.seed)
