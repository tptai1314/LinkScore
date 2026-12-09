
"""Build independent Fellegi-Sunter calibration pairs from fictional pilot notes."""
import argparse
import json
from pathlib import Path

import numpy as np

from linkscore import DIAGNOSES, FIELDS, load_cohort, parse_note, profile, unique_map, write_rows


def decoded(vector):
    age, sex, month, diagnosis = vector
    return (
        str(age) if age >= 0 else "", "FM"[sex] if sex >= 0 else "",
        str(month + 1) if month >= 0 else "", DIAGNOSES[diagnosis] if diagnosis >= 0 else "",
    )


def calibrate(root, traces, seed):
    cohort = load_cohort(root)
    patients = [row for row in cohort if row["role"] == "calibration"]
    if len(patients) != 1000:
        raise ValueError("Expected 1,000 independent calibration profiles")
    with traces.open(encoding="utf-8") as infile:
        output = unique_map([json.loads(line) for line in infile if line.strip()], "case")
    if set(output) != {row["case"] for row in patients}:
        raise ValueError("Pilot traces must cover exactly the calibration case handles")
    rng = np.random.default_rng(seed)
    clean = np.array([profile(row) for row in patients])
    replace = clean[rng.integers(len(clean), size=clean.shape), np.arange(len(FIELDS))]
    noisy = np.where(rng.random(clean.shape) < .10,
                     np.where(rng.random(clean.shape) < .50, -1, replace), clean)
    covered = rng.random(len(patients)) < .90
    eligible = np.flatnonzero(covered)
    pairs = []
    for i, patient in enumerate(patients):
        actual = decoded(parse_note(output[patient["case"]]["text"]))
        alternatives = eligible[eligible != i]
        distractors = rng.choice(alternatives, size=min(64, len(alternatives)), replace=False)
        for j in ([i] if covered[i] else []) + list(distractors):
            row = {"case":patient["case"], "match":int(j == i)}
            row.update(("note_"+field,value) for field,value in zip(FIELDS,actual))
            row.update(("reg_"+field,value) for field,value in zip(FIELDS,decoded(noisy[j])))
            pairs.append(row)
    write_rows(root / "calibration.csv", pairs)
    (root / "evaluation.json").write_text(json.dumps({
        "fixture":False, "null_prior":float((~covered).mean()), "calibration_seed":seed,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--pilot-traces", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=674)
    args = parser.parse_args()
    calibrate(args.cohort, args.pilot_traces, args.seed)
