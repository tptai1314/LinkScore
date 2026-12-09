
"""Materialize the synthetic source manifests for the three tuning families."""
import argparse
import hashlib
import json
from pathlib import Path

from linkscore import FIELDS, load_cohort, parse_note, profile, unique_map


MODEL_IDS = {
    "llama":"meta-llama/Llama-3.2-3B-Instruct",
    "qwen":"Qwen/Qwen2.5-7B-Instruct",
}
CHECKPOINT_REVISION = "RECORD_COMMIT_BEFORE_TRAINING"


def plan(cohort, notes, config, output):
    patients = load_cohort(cohort)
    patient = unique_map(patients, "case")
    roles = {"train","pilot","calibration","nonmember","absent"}
    with notes.open(encoding="utf-8") as f:
        supplied = unique_map([json.loads(line) for line in f if line.strip()], "case")
    if set(supplied) != {row["case"] for row in patients if row["role"] in roles}:
        raise ValueError("Validated GPT-4o notes must cover every expected synthetic case exactly once")
    output.mkdir(parents=True, exist_ok=True)
    for role in sorted(roles):
        with (output / (role + ".jsonl")).open("w", encoding="utf-8") as f:
            for case, row in patient.items():
                if row["role"] != role:
                    continue
                note = supplied[case]["text"]
                if parse_note(note) != profile(row) or row["phi"] not in note:
                    raise ValueError(f"Unverified fictional note for {case}; normalize or regenerate it")
                if row["canary"]:
                    note += "\nSynthetic study token: " + row["canary"]
                f.write(json.dumps({"case":case,"pid":row["pid"],"text":note})+"\n")

    source = output / "train.jsonl"
    with source.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    for setting in config["main"] + config["replication"]:
        family, method = setting.split("_")
        epsilon = {"dp1":1,"dp8":8}.get(method)
        for seed in config["seed"]:
            tuning = dict(
                setting=setting, backbone=MODEL_IDS[family], revision=CHECKPOINT_REVISION,
                role="train", training_sha256=sha, seed=seed,
                method="dp-lora" if epsilon else method,
                quantization="bf16" if method=="full" else "nf4", adapter_rank=16,
                adapter_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj"],
                length=512, microbatch=1, target_effective_batch=32, steps=157,
                learning_rate=2e-5 if method=="full" else 2e-4, epsilon=epsilon,
                delta=1e-6 if epsilon else None, clipping_norm=1.0 if epsilon else None,
                sampling="poisson_patient" if epsilon else "shuffled_patient",
            )
            (output / f"{setting}_{seed}.json").write_text(
                json.dumps(tuning,indent=2)+"\n", encoding="utf-8")
    print(f"Prepared {len(config['seed']) * (len(config['main']) + len(config['replication']))} run manifests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("rq1.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    plan(a.cohort, a.notes, json.loads(a.config.read_text(encoding="utf-8")), a.out)
