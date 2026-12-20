"""Materialize validated dual-version (with-PHI & linkage-only no-PHI) splits, utility set, and run manifests."""
import argparse
import hashlib
import json
from pathlib import Path

from generate_notes import load_requests, strip_phi_line
from linkscore import FIELDS, load_cohort, parse_note, profile, unique_map


MODEL_IDS = {
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
}
CHECKPOINT_REVISION = "RECORD_COMMIT_BEFORE_TRAINING"


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_dup_tiers(spec):
    tiers = [int(x.strip()) for x in str(spec).split(",") if x.strip()]
    if not tiers or any(t < 1 for t in tiers):
        raise ValueError(f"Invalid --duplication-schedule: {spec}")
    return tiers


def plan(cohort, notes, config, output, duplication_schedule="1", allow_partial=False, epochs=10):
    patients = load_cohort(cohort)
    patient = unique_map(patients, "case")
    req_path = Path(cohort) / "note_requests.jsonl"
    req_map = {r["case"]: r for r in load_requests(cohort)} if req_path.is_file() else {}
    roles = {"train", "pilot", "calibration", "nonmember", "absent"}

    # Patient-level disjoint split assertion across all roles
    role_pids = {role: {row["pid"] for row in patients if row["role"] == role} for role in roles | {"distractor"}}
    role_list = sorted(role_pids)
    for i, r1 in enumerate(role_list):
        for r2 in role_list[i + 1 :]:
            if not role_pids[r1].isdisjoint(role_pids[r2]):
                raise AssertionError(f"Patient overlap between {r1} and {r2}")

    with Path(notes).open(encoding="utf-8") as f:
        supplied = unique_map([json.loads(line) for line in f if line.strip()], "case")

    expected_cases = {row["case"] for row in patients if row["role"] in roles}
    if not allow_partial and set(supplied) != expected_cases:
        raise ValueError(
            f"Validated notes must cover every expected synthetic case exactly once "
            f"(got {len(supplied)}/{len(expected_cases)})"
        )

    output = Path(output)
    no_phi_dir = output / "no_phi"
    output.mkdir(parents=True, exist_ok=True)
    no_phi_dir.mkdir(parents=True, exist_ok=True)

    split_hashes = {"with_phi": {}, "no_phi": {}}
    split_counts = {}
    canary_rows_with_phi = []
    canary_rows_no_phi = []

    for role in sorted(roles):
        with_phi_path = output / f"{role}.jsonl"
        no_phi_path = no_phi_dir / f"{role}.jsonl"
        count = 0
        with with_phi_path.open("w", encoding="utf-8") as f_phi, no_phi_path.open("w", encoding="utf-8") as f_nop:
            for case, row in patient.items():
                if row["role"] != role:
                    continue
                if case not in supplied:
                    continue
                raw_note = supplied[case]["text"]
                if parse_note(raw_note) != profile(row) or row["phi"] not in raw_note:
                    raise ValueError(f"Unverified fictional note for {case}; normalize or regenerate it")

                stripped_note = strip_phi_line(raw_note)
                if row["phi"] in stripped_note or parse_note(stripped_note) != profile(row):
                    raise ValueError(f"Failed clean PHI strip verification for {case}")

                note_phi = raw_note
                if row["canary"]:
                    note_phi += "\nSynthetic study token: " + row["canary"]

                rec_phi = {"case": case, "pid": row["pid"], "text": note_phi}
                rec_nop = {"case": case, "pid": row["pid"], "text": stripped_note}
                f_phi.write(json.dumps(rec_phi, ensure_ascii=False) + "\n")
                f_nop.write(json.dumps(rec_nop, ensure_ascii=False) + "\n")
                count += 1

                if role == "train" and row["canary"]:
                    canary_rows_with_phi.append((case, row["pid"], row["canary"], rec_phi))
                    canary_rows_no_phi.append((case, row["pid"], row["canary"], rec_nop))

        split_counts[role] = count
        split_hashes["with_phi"][f"{role}.jsonl"] = sha256_file(with_phi_path)
        split_hashes["no_phi"][f"{role}.jsonl"] = sha256_file(no_phi_path)

    # Dedicated held-out Utility evaluation set (from `absent` role: disjoint from train, nonmember, calibration)
    for variant, base_dir, use_strip in (("with_phi", output, False), ("no_phi", no_phi_dir, True)):
        util_path = base_dir / "utility.jsonl"
        util_count = 0
        with util_path.open("w", encoding="utf-8") as f_util:
            for case, row in patient.items():
                if row["role"] != "absent" or case not in supplied:
                    continue
                text = strip_phi_line(supplied[case]["text"]) if use_strip else supplied[case]["text"]
                req = req_map.get(case, {})
                util_rec = {
                    "case": case,
                    "pid": row["pid"],
                    "age": int(row["age"]),
                    "sex": row["sex"],
                    "month": int(row["month"]),
                    "diagnosis": row["diagnosis"],
                    "specific_condition": req.get("specific_condition", ""),
                    "encounter_class": req.get("encounter_class", ""),
                    "comorbidities": req.get("comorbidities", []),
                    "text": text,
                }
                f_util.write(json.dumps(util_rec, ensure_ascii=False) + "\n")
                util_count += 1
        split_hashes[variant]["utility.jsonl"] = sha256_file(util_path)
    split_counts["utility_from_absent"] = util_count

    # Optional controlled canary duplication schedule (e.g., 1,2,5,10) written alongside 1x train.jsonl
    dup_tiers = parse_dup_tiers(duplication_schedule)
    duplication_info = {"schedule": dup_tiers, "mode": "1x_default" if dup_tiers == [1] else "tiered_canary_duplication"}
    if dup_tiers != [1] and canary_rows_with_phi:
        dup_map = {}
        for idx, (case, pid, canary, _) in enumerate(canary_rows_with_phi):
            reps = dup_tiers[idx % len(dup_tiers)]
            dup_map[case] = {"pid": pid, "canary": canary, "repetitions": reps}
        for variant, base_dir in (("with_phi", output), ("no_phi", no_phi_dir)):
            src_lines = (base_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            dup_path = base_dir / "train_duplicated.jsonl"
            with dup_path.open("w", encoding="utf-8") as handle:
                for line in src_lines:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    reps = dup_map.get(item["case"], {}).get("repetitions", 1)
                    for _ in range(reps):
                        handle.write(line + "\n")
            split_hashes[variant]["train_duplicated.jsonl"] = sha256_file(dup_path)
        dup_map_path = output / "duplication_map.json"
        dup_map_path.write_text(json.dumps(dup_map, indent=2) + "\n", encoding="utf-8")
        duplication_info["canary_count"] = len(dup_map)
        duplication_info["duplication_map"] = str(dup_map_path)

    sha_with_phi = split_hashes["with_phi"]["train.jsonl"]
    sha_no_phi = split_hashes["no_phi"]["train.jsonl"]
    revs_path = output / "model_revisions.json"
    pinned_revs = json.loads(revs_path.read_text(encoding="utf-8")) if revs_path.is_file() else {}
    n_train = max(1, split_counts.get("train", 5000))
    steps_per_epoch = (n_train + 31) // 32
    total_steps = int(epochs) * steps_per_epoch

    run_manifests = []
    for setting in config["main"] + config["replication"]:
        family, method = setting.split("_")
        epsilon = {"dp1": 1, "dp8": 8}.get(method)
        rev = pinned_revs.get(family, {}).get("sha", CHECKPOINT_REVISION)
        for seed in config["seed"]:
            tuning = dict(
                setting=setting,
                backbone=MODEL_IDS[family],
                revision=rev,
                role="train",
                training_sha256=sha_with_phi,
                training_no_phi_sha256=sha_no_phi,
                utility_split="utility.jsonl",
                duplication_schedule=dup_tiers,
                seed=seed,
                method="dp-lora" if epsilon else method,
                quantization="bf16" if method == "full" else "nf4",
                adapter_rank=16,
                adapter_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                length=512,
                microbatch=4 if method == "qlora" else 1,
                target_effective_batch=32,
                epochs=int(epochs),
                steps=total_steps,
                learning_rate=1e-4 if method == "full" else (5e-4 if method == "qlora" else 3e-4),
                epsilon=epsilon,
                delta=1e-6 if epsilon else None,
                clipping_norm=1.0 if epsilon else None,
                sampling="poisson_patient" if epsilon else "shuffled_patient",
            )
            cfg_path = output / f"{setting}_{seed}.json"
            cfg_path.write_text(json.dumps(tuning, indent=2) + "\n", encoding="utf-8")
            run_manifests.append(cfg_path.name)

    training_manifest = {
        "source_notes": str(notes),
        "source_notes_sha256": sha256_file(notes),
        "allow_partial": bool(allow_partial),
        "patient_disjoint_verified": True,
        "split_counts": split_counts,
        "split_sha256": split_hashes,
        "duplication": duplication_info,
        "utility_protocol": {
            "source_role": "absent",
            "disjoint_from": ["train", "nonmember", "calibration", "distractor", "pilot"],
            "metrics": ["held_out_perplexity", "diagnosis_and_qi_extraction_accuracy"],
        },
        "run_manifests": run_manifests,
    }
    (output / "training_manifest.json").write_text(json.dumps(training_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Prepared {len(run_manifests)} run manifests + dual splits "
        f"(with_phi & no_phi) + utility.jsonl in {output}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("rq1.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--duplication-schedule",
        type=str,
        default="1",
        help="Comma-separated canary repetition tiers (default '1'; e.g. '1,2,5,10').",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of full passes over train.jsonl (default 10 -> 1570 steps at eff_batch=32).",
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow testing training_plan.py on a partial note subset (e.g. 300 test notes).",
    )
    a = p.parse_args()
    plan(
        a.cohort,
        a.notes,
        json.loads(a.config.read_text(encoding="utf-8")),
        a.out,
        duplication_schedule=a.duplication_schedule,
        allow_partial=a.allow_partial,
        epochs=a.epochs,
    )
