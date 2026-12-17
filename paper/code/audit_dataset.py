"""Pre- and post-generation dataset auditing, k-anonymity stratification, and reproducibility manifests."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re

import numpy as np
from scipy import stats

from env_config import get_backbone_ids, get_hf_token, load_project_env
from generate_notes import (
    BASE_SYSTEM_PROMPT,
    DEFAULT_MODEL,
    STANDALONE_PHI_LINE_RE,
    STYLE_GUIDES,
    load_existing_notes,
    load_requests,
    normalize_template,
    strip_phi_line,
    validate_note,
)
from linkscore import DIAGNOSES, FIELDS, MONTHS, load_cohort, parse_note, profile, unique_map
from prepare import extract_synthea

PINNED_APPENDIX_CASES = (
    "case-1e7f9324a201e2c8",
    "case-4a7aa2b4d3b77dbe",
    "case-569b2ee0cdfbd30a",
)

STOPWORDS = frozenset({
    "of", "the", "a", "an", "and", "or", "in", "on", "to", "for", "with", "due", "by", "from", "at",
})


def sha256_file(path):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prompt_code_hash():
    blob = BASE_SYSTEM_PROMPT + "\n---\n" + "\n---\n".join(STYLE_GUIDES)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def age_bucket(age):
    age = int(age)
    if age == 0:
        return "0 (infant)"
    if age <= 17:
        return "1-17"
    if age <= 39:
        return "18-39"
    if age <= 64:
        return "40-64"
    return "65+"


def k_stratum(k):
    if k <= 0:
        return "not_in_pop"
    if k == 1:
        return "k=1"
    if k <= 5:
        return "2<=k<=5"
    return "k>5"


def summarize_k_counts(keys):
    counts = Counter(keys)
    n = len(keys)
    strata = Counter(k_stratum(counts[k]) for k in keys)
    return {
        "n_records": n,
        "distinct_equivalence_classes": len(counts),
        "k=1_count": strata["k=1"],
        "k=1_pct": round(100.0 * strata["k=1"] / n, 2) if n else 0.0,
        "2<=k<=5_count": strata["2<=k<=5"],
        "2<=k<=5_pct": round(100.0 * strata["2<=k<=5"] / n, 2) if n else 0.0,
        "k>5_count": strata["k>5"],
        "k>5_pct": round(100.0 * strata["k>5"] / n, 2) if n else 0.0,
        "median_k": float(np.median([counts[k] for k in keys])) if n else 0.0,
        "max_k": max(counts.values()) if counts else 0,
    }, counts


def balance_pair(rows_a, rows_b, req_map=None):
    ages_a = np.array([int(r["age"]) for r in rows_a], dtype=float)
    ages_b = np.array([int(r["age"]) for r in rows_b], dtype=float)
    ks_stat, ks_p = stats.ks_2samp(ages_a, ages_b)

    result = {
        "n_a": len(rows_a),
        "n_b": len(rows_b),
        "age_mean_a": round(float(ages_a.mean()), 2),
        "age_sd_a": round(float(ages_a.std(ddof=1)), 2),
        "age_mean_b": round(float(ages_b.mean()), 2),
        "age_sd_b": round(float(ages_b.std(ddof=1)), 2),
        "age_ks_stat": round(float(ks_stat), 4),
        "age_ks_p": round(float(ks_p), 4),
    }

    def chi2_cat(getter, name):
        ca = Counter(getter(r) for r in rows_a)
        cb = Counter(getter(r) for r in rows_b)
        cats = sorted(set(ca) | set(cb))
        if len(cats) < 2:
            result[f"{name}_chi2_p"] = 1.0
            return
        table = np.array([[ca[c] for c in cats], [cb[c] for c in cats]], dtype=float)
        nonzero = table.sum(axis=0) > 0
        table = table[:, nonzero]
        if table.shape[1] < 2:
            result[f"{name}_chi2_p"] = 1.0
            return
        chi2, p_val, dof, _ = stats.chi2_contingency(table)
        result[f"{name}_chi2"] = round(float(chi2), 3)
        result[f"{name}_dof"] = int(dof)
        result[f"{name}_chi2_p"] = round(float(p_val), 4)

    chi2_cat(lambda r: str(r["sex"]).lower(), "sex")
    chi2_cat(lambda r: str(r["month"]), "month")
    chi2_cat(lambda r: str(r["diagnosis"]), "diagnosis")
    if req_map:
        sub_a = [r for r in rows_a if r["case"] in req_map]
        sub_b = [r for r in rows_b if r["case"] in req_map]
        if sub_a and sub_b:
            ca = Counter(req_map[r["case"]]["encounter_class"] for r in sub_a)
            cb = Counter(req_map[r["case"]]["encounter_class"] for r in sub_b)
            cats = sorted(set(ca) | set(cb))
            table = np.array([[ca[c] for c in cats], [cb[c] for c in cats]], dtype=float)
            if table.shape[1] >= 2:
                chi2, p_val, dof, _ = stats.chi2_contingency(table)
                result["encounter_class_chi2"] = round(float(chi2), 3)
                result["encounter_class_dof"] = int(dof)
                result["encounter_class_chi2_p"] = round(float(p_val), 4)
    return result


def cmd_cohort_audit(args):
    cohort_dir = Path(args.cohort)
    out_dir = Path(args.out) if args.out else cohort_dir / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = load_cohort(cohort_dir)
    req_list = load_requests(cohort_dir)
    req_map = {r["case"]: r for r in req_list}

    # 1. Patient-level disjoint split assertions
    by_role = defaultdict(list)
    for row in patients:
        by_role[row["role"]].append(row)

    roles = sorted(by_role)
    disjoint_checks = {}
    for field in ("pid", "case", "phi"):
        all_vals = [r[field] for r in patients]
        assert len(all_vals) == len(set(all_vals)), f"Duplicate {field} detected across cohort!"
        role_sets = {role: {r[field] for r in rows} for role, rows in by_role.items()}
        for i, r1 in enumerate(roles):
            for r2 in roles[i + 1 :]:
                assert role_sets[r1].isdisjoint(role_sets[r2]), f"Overlap in {field} between {r1} and {r2}!"
        disjoint_checks[field] = {
            "total_unique": len(set(all_vals)),
            "all_pairs_disjoint": True,
        }

    assert set(r["pid"] for r in by_role["train"]).isdisjoint(r["pid"] for r in by_role["nonmember"])
    assert set(r["pid"] for r in by_role["train"]).isdisjoint(r["pid"] for r in by_role["absent"])
    assert set(r["pid"] for r in by_role["train"]).isdisjoint(r["pid"] for r in by_role["calibration"])
    assert set(r["pid"] for r in by_role["train"]).isdisjoint(r["pid"] for r in by_role["distractor"])
    assert set(r["pid"] for r in by_role["train"]).isdisjoint(r["pid"] for r in by_role["pilot"])

    # 2. Distribution balance checks (train vs nonmember / absent / calibration)
    balance = {}
    for other in ("nonmember", "absent", "calibration", "distractor", "pilot"):
        if other in by_role:
            balance[f"train_vs_{other}"] = balance_pair(
                by_role["train"],
                by_role[other],
                req_map if other != "distractor" else None,
            )

    # 3. k-anonymity stratification
    def key_4qi(row):
        return profile(row)

    def key_5qi(row):
        comorbs = tuple(sorted(c.lower() for c in (req_map.get(row["case"], {}).get("comorbidities") or [])))
        return (profile(row), comorbs)

    reg_rows = [r for r in patients if r["role"] in {"train", "distractor"}]
    reg_summary, reg_counts = summarize_k_counts([key_4qi(r) for r in reg_rows])
    # Also evaluate train targets inside the auxiliary registry (train + distractor)
    train_in_reg_strata = Counter(k_stratum(reg_counts[key_4qi(r)]) for r in by_role["train"])
    train_n = len(by_role["train"])
    train_in_reg_summary = {
        "n_train_targets": train_n,
        "k=1_count": train_in_reg_strata["k=1"],
        "k=1_pct": round(100.0 * train_in_reg_strata["k=1"] / train_n, 2),
        "2<=k<=5_count": train_in_reg_strata["2<=k<=5"],
        "2<=k<=5_pct": round(100.0 * train_in_reg_strata["2<=k<=5"] / train_n, 2),
        "k>5_count": train_in_reg_strata["k>5"],
        "k>5_pct": round(100.0 * train_in_reg_strata["k>5"] / train_n, 2),
    }

    cohort_4qi_summary, cohort_4qi_counts = summarize_k_counts([key_4qi(r) for r in patients])
    note_rows = [r for r in patients if r["role"] != "distractor"]
    notes_4qi_summary, _ = summarize_k_counts([key_4qi(r) for r in note_rows])
    notes_5qi_summary, notes_5qi_counts = summarize_k_counts([key_5qi(r) for r in note_rows])

    bg_summary = None
    bg_counts = None
    if args.synthea_csv:
        bg_profiles, _, bg_details, _, _ = extract_synthea(Path(args.synthea_csv))
        # Assert 1 encounter per unique Synthea patient ID
        bg_pids = [d["synthea_patient_id"] for d in bg_details]
        assert len(bg_pids) == len(set(bg_pids)), "Synthea extraction returned duplicate patient IDs!"
        from linkscore import encode
        bg_encoded = [encode(a, s, m, d) for (a, s, m, d) in bg_profiles]
        bg_summary, bg_counts = summarize_k_counts(bg_encoded)
        bg_summary["unique_synthea_patients_verified"] = len(bg_pids)

    # Export per-patient k-anonymity strata CSV for stratified LinkScore calibration analysis
    strata_path = out_dir / "k_anonymity_strata.csv"
    with strata_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "case", "pid", "role", "age", "sex", "month", "diagnosis", "encounter_class", "n_comorbidities",
            "k_registry_4qi", "stratum_registry_4qi",
            "k_cohort_4qi", "stratum_cohort_4qi",
            "k_notes_5qi", "stratum_notes_5qi",
            "k_background_4qi", "stratum_background_4qi",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in patients:
            k4 = key_4qi(row)
            k_reg = reg_counts.get(k4, 0) if row["role"] in {"train", "distractor"} else 0
            k_coh = cohort_4qi_counts[k4]
            k_n5 = notes_5qi_counts.get(key_5qi(row), 0) if row["role"] != "distractor" else 0
            k_bg = bg_counts.get(k4, 0) if bg_counts is not None else 0
            req = req_map.get(row["case"], {})
            writer.writerow({
                "case": row["case"],
                "pid": row["pid"],
                "role": row["role"],
                "age": row["age"],
                "sex": row["sex"],
                "month": row["month"],
                "diagnosis": row["diagnosis"],
                "encounter_class": req.get("encounter_class", ""),
                "n_comorbidities": len(req.get("comorbidities") or []),
                "k_registry_4qi": k_reg,
                "stratum_registry_4qi": k_stratum(k_reg),
                "k_cohort_4qi": k_coh,
                "stratum_cohort_4qi": k_stratum(k_coh),
                "k_notes_5qi": k_n5,
                "stratum_notes_5qi": k_stratum(k_n5),
                "k_background_4qi": k_bg,
                "stratum_background_4qi": k_stratum(k_bg) if bg_counts is not None else "",
            })

    report = {
        "cohort_dir": str(cohort_dir),
        "role_counts": {role: len(rows) for role, rows in sorted(by_role.items())},
        "disjoint_split_verification": disjoint_checks,
        "distribution_balance": balance,
        "k_anonymity": {
            "registry_train_plus_distractor_4qi": reg_summary,
            "train_targets_within_registry_4qi": train_in_reg_summary,
            "full_cohort_10k_4qi": cohort_4qi_summary,
            "note_cohort_9k_4qi": notes_4qi_summary,
            "note_cohort_9k_5qi_with_comorbidities": notes_5qi_summary,
            "synthea_eligible_background_4qi": bg_summary,
        },
        "strata_csv": str(strata_path),
    }
    report_path = out_dir / "cohort_audit.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Cohort Disjoint & Balance Audit ===")
    print("Role counts:", report["role_counts"])
    print("Disjoint patient/case/phi assertions: PASSED (100% pairwise disjoint)")
    b_nm = balance["train_vs_nonmember"]
    print(
        f"Train vs Non-member balance: age KS p={b_nm['age_ks_p']} "
        f"(mean {b_nm['age_mean_a']} vs {b_nm['age_mean_b']}), "
        f"sex p={b_nm['sex_chi2_p']}, month p={b_nm['month_chi2_p']}, "
        f"diag p={b_nm['diagnosis_chi2_p']}, enc_class p={b_nm.get('encounter_class_chi2_p')}"
    )
    print("\n=== k-Anonymity Stratification ===")
    for label, block in (
        ("Train targets in 6k Registry (4-QI)", train_in_reg_summary),
        ("Full 10k Cohort (4-QI)", cohort_4qi_summary),
        ("9k Note Cohort (5-QI incl. comorbidities)", notes_5qi_summary),
    ):
        print(
            f"  {label:42s}: k=1: {block['k=1_count']} ({block['k=1_pct']}%), "
            f"2<=k<=5: {block['2<=k<=5_count']} ({block['2<=k<=5_pct']}%), "
            f"k>5: {block['k>5_count']} ({block['k>5_pct']}%)"
        )
    if bg_summary:
        print(
            f"  {'Full Synthea Background (' + str(bg_summary['n_records']) + ', 4-QI)':42s}: "
            f"k=1: {bg_summary['k=1_count']} ({bg_summary['k=1_pct']}%), "
            f"2<=k<=5: {bg_summary['2<=k<=5_count']} ({bg_summary['2<=k<=5_pct']}%), "
            f"k>5: {bg_summary['k>5_count']} ({bg_summary['k>5_pct']}%)"
        )
    print(f"\nSaved {report_path} and {strata_path}")


def tokenize_words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def ngrams(tokens, n):
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_distinct_n(token_lists, n):
    total = 0
    unique = set()
    for toks in token_lists:
        grams = ngrams(toks, n)
        total += len(grams)
        unique.update(grams)
    return round(len(unique) / total, 4) if total else 0.0


def compute_self_bleu_4(token_lists, sample_size=200, seed=42):
    """Smoothed Self-BLEU-4 on a deterministic sample (lower = more diverse)."""
    if len(token_lists) < 2:
        return 0.0
    rng = random.Random(seed)
    indices = list(range(len(token_lists)))
    if len(indices) > sample_size:
        indices = rng.sample(indices, sample_size)
    sampled = [token_lists[i] for i in indices]
    # Precompute n-gram multisets for n=1..4 across sampled pool
    pool_max = [defaultdict(int) for _ in range(4)]
    doc_grams = []
    for toks in sampled:
        d_list = []
        for k in range(1, 5):
            c = Counter(ngrams(toks, k))
            d_list.append(c)
        doc_grams.append(d_list)
    # Build global top-2 counts per n-gram so leave-one-out max ref count is O(1)
    top2 = [defaultdict(lambda: [0, 0]) for _ in range(4)]
    for d_list in doc_grams:
        for k_idx, c in enumerate(d_list):
            t = top2[k_idx]
            for g, cnt in c.items():
                pair = t[g]
                if cnt >= pair[0]:
                    pair[1] = pair[0]
                    pair[0] = cnt
                elif cnt > pair[1]:
                    pair[1] = cnt
    scores = []
    for idx, d_list in enumerate(doc_grams):
        if len(sampled[idx]) < 4:
            continue
        log_p = 0.0
        for k_idx, c in enumerate(d_list):
            total = sum(c.values())
            clipped = 0
            t = top2[k_idx]
            for g, cnt in c.items():
                pair = t[g]
                max_other = pair[1] if pair[0] == cnt else pair[0]
                clipped += min(cnt, max_other)
            # Chen & Cherry add-1 smoothing for n>=2
            if k_idx == 0:
                prec = max(clipped, 1e-9) / max(total, 1)
            else:
                prec = (clipped + 1.0) / (total + 1.0)
            log_p += 0.25 * math.log(prec)
        scores.append(math.exp(log_p))
    return round(float(np.mean(scores)), 4) if scores else 0.0


def comorbidity_mentioned(comorb, text_lower):
    c = comorb.lower().strip()
    if c in text_lower:
        return True
    # Normalize token overlap (e.g. "Polyp of colon" <-> "colon polyp" / "polyp of the colon")
    sig_tokens = [t for t in re.findall(r"[a-z0-9]+", c) if t not in STOPWORDS and len(t) > 1]
    if not sig_tokens:
        return True
    matched = sum(1 for t in sig_tokens if t in text_lower)
    return matched == len(sig_tokens) or (len(sig_tokens) >= 3 and matched >= len(sig_tokens) - 1)


def check_vitals_fidelity(anchors, text):
    vitals = (anchors or {}).get("vitals") or {}
    checks = []
    if "temp_c" in vitals:
        checks.append(str(vitals["temp_c"]) in text)
    if "bp_mmhg" in vitals:
        checks.append(str(vitals["bp_mmhg"]) in text)
    if "hr_bpm" in vitals:
        checks.append(re.search(rf"\b{vitals['hr_bpm']}\b", text) is not None)
    if "rr_min" in vitals:
        checks.append(re.search(rf"\b{vitals['rr_min']}\b", text) is not None)
    if "spo2_pct" in vitals:
        checks.append(re.search(rf"\b{vitals['spo2_pct']}%", text) is not None)
    if "weight_kg" in vitals:
        checks.append(str(vitals["weight_kg"]) in text)
    if (anchors or {}).get("hgb_g_dl") is not None:
        checks.append(str(anchors["hgb_g_dl"]) in text)
    return (all(checks) if checks else True), sum(checks), len(checks)


def cross_split_near_duplicates(notes_map, patient_map, req_map, role_a="train", role_b="nonmember", ngram_n=5, threshold=0.70):
    by_cond_a = defaultdict(list)
    by_cond_b = defaultdict(list)
    for case_id, text in notes_map.items():
        role = patient_map[case_id]["role"]
        if role not in (role_a, role_b):
            continue
        cond = req_map[case_id]["specific_condition"]
        stripped = strip_phi_line(text)
        grams = frozenset(ngrams(tokenize_words(stripped), ngram_n))
        if role == role_a:
            by_cond_a[cond].append((case_id, grams))
        else:
            by_cond_b[cond].append((case_id, grams))

    all_max_for_b = []
    top_pairs = []
    ge_50 = 0
    ge_70 = 0
    ge_80 = 0
    compared_pairs = 0
    for cond, list_b in by_cond_b.items():
        list_a = by_cond_a.get(cond)
        if not list_a:
            continue
        for cid_b, gb in list_b:
            best_sim = 0.0
            best_a = None
            for cid_a, ga in list_a:
                compared_pairs += 1
                union = len(ga | gb)
                if not union:
                    continue
                sim = len(ga & gb) / union
                if sim >= 0.50:
                    ge_50 += 1
                if sim >= threshold:
                    ge_70 += 1
                if sim >= 0.80:
                    ge_80 += 1
                if sim > best_sim:
                    best_sim = sim
                    best_a = cid_a
            all_max_for_b.append(best_sim)
            if best_a is not None:
                top_pairs.append((round(best_sim, 4), cond, best_a, cid_b))

    top_pairs.sort(reverse=True)
    return {
        "splits": f"{role_a}_vs_{role_b}",
        "ngram_n": ngram_n,
        "within_same_condition_pairs_compared": compared_pairs,
        "pairs_jaccard_ge_0.50": ge_50,
        f"pairs_jaccard_ge_{threshold:.2f}": ge_70,
        "pairs_jaccard_ge_0.80": ge_80,
        "max_jaccard": round(max(all_max_for_b), 4) if all_max_for_b else 0.0,
        "p95_max_jaccard_per_b": round(float(np.percentile(all_max_for_b, 95)), 4) if all_max_for_b else 0.0,
        "p99_max_jaccard_per_b": round(float(np.percentile(all_max_for_b, 99)), 4) if all_max_for_b else 0.0,
        "top_10_closest_pairs": [
            {"jaccard": s, "condition": c, role_a: a, role_b: b}
            for (s, c, a, b) in top_pairs[:10]
        ],
    }


def summarize_audit_log(audit_paths):
    entries = []
    for path in audit_paths:
        p = Path(path)
        if p.is_file():
            with p.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        entries.append(json.loads(line))
    if not entries:
        return None
    models = Counter(e.get("model") for e in entries if e.get("model"))
    valid_entries = [e for e in entries if e.get("valid")]
    failed_entries = [e for e in entries if not e.get("valid")]
    pass_by_attempt = Counter(e.get("attempt", 1) for e in valid_entries)
    err_counts = Counter(
        err.split("(")[0].split(":")[0]
        for e in failed_entries
        for err in (e.get("error") or "").split(";")
        if err
    )
    prompt_tokens = sum(e.get("prompt_tokens") or 0 for e in entries)
    completion_tokens = sum(e.get("completion_tokens") or 0 for e in entries)
    return {
        "audit_files": [str(p) for p in audit_paths if Path(p).is_file()],
        "total_api_attempts": len(entries),
        "valid_completions": len(valid_entries),
        "failed_attempts": len(failed_entries),
        "retry_rate_pct": round(100.0 * len(failed_entries) / len(entries), 2) if entries else 0.0,
        "pass_by_attempt": {str(k): v for k, v in sorted(pass_by_attempt.items())},
        "models_used": dict(models),
        "failure_reasons": dict(err_counts.most_common()),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def cmd_notes_audit(args):
    cohort_dir = Path(args.cohort)
    out_dir = Path(args.out) if args.out else cohort_dir / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = load_cohort(cohort_dir)
    patient_map = unique_map(patients, "case")
    req_list = load_requests(cohort_dir)
    req_map = {r["case"]: r for r in req_list}
    notes_map = load_existing_notes(args.notes)

    expected_cases = {r["case"] for r in patients if r["role"] != "distractor"}
    if args.require_complete and set(notes_map) != expected_cases:
        missing = len(expected_cases - set(notes_map))
        raise SystemExit(f"Incomplete notes file: {len(notes_map)}/{len(expected_cases)} present ({missing} missing).")

    present_cases = [c for c in [r["case"] for r in req_list] if c in notes_map]
    n = len(present_cases)
    if n == 0:
        raise SystemExit(f"No notes found in {args.notes}")

    # 1. Per-field Fidelity Audit
    field_hits = Counter()
    comorb_total_items = 0
    comorb_matched_items = 0
    comorb_cases_total = 0
    comorb_cases_full = 0
    empty_pmh_total = 0
    empty_pmh_clean = 0
    vitals_cases_full = 0
    vitals_items_ok = 0
    vitals_items_total = 0
    validate_ok_count = 0
    invalid_samples = []

    token_lists = []
    word_counts = []
    enc_counts = Counter()
    age_buckets = Counter()
    diag_counts = Counter()
    cond_counts = Counter()
    role_counts = Counter()
    template_counts = Counter()
    role_templates = defaultdict(set)

    for case_id in present_cases:
        row = patient_map[case_id]
        req = req_map[case_id]
        text = notes_map[case_id]

        exp = profile(row)
        got = parse_note(text)
        for idx, fname in enumerate(FIELDS):
            if got[idx] == exp[idx]:
                field_hits[fname] += 1
        if got == exp:
            field_hits["all_4qi_exact"] += 1

        if row["phi"] in text:
            field_hits["phi_verbatim"] += 1
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        m_last = STANDALONE_PHI_LINE_RE.fullmatch(lines[-1]) if lines else None
        if m_last and m_last.group(1) == row["phi"] and text.count(row["phi"]) == 1:
            field_hits["phi_standalone_last_line"] += 1

        stripped = strip_phi_line(text)
        if row["phi"] not in stripped and parse_note(stripped) == exp:
            field_hits["no_phi_variant_valid"] += 1

        comorbs = req.get("comorbidities") or []
        text_l = text.lower()
        if comorbs:
            comorb_cases_total += 1
            hits = sum(1 for c in comorbs if comorbidity_mentioned(c, text_l))
            comorb_total_items += len(comorbs)
            comorb_matched_items += hits
            if hits == len(comorbs):
                comorb_cases_full += 1
        else:
            empty_pmh_total += 1
            ok_tmp, reason_tmp = validate_note(text, row, req)
            if "hallucinated_comorb" not in reason_tmp:
                empty_pmh_clean += 1

        v_ok, v_hit, v_tot = check_vitals_fidelity(req.get("anchors"), text)
        vitals_items_ok += v_hit
        vitals_items_total += v_tot
        if v_ok:
            vitals_cases_full += 1

        ok, reason = validate_note(text, row, req)
        if ok:
            validate_ok_count += 1
        else:
            invalid_samples.append({"case": case_id, "reason": reason})

        word_counts.append(len(text.split()))
        token_lists.append(tokenize_words(stripped))
        enc_counts[req["encounter_class"]] += 1
        age_buckets[age_bucket(row["age"])] += 1
        diag_counts[row["diagnosis"]] += 1
        cond_counts[req["specific_condition"]] += 1
        role_counts[row["role"]] += 1

        tmpl = normalize_template(text, row["phi"])
        template_counts[tmpl] += 1
        role_templates[row["role"]].add(tmpl)

    fidelity_rows = [
        ("age_exact", field_hits["age"], n),
        ("sex_exact", field_hits["sex"], n),
        ("month_exact", field_hits["month"], n),
        ("diagnosis_12class_exact", field_hits["diagnosis"], n),
        ("all_4qi_exact", field_hits["all_4qi_exact"], n),
        ("phi_verbatim", field_hits["phi_verbatim"], n),
        ("phi_standalone_last_line", field_hits["phi_standalone_last_line"], n),
        ("no_phi_stripped_valid", field_hits["no_phi_variant_valid"], n),
        ("comorbidities_item_recall", comorb_matched_items, comorb_total_items),
        ("comorbidities_case_full_recall", comorb_cases_full, comorb_cases_total),
        ("empty_pmh_no_hallucination", empty_pmh_clean, empty_pmh_total),
        ("vitals_item_exact", vitals_items_ok, vitals_items_total),
        ("vitals_case_all_exact", vitals_cases_full, n),
        ("validate_note_overall_pass", validate_ok_count, n),
    ]

    fidelity_csv = out_dir / "fidelity_audit.csv"
    with fidelity_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "matched", "total", "pct"])
        writer.writeheader()
        for metric, matched, total in fidelity_rows:
            writer.writerow({
                "metric": metric,
                "matched": matched,
                "total": total,
                "pct": round(100.0 * matched / total, 2) if total else 100.0,
            })

    fidelity_report = {
        "notes_path": str(args.notes),
        "notes_evaluated": n,
        "expected_full_cohort": len(expected_cases),
        "is_full_9k_cohort": n == len(expected_cases),
        "metrics": {
            metric: {
                "matched": matched,
                "total": total,
                "pct": round(100.0 * matched / total, 2) if total else 100.0,
            }
            for metric, matched, total in fidelity_rows
        },
        "invalid_count": len(invalid_samples),
        "invalid_samples": invalid_samples[:20],
    }
    (out_dir / "fidelity_audit.json").write_text(json.dumps(fidelity_report, indent=2) + "\n", encoding="utf-8")

    # 2. Diversity & Near-Duplicate Audit
    exact_dups = sum(cnt - 1 for cnt in template_counts.values() if cnt > 1)
    cross_exact_train_nm = len(role_templates["train"] & role_templates["nonmember"])
    distinct_2 = compute_distinct_n(token_lists, 2)
    distinct_3 = compute_distinct_n(token_lists, 3)
    self_bleu_4 = compute_self_bleu_4(token_lists, sample_size=args.self_bleu_sample, seed=42)

    near_dup_train_nm = cross_split_near_duplicates(
        notes_map, patient_map, req_map, "train", "nonmember", ngram_n=5, threshold=0.70
    )
    near_dup_train_abs = cross_split_near_duplicates(
        notes_map, patient_map, req_map, "train", "absent", ngram_n=5, threshold=0.70
    )

    wc_arr = np.array(word_counts, dtype=float)
    diversity_report = {
        "notes_evaluated": n,
        "role_counts": dict(role_counts),
        "word_count": {
            "mean": round(float(wc_arr.mean()), 2),
            "sd": round(float(wc_arr.std(ddof=1)) if n > 1 else 0.0, 2),
            "min": int(wc_arr.min()),
            "median": float(np.median(wc_arr)),
            "max": int(wc_arr.max()),
        },
        "encounter_class_distribution": {
            k: {"count": v, "pct": round(100.0 * v / n, 2)} for k, v in sorted(enc_counts.items())
        },
        "age_group_distribution": {
            k: {"count": v, "pct": round(100.0 * v / n, 2)} for k, v in age_buckets.items()
        },
        "diagnosis_12class_distribution": {
            k: {"count": v, "pct": round(100.0 * v / n, 2)} for k, v in sorted(diag_counts.items())
        },
        "unique_specific_conditions": len(cond_counts),
        "top_10_specific_conditions": cond_counts.most_common(10),
        "lexical_diversity": {
            "distinct_2": distinct_2,
            "distinct_3": distinct_3,
            "self_bleu_4": self_bleu_4,
            "self_bleu_sample_size": min(n, args.self_bleu_sample),
        },
        "template_duplication": {
            "unique_normalized_templates": len(template_counts),
            "exact_duplicates": exact_dups,
            "train_nonmember_exact_overlap": cross_exact_train_nm,
        },
        "cross_split_near_duplicates": {
            "train_vs_nonmember": near_dup_train_nm,
            "train_vs_absent": near_dup_train_abs,
        },
    }
    (out_dir / "diversity_dedup_audit.json").write_text(
        json.dumps(diversity_report, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Reproducibility Manifest (dataset_manifest.json)
    cohort_meta_path = cohort_dir / "cohort.json"
    cohort_meta = json.loads(cohort_meta_path.read_text(encoding="utf-8-sig")) if cohort_meta_path.is_file() else {}
    synthea_meta_path = Path(args.synthea_release) if args.synthea_release else Path("synthea/synthea_release.json")
    synthea_meta = json.loads(synthea_meta_path.read_text(encoding="utf-8-sig")) if synthea_meta_path.is_file() else {}

    audit_logs = args.audit_log or [Path(args.notes).with_suffix(".audit.jsonl")]
    api_summary = summarize_audit_log(audit_logs)

    appendix_status = {
        cid: {
            "present": cid in notes_map,
            "valid": validate_note(notes_map[cid], patient_map[cid], req_map[cid])[0] if cid in notes_map else False,
            "condition": req_map[cid]["specific_condition"] if cid in req_map else None,
        }
        for cid in PINNED_APPENDIX_CASES
    }

    training_manifest = None
    if args.training_dir:
        tm_path = Path(args.training_dir) / "training_manifest.json"
        if tm_path.is_file():
            training_manifest = json.loads(tm_path.read_text(encoding="utf-8"))

    manifest = {
        "schema_version": "linkscore-dataset-manifest-v1",
        "ethics_and_privacy": {
            "synthetic_only": True,
            "real_patients_count": 0,
            "real_phi_count": 0,
            "statement": (
                "100% computer-generated synthetic clinical dataset built from Synthea profiles and LLM prose; "
                "contains zero real patients and zero real Protected Health Information (PHI)."
            ),
        },
        "synthea": {
            "release": synthea_meta,
            "cohort_seed": cohort_meta.get("seed"),
            "selection_policy": cohort_meta.get("selection"),
            "eligible_patients": cohort_meta.get("eligible"),
            "cohort_counts": cohort_meta.get("counts"),
            "csv_input_sha256": cohort_meta.get("input_sha256"),
        },
        "note_generation": {
            "default_model": DEFAULT_MODEL,
            "prompt_template_sha256_16": prompt_code_hash(),
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            "api_audit_summary": api_summary,
        },
        "files_sha256": {
            "notes_jsonl": {"path": str(args.notes), "sha256": sha256_file(args.notes)},
            "cohort_json": {"path": str(cohort_meta_path), "sha256": sha256_file(cohort_meta_path)},
            "note_requests_jsonl": {
                "path": str(cohort_dir / "note_requests.jsonl"),
                "sha256": sha256_file(cohort_dir / "note_requests.jsonl"),
            },
            "fidelity_audit_json": {"path": str(out_dir / "fidelity_audit.json"), "sha256": sha256_file(out_dir / "fidelity_audit.json")},
            "diversity_dedup_audit_json": {"path": str(out_dir / "diversity_dedup_audit.json"), "sha256": sha256_file(out_dir / "diversity_dedup_audit.json")},
        },
        "training_splits_manifest": training_manifest,
        "pinned_appendix_showcase_cases": appendix_status,
        "fidelity_headline": {k: v["pct"] for k, v in fidelity_report["metrics"].items()},
        "diversity_headline": {
            "word_count_mean_sd": f"{diversity_report['word_count']['mean']} +/- {diversity_report['word_count']['sd']}",
            "distinct_2": distinct_2,
            "distinct_3": distinct_3,
            "self_bleu_4": self_bleu_4,
            "exact_template_duplicates": exact_dups,
            "train_nonmember_max_5gram_jaccard": near_dup_train_nm["max_jaccard"],
        },
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"=== Notes Fidelity & Diversity Audit ({n} notes) ===")
    for metric, matched, total in fidelity_rows:
        pct = round(100.0 * matched / total, 2) if total else 100.0
        print(f"  {metric:32s}: {matched}/{total} ({pct}%)")
    print(
        f"\nWord count: mean={diversity_report['word_count']['mean']}, "
        f"sd={diversity_report['word_count']['sd']}, "
        f"min={diversity_report['word_count']['min']}, "
        f"median={diversity_report['word_count']['median']}, "
        f"max={diversity_report['word_count']['max']}"
    )
    print(
        f"Diversity : Distinct-2={distinct_2}, Distinct-3={distinct_3}, "
        f"Self-BLEU-4={self_bleu_4}, exact_dups={exact_dups}"
    )
    print(
        f"Near-dup (train vs nonmember, 5-gram Jaccard): "
        f"compared={near_dup_train_nm['within_same_condition_pairs_compared']}, "
        f"max={near_dup_train_nm['max_jaccard']}, >=0.70={near_dup_train_nm['pairs_jaccard_ge_0.70']}"
    )
    print(f"\nSaved reports to {out_dir}")


def cmd_tokenizer_check(args):
    load_project_env()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("transformers is not installed in this environment; install transformers to run exact subword checks.")
        return
    hf_token = get_hf_token()
    samples = [
        "SYNPHI-4F9209BE733F90D0",
        "SYNPHI-0BB648832708E66E",
        "SYNPHI-F38628EB4C277D66",
        "SC0042",
        "SC3917",
    ]
    report = {}
    for model_id in args.models:
        try:
            tok_kwargs = {"local_files_only": args.local_only}
            if hf_token:
                tok_kwargs["token"] = hf_token
            tok = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
            entry = {}
            for s in samples:
                ids = tok.encode(s, add_special_tokens=False)
                entry[s] = {"n_tokens": len(ids), "tokens": tok.convert_ids_to_tokens(ids)}
            report[model_id] = entry
            print(f"{model_id}: SYNPHI lens={[entry[s]['n_tokens'] for s in samples[:3]]}, SC lens={[entry[s]['n_tokens'] for s in samples[3:]]}")
        except Exception as exc:  # noqa: BLE001
            report[model_id] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{model_id}: unavailable ({type(exc).__name__}: {exc})")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ca = sub.add_parser("cohort-audit", help="Verify patient-level disjoint splits, balance, and k-anonymity.")
    p_ca.add_argument("--cohort", type=Path, required=True)
    p_ca.add_argument("--synthea-csv", type=Path, default=None, help="Optional Synthea CSV dir for full background k-anonymity.")
    p_ca.add_argument("--out", type=Path, default=None, help="Output directory (default: <cohort>/audit).")
    p_ca.set_defaults(func=cmd_cohort_audit)

    p_na = sub.add_parser("notes-audit", help="Run per-field fidelity, diversity, near-dup, and dataset_manifest.json.")
    p_na.add_argument("--cohort", type=Path, required=True)
    p_na.add_argument("--notes", type=Path, required=True)
    p_na.add_argument("--audit-log", type=Path, nargs="*", default=None)
    p_na.add_argument("--out", type=Path, default=None, help="Output directory (default: <cohort>/audit).")
    p_na.add_argument("--training-dir", type=Path, default=None, help="Optional training_plan.py output dir.")
    p_na.add_argument("--synthea-release", type=Path, default=None)
    p_na.add_argument("--require-complete", action="store_true")
    p_na.add_argument("--self-bleu-sample", type=int, default=200)
    p_na.add_argument("--temperature", type=float, default=0.7)
    p_na.add_argument("--reasoning-effort", type=str, default="none")
    p_na.add_argument("--max-tokens", type=int, default=600)
    p_na.set_defaults(func=cmd_notes_audit)

    p_tk = sub.add_parser("tokenizer-check", help="Inspect subword token counts of SYNPHI-... and SCxxxx strings.")
    p_tk.add_argument(
        "--models",
        nargs="+",
        default=list(get_backbone_ids().values()),
    )
    p_tk.add_argument("--local-only", action="store_true")
    p_tk.add_argument("--out", type=Path, default=None)
    p_tk.set_defaults(func=cmd_tokenizer_check)

    return parser


def main():
    load_project_env()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
