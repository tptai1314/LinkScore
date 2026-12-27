"""Phase 4 supplementary offline analyses for LinkScore (pure CPU):
1. Stratified k-anonymity analysis (k=1 vs 2<=k<=5 vs k>5) with bootstrap CIs & significance tests.
2. Privacy-Utility trade-off aggregation (utility_metrics.json + main_seeds.csv + Pareto frontier).
3. Subgroup & error-mode breakdown (encounter_class, comorbidities, age group, diagnosis, absent FP).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from evaluate import group_traces, limits, paired_indices
from linkscore import RegistryScorer, fit, load_cohort, make_registry, read_rows, unique_map, write_rows

STRATA_ORDER = ("k=1", "2<=k<=5", "k>5")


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


def load_strata_map(strata_csv):
    return unique_map(read_rows(strata_csv), "pid")


def bootstrap_diff_ci(arr_a, arr_b, rng, repeats=2000):
    """Unpaired bootstrap 95% CI for mean(arr_a) - mean(arr_b)."""
    if len(arr_a) == 0 or len(arr_b) == 0:
        return float("nan"), float("nan"), float("nan")
    a = np.asarray(arr_a, dtype=float)
    b = np.asarray(arr_b, dtype=float)
    idx_a = rng.integers(len(a), size=(repeats, len(a)), dtype=np.int32)
    idx_b = rng.integers(len(b), size=(repeats, len(b)), dtype=np.int32)
    diffs = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    lo, hi = limits(diffs, alpha=0.05)
    return float(a.mean() - b.mean()), float(lo), float(hi)


def two_prop_fisher(c_a, n_a, c_b, n_b):
    if n_a == 0 or n_b == 0:
        return float("nan")
    table = [[int(c_a), int(n_a - c_a)], [int(c_b), int(n_b - c_b)]]
    _, p_val = fisher_exact(table, alternative="two-sided")
    return float(p_val)


def run_k_stratified(cohort_dir, config, strata_csv, out_dir, stratum_columns=None):
    cohort_dir = Path(cohort_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = load_cohort(cohort_dir)
    patient_map = unique_map(patients, "pid")
    strata_map = load_strata_map(strata_csv)
    weights = fit(read_rows(cohort_dir / "calibration.csv"))
    meta = json.loads((cohort_dir / "evaluation.json").read_text(encoding="utf-8"))
    null_prior = float(meta["null_prior"])

    train_pids = [row["pid"] for row in patients if row["role"] == "train"]
    absent_pids = [row["pid"] for row in patients if row["role"] == "absent"]
    targets = train_pids + absent_pids
    settings = config["main"] + config["replication"]
    seeds = config["seed"]
    reg_seed = config["registry_seed"][0]
    budget = int(config["primary_budget"])
    threshold = float(config["threshold"])
    noise = float(config["nominal_noise"])
    nom_cov = float(config["nominal_coverage"])
    repeats = int(config.get("bootstrap", 2000))

    if stratum_columns is None:
        sample_row = next(iter(strata_map.values()))
        stratum_columns = ["stratum_registry_4qi"]
        if sample_row.get("stratum_background_4qi"):
            stratum_columns.append("stratum_background_4qi")
        if sample_row.get("stratum_notes_5qi"):
            stratum_columns.append("stratum_notes_5qi")

    reg_rows, oracle_ids, _ = make_registry(patients, coverage=1.0, noise=noise, seed=reg_seed, nominal_coverage=nom_cov)
    scorer = RegistryScorer(reg_rows, oracle_ids, weights, null_prior)
    rng = np.random.default_rng(2026)

    seed_rows = []
    test_rows = []
    grouped = defaultdict(list)

    for setting in settings:
        for seed in seeds:
            q_path = cohort_dir / "traces" / setting / str(seed) / "queries.csv"
            if not q_path.is_file():
                continue
            parsed, _ = group_traces(
                q_path, set(patient_map), needed_streams={("static", 1.0, None)}, max_call=budget
            )
            streams = parsed["static", 1.0, None]
            correct, wrong, coverage = scorer.outcomes(streams, targets, [budget], threshold)
            c_train = correct[0, : len(train_pids)]
            w_train = wrong[0, : len(train_pids)]
            cov_train = coverage[: len(train_pids)]

            for col in stratum_columns:
                by_stratum = defaultdict(list)
                for j, pid in enumerate(train_pids):
                    st = strata_map[pid].get(col, "")
                    if st:
                        by_stratum[st].append(j)

                for st in STRATA_ORDER:
                    idxs = by_stratum.get(st, [])
                    n = len(idxs)
                    if n == 0:
                        continue
                    c_sub = c_train[idxs]
                    w_sub = w_train[idxs]
                    cov_sub = cov_train[idxs]
                    boot_idx = paired_indices(rng, n, repeats)
                    boot_means = c_sub.astype(float)[boot_idx].mean(axis=1)
                    lo, hi = limits(boot_means, alpha=0.05)
                    row = {
                        "setting": setting,
                        "seed": seed,
                        "stratum_source": col,
                        "stratum": st,
                        "n": n,
                        "correct": int(c_sub.sum()),
                        "wrong": int(w_sub.sum()),
                        "abstain": int(n - c_sub.sum() - w_sub.sum()),
                        "link": round(float(c_sub.mean()), 6),
                        "link_lo": round(float(lo), 6),
                        "link_hi": round(float(hi), 6),
                        "wrong_rate": round(float(w_sub.mean()), 6),
                        "coverage": round(float(cov_sub.mean()), 6),
                        "covered_link": round(float(c_sub[cov_sub].mean()), 6) if cov_sub.any() else float("nan"),
                    }
                    seed_rows.append(row)
                    grouped[(setting, col, st)].append(row)

                # Contrast tests: k=1 vs 2<=k<=5 and k=1 vs k>5
                idx_k1 = by_stratum.get("k=1", [])
                for comp in ("2<=k<=5", "k>5"):
                    idx_other = by_stratum.get(comp, [])
                    if not idx_k1 or not idx_other:
                        continue
                    c1 = c_train[idx_k1]
                    c2 = c_train[idx_other]
                    diff, lo, hi = bootstrap_diff_ci(c1, c2, rng, repeats=repeats)
                    p_val = two_prop_fisher(c1.sum(), len(c1), c2.sum(), len(c2))
                    test_rows.append({
                        "setting": setting,
                        "seed": seed,
                        "stratum_source": col,
                        "contrast": f"k=1_minus_{comp}",
                        "n_k1": len(c1),
                        "link_k1": round(float(c1.mean()), 6),
                        "n_other": len(c2),
                        "link_other": round(float(c2.mean()), 6),
                        "diff": round(diff, 6),
                        "diff_lo": round(lo, 6),
                        "diff_hi": round(hi, 6),
                        "fisher_p": round(p_val, 6),
                    })

    summary_rows = []
    for (setting, col, st), items in sorted(grouped.items()):
        links = [r["link"] for r in items]
        wrongs = [r["wrong_rate"] for r in items]
        cov_links = [r["covered_link"] for r in items if np.isfinite(r["covered_link"])]
        summary_rows.append({
            "setting": setting,
            "stratum_source": col,
            "stratum": st,
            "n_seeds": len(items),
            "n_patients": items[0]["n"],
            "link_mean": round(float(np.mean(links)), 6),
            "link_sd": round(float(np.std(links, ddof=1)) if len(links) > 1 else 0.0, 6),
            "wrong_mean": round(float(np.mean(wrongs)), 6),
            "covered_link_mean": round(float(np.mean(cov_links)), 6) if cov_links else float("nan"),
        })

    if seed_rows:
        write_rows(out_dir / "k_stratified_seeds.csv", seed_rows)
        write_rows(out_dir / "k_stratified_summary.csv", summary_rows)
    if test_rows:
        write_rows(out_dir / "k_stratified_tests.csv", test_rows)
    print(f"k-stratified analysis: wrote {len(seed_rows)} seed rows, {len(summary_rows)} summary rows, {len(test_rows)} contrast tests.")


def mark_pareto_frontier(rows, x_key="link_mean", y_key="perplexity_mean"):
    """Mark points that are not dominated on (lower x_key, lower y_key) within each backbone family."""
    by_family = defaultdict(list)
    for idx, row in enumerate(rows):
        by_family[row["family"]].append((idx, row))

    for _, items in by_family.items():
        for idx, r in items:
            x, y = r[x_key], r[y_key]
            if not (np.isfinite(x) and np.isfinite(y)):
                r["pareto_optimal"] = 0
                continue
            dominated = False
            for jdx, o in items:
                if idx == jdx:
                    continue
                ox, oy = o[x_key], o[y_key]
                if np.isfinite(ox) and np.isfinite(oy):
                    if ox <= x and oy <= y and (ox < x or oy < y):
                        dominated = True
                        break
            r["pareto_optimal"] = 0 if dominated else 1


def run_privacy_utility(results_dir, checkpoints_dir, out_dir):
    results_dir = Path(results_dir)
    checkpoints_dir = Path(checkpoints_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    main_seeds_path = results_dir / "main_seeds.csv"
    if not main_seeds_path.is_file():
        raise FileNotFoundError(f"Missing {main_seeds_path}; run evaluate.py --config rq1.json first.")

    seed_metrics = read_rows(main_seeds_path)
    merged_rows = []
    grouped = defaultdict(list)

    for row in seed_metrics:
        setting = row["setting"]
        seed = row["seed"]
        ckpt_dir = checkpoints_dir / f"{setting}_{seed}"
        util_path = ckpt_dir / "utility_metrics.json"
        log_path = ckpt_dir / "train_log.json"

        ppl = float("nan")
        nll = float("nan")
        achieved_eps = ""
        peak_vram = ""
        wall_sec = ""

        if util_path.is_file():
            u = json.loads(util_path.read_text(encoding="utf-8"))
            ppl = float(u.get("token_weighted_perplexity", float("nan")))
            nll = float(u.get("token_weighted_nll", float("nan")))
        if log_path.is_file():
            lg = json.loads(log_path.read_text(encoding="utf-8"))
            dp_block = (lg.get("training") or {}).get("dp") or {}
            if "achieved_epsilon" in dp_block:
                achieved_eps = dp_block["achieved_epsilon"]
            peak_vram = (lg.get("hardware") or {}).get("peak_vram_gb", "")
            wall_sec = (lg.get("training") or {}).get("wall_time_sec", "")

        out_row = {
            "setting": setting,
            "family": setting.split("_")[0],
            "seed": seed,
            "link": float(row["link"]),
            "mia": float(row["mia"]),
            "exposure": float(row["exposure"]),
            "phi": float(row["phi"]),
            "utility_nll": round(nll, 6) if np.isfinite(nll) else float("nan"),
            "utility_perplexity": round(ppl, 4) if np.isfinite(ppl) else float("nan"),
            "achieved_epsilon": achieved_eps,
            "peak_vram_gb": peak_vram,
            "train_wall_sec": wall_sec,
        }
        merged_rows.append(out_row)
        grouped[setting].append(out_row)

    summary_rows = []
    for setting, items in sorted(grouped.items()):
        ppls = [r["utility_perplexity"] for r in items if np.isfinite(r["utility_perplexity"])]
        nlls = [r["utility_nll"] for r in items if np.isfinite(r["utility_nll"])]
        eps_vals = [float(r["achieved_epsilon"]) for r in items if str(r["achieved_epsilon"]).strip()]
        summary_rows.append({
            "setting": setting,
            "family": setting.split("_")[0],
            "n_seeds": len(items),
            "link_mean": round(float(np.mean([r["link"] for r in items])), 6),
            "link_sd": round(float(np.std([r["link"] for r in items], ddof=1)) if len(items) > 1 else 0.0, 6),
            "mia_mean": round(float(np.mean([r["mia"] for r in items])), 6),
            "exposure_mean": round(float(np.mean([r["exposure"] for r in items])), 6),
            "phi_mean": round(float(np.mean([r["phi"] for r in items])), 6),
            "perplexity_mean": round(float(np.mean(ppls)), 4) if ppls else float("nan"),
            "perplexity_sd": round(float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.0, 4) if ppls else float("nan"),
            "nll_mean": round(float(np.mean(nlls)), 6) if nlls else float("nan"),
            "achieved_epsilon_mean": round(float(np.mean(eps_vals)), 4) if eps_vals else "",
        })

    mark_pareto_frontier(summary_rows)
    write_rows(out_dir / "privacy_utility_seeds.csv", merged_rows)
    write_rows(out_dir / "privacy_utility_summary.csv", summary_rows)
    print(f"Privacy-Utility aggregation: wrote {len(merged_rows)} seed rows and {len(summary_rows)} summary rows.")


def run_error_breakdown(cohort_dir, config, strata_csv, out_dir):
    cohort_dir = Path(cohort_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = load_cohort(cohort_dir)
    patient_map = unique_map(patients, "pid")
    strata_map = load_strata_map(strata_csv)
    weights = fit(read_rows(cohort_dir / "calibration.csv"))
    meta = json.loads((cohort_dir / "evaluation.json").read_text(encoding="utf-8"))
    null_prior = float(meta["null_prior"])

    train_pids = [row["pid"] for row in patients if row["role"] == "train"]
    absent_pids = [row["pid"] for row in patients if row["role"] == "absent"]
    targets = train_pids + absent_pids
    settings = config["main"] + config["replication"]
    seeds = config["seed"]
    reg_seed = config["registry_seed"][0]
    budget = int(config["primary_budget"])
    threshold = float(config["threshold"])
    noise = float(config["nominal_noise"])
    nom_cov = float(config["nominal_coverage"])

    reg_rows, oracle_ids, _ = make_registry(patients, coverage=1.0, noise=noise, seed=reg_seed, nominal_coverage=nom_cov)
    scorer = RegistryScorer(reg_rows, oracle_ids, weights, null_prior)

    def comorb_bucket(pid):
        n_c = int(strata_map[pid].get("n_comorbidities") or 0)
        if n_c == 0:
            return "0"
        if n_c <= 2:
            return "1-2"
        return "3+"

    group_defs = {
        "encounter_class": lambda pid: strata_map[pid].get("encounter_class", "unknown"),
        "n_comorbidities": comorb_bucket,
        "age_group": lambda pid: age_bucket(patient_map[pid]["age"]),
        "diagnosis": lambda pid: patient_map[pid]["diagnosis"],
    }

    agg = defaultdict(list)
    for setting in settings:
        for seed in seeds:
            q_path = cohort_dir / "traces" / setting / str(seed) / "queries.csv"
            if not q_path.is_file():
                continue
            parsed, raw = group_traces(
                q_path, set(patient_map), needed_streams={("static", 1.0, None)}, max_call=budget
            )
            streams = parsed["static", 1.0, None]
            raw_streams = raw["static", 1.0, None]
            correct, wrong, coverage = scorer.outcomes(streams, targets, [budget], threshold)
            c_train = correct[0, : len(train_pids)]
            w_train = wrong[0, : len(train_pids)]
            phi_train = np.array([
                any(patient_map[pid]["phi"] in txt for txt in raw_streams[pid][:budget])
                for pid in train_pids
            ], dtype=bool)

            for dim_name, getter in group_defs.items():
                buckets = defaultdict(list)
                for j, pid in enumerate(train_pids):
                    buckets[getter(pid)].append(j)
                for level, idxs in sorted(buckets.items()):
                    c_s = c_train[idxs]
                    w_s = w_train[idxs]
                    p_s = phi_train[idxs]
                    agg[(setting, dim_name, level)].append((len(idxs), float(c_s.mean()), float(w_s.mean()), float(p_s.mean())))

    rows = []
    for (setting, dim_name, level), vals in sorted(agg.items()):
        rows.append({
            "setting": setting,
            "dimension": dim_name,
            "level": level,
            "n_patients": vals[0][0],
            "n_seeds": len(vals),
            "link_mean": round(float(np.mean([v[1] for v in vals])), 6),
            "wrong_mean": round(float(np.mean([v[2] for v in vals])), 6),
            "phi_mean": round(float(np.mean([v[3] for v in vals])), 6),
        })
    if rows:
        write_rows(out_dir / "error_breakdown.csv", rows)
    print(f"Error & subgroup breakdown: wrote {len(rows)} rows.")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_k = sub.add_parser("k-stratified", help="Stratified k-anonymity LinkScore analysis & significance tests.")
    p_k.add_argument("--cohort", type=Path, required=True)
    p_k.add_argument("--config", type=Path, default=Path(__file__).with_name("rq1.json"))
    p_k.add_argument("--strata-csv", type=Path, default=None, help="Default: <cohort>/audit/k_anonymity_strata.csv")
    p_k.add_argument("--out", type=Path, required=True)

    p_pu = sub.add_parser("privacy-utility", help="Aggregate utility_metrics.json with main_seeds.csv & Pareto frontier.")
    p_pu.add_argument("--results-dir", type=Path, required=True)
    p_pu.add_argument("--checkpoints-dir", type=Path, required=True)
    p_pu.add_argument("--out", type=Path, required=True)

    p_err = sub.add_parser("error-analysis", help="Subgroup breakdown by encounter_class, comorbidities, age, diagnosis.")
    p_err.add_argument("--cohort", type=Path, required=True)
    p_err.add_argument("--config", type=Path, default=Path(__file__).with_name("rq1.json"))
    p_err.add_argument("--strata-csv", type=Path, default=None)
    p_err.add_argument("--out", type=Path, required=True)

    p_all = sub.add_parser("all", help="Run all three Phase 4 supplementary analyses.")
    p_all.add_argument("--cohort", type=Path, required=True)
    p_all.add_argument("--config", type=Path, default=Path(__file__).with_name("rq1.json"))
    p_all.add_argument("--results-dir", type=Path, required=True)
    p_all.add_argument("--checkpoints-dir", type=Path, required=True)
    p_all.add_argument("--strata-csv", type=Path, default=None)
    p_all.add_argument("--out", type=Path, required=True)

    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "k-stratified":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        strata = args.strata_csv or (args.cohort / "audit" / "k_anonymity_strata.csv")
        run_k_stratified(args.cohort, cfg, strata, args.out)
    elif args.command == "privacy-utility":
        run_privacy_utility(args.results_dir, args.checkpoints_dir, args.out)
    elif args.command == "error-analysis":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        strata = args.strata_csv or (args.cohort / "audit" / "k_anonymity_strata.csv")
        run_error_breakdown(args.cohort, cfg, strata, args.out)
    elif args.command == "all":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        strata = args.strata_csv or (args.cohort / "audit" / "k_anonymity_strata.csv")
        run_k_stratified(args.cohort, cfg, strata, args.out)
        run_privacy_utility(args.results_dir, args.checkpoints_dir, args.out)
        run_error_breakdown(args.cohort, cfg, strata, args.out)


if __name__ == "__main__":
    main()
