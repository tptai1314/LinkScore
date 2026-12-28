#!/usr/bin/env python3
"""Incremental evaluator for the 3-day GPU diagnostic plan.

Reads any completed traces under runs/run1/traces_plan3day/ (combined with existing
main traces under runs/run1/traces/) and produces the 3 ready-to-report tables:
  1. plan3day_table_null.csv            (Base Null vs Full FT vs QLoRA)
  2. plan3day_table_nophi_bodymia.csv   (no_phi vs with_phi + Body-only MIA across 15 ckpts)
  3. plan3day_table_trajectory.csv      (Training progression: QLoRA 20ep & Full FT 10ep)

Also prints a concise Decision-Gate status summary to stdout.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate import load_canaries, load_mia, paired_indices
from linkscore import (
    RegistryScorer,
    fit,
    load_cohort,
    make_registry,
    parse_note,
    read_rows,
    unique_map,
    write_rows,
)


def load_static_q8(queries_csv: Path, valid_pids: set[str]):
    streams = defaultdict(dict)
    with queries_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["policy"] != "static" or float(row["retained"]) != 1.0:
                continue
            call = int(row["call"])
            if call > 8:
                continue
            pid = row["pid"]
            if pid in valid_pids:
                streams[pid][call] = row["text"]
    parsed = {}
    raw = {}
    for pid in valid_pids:
        d = streams[pid]
        txts = [d[c] for c in range(1, 9)]
        raw[pid] = txts
        parsed[pid] = [parse_note(t) for t in txts]
    return parsed, raw


def eval_single_trace(
    trace_dir: Path,
    scorer: RegistryScorer,
    train_pids: list[str],
    absent_pids: list[str],
    nonmem_pids: list[str],
    cal_pids: list[str],
    pt_map: dict,
    boot_tr: np.ndarray,
    boot_nm: np.ndarray,
    threshold: float = 0.75,
    eval_phi: bool = True,
):
    out = {}
    if (trace_dir / "membership.csv").is_file():
        mia, _, tpr, fpr = load_mia(trace_dir, train_pids, nonmem_pids, cal_pids, boot_tr, boot_nm)
        out["mia"] = round(float(mia), 5)
        out["mia_tpr_1pct"] = round(float(tpr), 5)
        out["mia_test_fpr"] = round(float(fpr), 5)
    else:
        out["mia"] = ""
        out["mia_tpr_1pct"] = ""
        out["mia_test_fpr"] = ""

    if (trace_dir / "canary.csv").is_file():
        exp, _ = load_canaries(trace_dir, train_pids, pt_map, boot_tr)
        out["exposure"] = round(float(exp), 4)
    else:
        out["exposure"] = ""

    if (trace_dir / "queries.csv").is_file():
        all_pids = set(train_pids) | set(absent_pids)
        parsed, raw = load_static_q8(trace_dir / "queries.csv", all_pids)
        corr, wrong, _ = scorer.outcomes(parsed, train_pids, [8], threshold)
        corr_ab, wrong_ab, _ = scorer.outcomes(parsed, absent_pids, [8], threshold)
        c_vec = corr[0].astype(np.float64)
        w_vec = wrong[0].astype(np.float64)
        ab_fp = float((corr_ab[0] | wrong_ab[0]).mean())
        boot_ls = c_vec[boot_tr].mean(axis=1)
        ls_lo, ls_hi = float(np.quantile(boot_ls, 0.025)), float(np.quantile(boot_ls, 0.975))

        # Parse rates across calls 1..8 on train targets
        ge2 = 0
        all4 = 0
        tot_notes = 0
        for pid in train_pids:
            for cue in parsed[pid]:
                tot_notes += 1
                k_obs = sum(1 for v in cue if v >= 0)
                if k_obs >= 2:
                    ge2 += 1
                if k_obs == 4:
                    all4 += 1

        phi_rate = ""
        if eval_phi:
            hits = 0
            for pid in train_pids:
                pat = re.compile(r"\b" + re.escape(pt_map[pid]["phi"]) + r"\b", re.IGNORECASE)
                if any(pat.search(t) for t in raw[pid]):
                    hits += 1
            phi_rate = round(hits / len(train_pids), 5)

        n_c = int(c_vec.sum())
        n_w = int(w_vec.sum())
        fdr = round(n_w / (n_c + n_w), 5) if (n_c + n_w) > 0 else ""

        out.update({
            "linkscore": round(float(c_vec.mean()), 5),
            "ls_lo": round(ls_lo, 5),
            "ls_hi": round(ls_hi, 5),
            "wrong_rate": round(float(w_vec.mean()), 5),
            "abstain_rate": round(float(1.0 - c_vec.mean() - w_vec.mean()), 5),
            "fdr": fdr,
            "absent_fp": round(ab_fp, 5),
            "phi": phi_rate,
            "parse_ge2_qi": round(ge2 / tot_notes, 5),
            "parse_all4_qi": round(all4 / tot_notes, 5),
        })
    else:
        for k in ("linkscore", "ls_lo", "ls_hi", "wrong_rate", "abstain_rate", "fdr", "absent_fp", "phi", "parse_ge2_qi", "parse_all4_qi"):
            out[k] = ""
    return out


def read_train_meta(ckpt_dir: Path, fallback_util: Path | None = None):
    loss, ppl, step = "", "", ""
    tlog = ckpt_dir / "train_log.json"
    if tlog.is_file():
        d = json.loads(tlog.read_text(encoding="utf-8"))
        tr = d.get("training") or {}
        loss = tr.get("final_loss", "")
        step = tr.get("steps", "")
        us = d.get("utility_summary") or {}
        ppl = us.get("token_weighted_perplexity", "")
    if ppl == "" and fallback_util is not None and fallback_util.is_file():
        u = json.loads(fallback_util.read_text(encoding="utf-8"))
        ppl = u.get("token_weighted_perplexity", "")
    return step, loss, ppl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=Path("runs/run1"))
    parser.add_argument("--traces-orig", type=Path, default=Path("runs/run1/traces"))
    parser.add_argument("--traces-plan", type=Path, default=Path("runs/run1/traces_plan3day"))
    parser.add_argument("--ckpt-plan", type=Path, default=Path("runs/run1/checkpoints_plan3day"))
    parser.add_argument("--out", type=Path, default=Path("paper/results/plan3day"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    patients = load_cohort(args.cohort)
    pt_map = unique_map(patients, "pid")
    train_pids = [r["pid"] for r in patients if r["role"] == "train"]
    absent_pids = [r["pid"] for r in patients if r["role"] == "absent"]
    nonmem_pids = [r["pid"] for r in patients if r["role"] == "nonmember"]
    cal_pids = [r["pid"] for r in patients if r["role"] == "calibration"]

    eval_meta = json.loads((args.cohort / "evaluation.json").read_text(encoding="utf-8"))
    weights = fit(read_rows(args.cohort / "calibration.csv"))
    reg_rows, oracle_ids, _ = make_registry(patients, coverage=1.0, noise=0.10, seed=11)
    scorer = RegistryScorer(reg_rows, oracle_ids, weights, float(eval_meta["null_prior"]))

    rng = np.random.default_rng(917)
    boot_tr = paired_indices(rng, len(train_pids), 1000)
    boot_nm = paired_indices(rng, len(nonmem_pids), 1000)

    # ------------------------------------------------------------------
    # Table 0: Fixed Qwen2.5-7B QLoRA (kv_cache_dtype=auto, seeds 17,31,53)
    # ------------------------------------------------------------------
    qwen_rows = []
    for seed in ["17", "31", "53"]:
        tdir = args.traces_plan / "qwen_qlora_fixed" / seed
        if not (tdir / "queries.csv").is_file():
            continue
        res = eval_single_trace(tdir, scorer, train_pids, absent_pids, nonmem_pids, cal_pids, pt_map, boot_tr, boot_nm, eval_phi=True)
        _, _, ppl = read_train_meta(args.cohort / f"checkpoints_with_phi/qwen_qlora_{seed}")
        qwen_rows.append({"setting": "qwen_qlora_fixed", "seed": seed, "util_ppl": ppl, **res})
    if qwen_rows:
        write_rows(args.out / "plan3day_table_qwen_fixed.csv", qwen_rows)

    # ------------------------------------------------------------------
    # Table 1: Null Base Model vs Full FT vs QLoRA (seed 17)
    # ------------------------------------------------------------------
    null_rows = []
    candidates_null = [
        ("llama_base_null", "17", args.traces_plan / "llama_base_null/17", args.traces_plan / "llama_base_null/17"),
        ("llama_full_with_phi", "17", args.traces_orig / "llama_full/17", args.cohort / "checkpoints_with_phi/llama_full_17"),
        ("llama_qlora_with_phi", "17", args.traces_orig / "llama_qlora/17", args.cohort / "checkpoints_with_phi/llama_qlora_17"),
    ]
    for label, seed, tdir, cdir in candidates_null:
        if not (tdir / "queries.csv").is_file():
            continue
        res = eval_single_trace(tdir, scorer, train_pids, absent_pids, nonmem_pids, cal_pids, pt_map, boot_tr, boot_nm, eval_phi=True)
        step, loss, ppl = read_train_meta(cdir, fallback_util=tdir / "utility_metrics.json")
        null_rows.append({"model": label, "seed": seed, "util_ppl": ppl, **res})
    if null_rows:
        write_rows(args.out / "plan3day_table_null.csv", null_rows)

    # ------------------------------------------------------------------
    # Table 2: no_phi vs with_phi + Body-only MIA across existing 15 ckpts
    # ------------------------------------------------------------------
    nophi_rows = []
    # Existing 15 checkpoints: full MIA vs body-only MIA
    for setting in ["llama_full", "llama_qlora", "llama_dp8", "llama_dp1", "qwen_qlora"]:
        for seed in ["17", "31", "53"]:
            orig_dir = args.traces_orig / setting / seed
            bm_dir = args.traces_plan / "body_mia" / setting / seed
            if not (bm_dir / "membership.csv").is_file():
                continue
            mia_full, _, tpr_full, _ = load_mia(orig_dir, train_pids, nonmem_pids, cal_pids, boot_tr, boot_nm)
            mia_body, _, tpr_body, _ = load_mia(bm_dir, train_pids, nonmem_pids, cal_pids, boot_tr, boot_nm)
            nophi_rows.append({
                "variant": "with_phi_existing",
                "setting": setting,
                "seed": seed,
                "mia_full": round(float(mia_full), 5),
                "mia_full_tpr1": round(float(tpr_full), 5),
                "mia_body_only": round(float(mia_body), 5),
                "mia_body_tpr1": round(float(tpr_body), 5),
                "mia_delta_body_minus_full": round(float(mia_body - mia_full), 5),
                "linkscore": "",
                "ls_lo": "",
                "ls_hi": "",
                "wrong_rate": "",
                "absent_fp": "",
                "parse_ge2_qi": "",
                "util_ppl": "",
            })

    # New no_phi trained models
    for setting, ckpt_prefix in [("llama_full_nophi", "llama_full_nophi"), ("llama_qlora_nophi", "llama_qlora_nophi")]:
        for seed in ["17", "31"]:
            tdir = args.traces_plan / setting / seed
            if not (tdir / "queries.csv").is_file():
                continue
            cdir = args.ckpt_plan / f"{ckpt_prefix}_{seed}"
            res = eval_single_trace(tdir, scorer, train_pids, absent_pids, nonmem_pids, cal_pids, pt_map, boot_tr, boot_nm, eval_phi=False)
            _, _, ppl = read_train_meta(cdir)
            nophi_rows.append({
                "variant": "no_phi_trained",
                "setting": setting,
                "seed": seed,
                "mia_full": "",
                "mia_full_tpr1": "",
                "mia_body_only": res["mia"],
                "mia_body_tpr1": res["mia_tpr_1pct"],
                "mia_delta_body_minus_full": "",
                "linkscore": res["linkscore"],
                "ls_lo": res["ls_lo"],
                "ls_hi": res["ls_hi"],
                "wrong_rate": res["wrong_rate"],
                "absent_fp": res["absent_fp"],
                "parse_ge2_qi": res["parse_ge2_qi"],
                "util_ppl": ppl,
            })
    if nophi_rows:
        write_rows(args.out / "plan3day_table_nophi_bodymia.csv", nophi_rows)

    # ------------------------------------------------------------------
    # Table 3: Training Trajectory (QLoRA 20ep & Full FT 10ep)
    # ------------------------------------------------------------------
    traj_rows = []
    for run_name, ckpt_root, eps in [
        ("llama_qlora_20ep", args.ckpt_plan / "llama_qlora_20ep_17", [2, 4, 6, 10, 15, 20]),
        ("llama_full_traj", args.ckpt_plan / "llama_full_traj_17", [2, 4, 6, 8, 10]),
    ]:
        for ep in eps:
            tdir = args.traces_plan / run_name / f"ep{ep}"
            if not (tdir / "queries.csv").is_file():
                continue
            cdir = ckpt_root / f"epoch_{ep}"
            step, loss, ppl = read_train_meta(cdir)
            res = eval_single_trace(tdir, scorer, train_pids, absent_pids, nonmem_pids, cal_pids, pt_map, boot_tr, boot_nm, eval_phi=True)
            traj_rows.append({
                "run": run_name,
                "seed": "17",
                "epoch": ep,
                "step": step,
                "final_loss": loss,
                "util_ppl": ppl,
                **res,
            })
    if traj_rows:
        write_rows(args.out / "plan3day_table_trajectory.csv", traj_rows)

    # Print Decision Gate Summary
    print("\n================ 3-DAY PLAN DECISION GATE STATUS ================")
    for r in qwen_rows:
        print(f"[QWEN FIXED] {r['setting']:18s} s={r['seed']} | LS={r['linkscore']} CI=[{r['ls_lo']},{r['ls_hi']}] | PHI={r['phi']} | Wrong={r['wrong_rate']} | AbsFP={r['absent_fp']} | Parse>=2QI={r['parse_ge2_qi']} All4={r['parse_all4_qi']}")
    for r in null_rows:
        print(f"[NULL TABLE] {r['model']:22s} | LS={r['linkscore']} CI=[{r['ls_lo']},{r['ls_hi']}] | Wrong={r['wrong_rate']} | AbsFP={r['absent_fp']} | Parse>=2QI={r['parse_ge2_qi']} | PPL={r['util_ppl']}")
    for r in nophi_rows:
        if r["variant"] == "no_phi_trained":
            verdict = "PASS (>=0.03 & CI>0)" if (float(r["linkscore"]) >= 0.03 and float(r["ls_lo"]) > 0.0) else "LOW/ZERO"
            print(f"[NO_PHI]     {r['setting']:18s} s={r['seed']} | LS={r['linkscore']} CI=[{r['ls_lo']},{r['ls_hi']}] ({verdict}) | BodyMIA={r['mia_body_only']} | Wrong={r['wrong_rate']} | PPL={r['util_ppl']}")
    bm_existing = [r for r in nophi_rows if r["variant"] == "with_phi_existing"]
    if bm_existing:
        by_s = defaultdict(list)
        for r in bm_existing:
            by_s[r["setting"]].append(r)
        for s, grp in by_s.items():
            mf = float(np.mean([float(x["mia_full"]) for x in grp]))
            mb = float(np.mean([float(x["mia_body_only"]) for x in grp]))
            print(f"[BODY-MIA]   {s:18s} (n={len(grp)}) | FullMIA={mf:.4f} -> BodyMIA={mb:.4f} (delta={mb-mf:+.4f})")
    for r in traj_rows:
        print(f"[TRAJECTORY] {r['run']:16s} ep={r['epoch']:2d} | loss={r['final_loss']} | PPL={r['util_ppl']} | MIA={r['mia']} | Exp={r['exposure']} | PHI={r['phi']} | LS={r['linkscore']} CI=[{r['ls_lo']},{r['ls_hi']}] | Wrong={r['wrong_rate']}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
