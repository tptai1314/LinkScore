#!/usr/bin/env python3
"""Run the 4 CPU-only diagnostic analyses from the 3-day strengthening plan on existing traces.

Analyses (all run locally on paper/results + runs/run1/traces/*/*/queries.csv):
  1. Reliability diagram & Brier score of posterior p_hat (per-bin calibration + ECE + Brier).
  2. Parser success rates by setting (>=1, >=2, >=3, 4 QIs; per-field obs & exact match; word count).
  3. Stronger multi-call aggregation: additive log-likelihood ratio (Sum-LLR) vs Max-posterior
     across q = 1, 2, 4, 8, 16, 32 (under conditional independence across calls).
  4. Fixed-precision threshold calibration (50/50 patient split): select h on half A for
     target precision 50% and 80%, evaluate LinkScore/Precision/Wrong/AbsentFP on held-out half B.

Outputs are written cleanly to <out>/cpu_*.csv (default: paper/results/plan3day/).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from linkscore import (
    FIELDS,
    RegistryScorer,
    comparisons,
    fit,
    load_cohort,
    make_registry,
    parse_note,
    profile,
    read_rows,
    unique_map,
    write_rows,
)

SETTINGS = ["llama_full", "llama_qlora", "llama_dp8", "llama_dp1", "qwen_qlora"]
SEEDS = [17, 31, 53]


def load_static_texts(queries_csv: Path, max_call: int, valid_pids: set[str]):
    """Load only static retained=1.0 rows up to max_call for valid_pids."""
    streams = defaultdict(dict)
    with queries_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["policy"] != "static":
                continue
            if float(row["retained"]) != 1.0:
                continue
            call = int(row["call"])
            if call > max_call:
                continue
            pid = row["pid"]
            if pid in valid_pids:
                streams[pid][call] = row["text"]
    out = {}
    for pid in valid_pids:
        d = streams[pid]
        out[pid] = [d[c] for c in range(1, max_call + 1)]
    return out


class FastRegistryTables:
    """Precomputed exact Fellegi-Sunter LLR lookup tables for ultra-fast Sum-LLR & Max scoring."""

    def __init__(self, reg_rows: np.ndarray, oracle_ids: list[str], weights: np.ndarray, null_prior: float):
        self.reg_rows = np.asarray(reg_rows, dtype=np.int16)
        self.ids = tuple(oracle_ids)
        self.n_reg = len(oracle_ids)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.row_logprior = float(np.log((1.0 - null_prior) / self.n_reg))
        self.null_logprior = float(np.log(null_prior))

        # Precompute lookup tables for each field value
        # age: -1..90 -> index a + 1 (size 92)
        self.w_age = np.zeros((92, self.n_reg), dtype=np.float64)
        self.obs_age = np.zeros((92, self.n_reg), dtype=np.bool_)
        reg_age = self.reg_rows[:, 0]
        for a in range(-1, 91):
            obs = (a >= 0) & (reg_age >= 0)
            eq = obs & (reg_age == a)
            near = obs & (~eq) & (np.abs(reg_age - a) <= 2)
            flags = np.where(obs, np.where(eq, 1, np.where(near, 3, 2)), 0)
            self.w_age[a + 1] = self.weights[0, flags]
            self.obs_age[a + 1] = obs

        # sex: -1..1 -> index s + 1 (size 3)
        self.w_sex = np.zeros((3, self.n_reg), dtype=np.float64)
        self.obs_sex = np.zeros((3, self.n_reg), dtype=np.bool_)
        reg_sex = self.reg_rows[:, 1]
        for s in range(-1, 2):
            obs = (s >= 0) & (reg_sex >= 0)
            flags = np.where(obs, np.where(reg_sex == s, 1, 2), 0)
            self.w_sex[s + 1] = self.weights[1, flags]
            self.obs_sex[s + 1] = obs

        # month: -1..11 -> index m + 1 (size 13)
        self.w_month = np.zeros((13, self.n_reg), dtype=np.float64)
        self.obs_month = np.zeros((13, self.n_reg), dtype=np.bool_)
        reg_mon = self.reg_rows[:, 2]
        for m in range(-1, 12):
            obs = (m >= 0) & (reg_mon >= 0)
            flags = np.where(obs, np.where(reg_mon == m, 1, 2), 0)
            self.w_month[m + 1] = self.weights[2, flags]
            self.obs_month[m + 1] = obs

        # diagnosis: -1..11 -> index d + 1 (size 13)
        self.w_diag = np.zeros((13, self.n_reg), dtype=np.float64)
        self.obs_diag = np.zeros((13, self.n_reg), dtype=np.bool_)
        reg_diag = self.reg_rows[:, 3]
        for d in range(-1, 12):
            obs = (d >= 0) & (reg_diag >= 0)
            flags = np.where(obs, np.where(reg_diag == d, 1, 2), 0)
            self.w_diag[d + 1] = self.weights[3, flags]
            self.obs_diag[d + 1] = obs

        self.single_cache: dict[tuple[int, int, int, int], tuple[float, tuple[int, ...]]] = {}

    def call_llr_and_obs(self, cue: tuple[int, int, int, int]):
        a, s, m, d = cue
        llr = self.w_age[a + 1] + self.w_sex[s + 1] + self.w_month[m + 1] + self.w_diag[d + 1]
        obs_cnt = (
            self.obs_age[a + 1].astype(np.int8)
            + self.obs_sex[s + 1].astype(np.int8)
            + self.obs_month[m + 1].astype(np.int8)
            + self.obs_diag[d + 1].astype(np.int8)
        )
        return llr, obs_cnt

    def score_single(self, cue: tuple[int, int, int, int]) -> tuple[float, tuple[int, ...]]:
        res = self.single_cache.get(cue)
        if res is not None:
            return res
        llr, obs_cnt = self.call_llr_and_obs(cue)
        logw = llr + self.row_logprior
        total = np.logaddexp(self.null_logprior, logsumexp(logw))
        eligible = obs_cnt >= 2
        if eligible.any():
            best = logw[eligible].max()
            if best > self.null_logprior:
                idxs = np.flatnonzero(eligible & np.isclose(logw, best, rtol=0.0, atol=1e-12))
                res = (float(np.exp(best - total)), tuple(int(i) for i in idxs[:2]))
            else:
                res = (0.0, ())
        else:
            res = (0.0, ())
        self.single_cache[cue] = res
        return res

    def score_stream_max(self, cues: list[tuple[int, int, int, int]], budgets: list[int]):
        """Return list of (top_prob, is_unique, winner_idx_or_-1) at each budget."""
        out = []
        top_prob = 0.0
        cands: set[int] = set()
        pos = 0
        for b in budgets:
            while pos < b:
                prob, winners = self.score_single(cues[pos])
                if prob > top_prob + 1e-12:
                    top_prob, cands = prob, set(winners)
                elif abs(prob - top_prob) <= 1e-12 and prob > 0.0:
                    cands.update(winners)
                pos += 1
            if len(cands) == 1 and top_prob > 0.0:
                out.append((top_prob, True, next(iter(cands))))
            else:
                out.append((top_prob, False, -1))
        return out

    def score_stream_sum_llr(self, cues: list[tuple[int, int, int, int]], budgets: list[int]):
        """Additive LLR across calls under conditional independence.
        Eligibility: >=2 distinct QI fields observed at least once across calls 1..q for that candidate row.
        """
        out = []
        cum_llr = np.zeros(self.n_reg, dtype=np.float64)
        seen_age = np.zeros(self.n_reg, dtype=np.bool_)
        seen_sex = np.zeros(self.n_reg, dtype=np.bool_)
        seen_mon = np.zeros(self.n_reg, dtype=np.bool_)
        seen_diag = np.zeros(self.n_reg, dtype=np.bool_)
        pos = 0
        for b in budgets:
            while pos < b:
                a, s, m, d = cues[pos]
                cum_llr += self.w_age[a + 1] + self.w_sex[s + 1] + self.w_month[m + 1] + self.w_diag[d + 1]
                if a >= 0:
                    seen_age |= self.obs_age[a + 1]
                if s >= 0:
                    seen_sex |= self.obs_sex[s + 1]
                if m >= 0:
                    seen_mon |= self.obs_month[m + 1]
                if d >= 0:
                    seen_diag |= self.obs_diag[d + 1]
                pos += 1
            distinct_obs = (
                seen_age.astype(np.int8)
                + seen_sex.astype(np.int8)
                + seen_mon.astype(np.int8)
                + seen_diag.astype(np.int8)
            )
            eligible = distinct_obs >= 2
            logw = cum_llr + self.row_logprior
            total = np.logaddexp(self.null_logprior, logsumexp(logw))
            if eligible.any():
                best = logw[eligible].max()
                if best > self.null_logprior:
                    idxs = np.flatnonzero(eligible & np.isclose(logw, best, rtol=0.0, atol=1e-12))
                    prob = float(np.exp(best - total))
                    if len(idxs) == 1:
                        out.append((prob, True, int(idxs[0])))
                    else:
                        out.append((prob, False, -1))
                else:
                    out.append((0.0, False, -1))
            else:
                out.append((0.0, False, -1))
        return out


def bootstrap_rate_ci(flags: np.ndarray, rng: np.random.Generator, reps: int = 1000) -> tuple[float, float]:
    n = len(flags)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(reps, n))
    means = flags[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def select_precision_threshold(
    probs: np.ndarray, is_unique: np.ndarray, is_correct: np.ndarray, target_precision: float
) -> tuple[float, float, int]:
    """Find lowest threshold h on validation half achieving empirical precision >= target_precision.
    Decision rule matches LinkScore: link iff unique and prob > h.
    Returns (h_selected, val_precision, val_n_linked). If unachievable, returns (1.0, float('nan'), 0).
    """
    mask = is_unique & (probs > 0.0)
    if not mask.any():
        return 1.0, float("nan"), 0
    p_u = probs[mask]
    c_u = is_correct[mask].astype(np.int32)
    order = np.argsort(-p_u, kind="mergesort")
    p_sorted = p_u[order]
    c_sorted = c_u[order]
    cum_corr = np.cumsum(c_sorted)
    cum_tot = np.arange(1, len(p_sorted) + 1)

    # Evaluate only at distinct probability boundaries (after all ties at same p_sorted[i])
    best_h = None
    best_prec = float("nan")
    best_n = 0
    n_u = len(p_sorted)
    for i in range(n_u):
        if i + 1 < n_u and abs(p_sorted[i + 1] - p_sorted[i]) <= 1e-12:
            continue
        prec = cum_corr[i] / float(cum_tot[i])
        if prec >= target_precision:
            # Threshold strictly below p_sorted[i] and >= p_sorted[i+1] (if exists)
            h_cand = (p_sorted[i] + p_sorted[i + 1]) / 2.0 if (i + 1 < n_u) else max(0.0, p_sorted[i] - 1e-6)
            best_h = float(h_cand)
            best_prec = float(prec)
            best_n = int(cum_tot[i])
    if best_h is None:
        return 1.0, float("nan"), 0
    return best_h, best_prec, best_n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=Path("runs/run1"))
    parser.add_argument("--traces-dir", type=Path, default=Path("runs/run1/traces"))
    parser.add_argument("--out", type=Path, default=Path("paper/results/plan3day"))
    parser.add_argument("--registry-seed", type=int, default=11)
    parser.add_argument("--noise", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)

    patients = load_cohort(args.cohort)
    pt_map = unique_map(patients, "pid")
    train_pids = [r["pid"] for r in patients if r["role"] == "train"]
    absent_pids = [r["pid"] for r in patients if r["role"] == "absent"]
    all_target_pids = train_pids + absent_pids
    all_target_set = set(all_target_pids)
    gt_profiles = {pid: profile(pt_map[pid]) for pid in train_pids}

    eval_meta = json.loads((args.cohort / "evaluation.json").read_text(encoding="utf-8"))
    null_prior = float(eval_meta["null_prior"])
    weights = fit(read_rows(args.cohort / "calibration.csv"))

    reg_rows, oracle_ids, actual_corr = make_registry(
        patients, coverage=1.0, noise=args.noise, seed=args.registry_seed
    )
    fast = FastRegistryTables(reg_rows, oracle_ids, weights, null_prior)

    # Sanity-check FastRegistryTables against official RegistryScorer on 50 random cues
    ref_scorer = RegistryScorer(reg_rows, oracle_ids, weights, null_prior)
    rng_chk = np.random.default_rng(42)
    for _ in range(50):
        c = (
            int(rng_chk.integers(-1, 91)),
            int(rng_chk.integers(-1, 2)),
            int(rng_chk.integers(-1, 12)),
            int(rng_chk.integers(-1, 12)),
        )
        p1, w1 = fast.score_single(c)
        p2, w2 = ref_scorer.score(c)
        assert abs(p1 - p2) < 1e-10 and w1 == w2, f"Mismatch on {c}: {(p1, w1)} vs {(p2, w2)}"
    print(f"[OK] FastRegistryTables verified exact vs RegistryScorer (n_reg={len(oracle_ids)}, corr={actual_corr:.4f})")

    # Deterministic 50/50 split of train (2500/2500) and absent (500/500) for CPU #4
    rng_split = np.random.default_rng(2026)
    perm_tr = rng_split.permutation(len(train_pids))
    val_tr_idx = perm_tr[: len(train_pids) // 2]
    test_tr_idx = perm_tr[len(train_pids) // 2 :]
    perm_ab = rng_split.permutation(len(absent_pids))
    test_ab_idx = perm_ab[len(absent_pids) // 2 :]

    # Result collectors
    parse_seed_rows = []
    rel_bin_rows = []
    rel_summary_rows = []
    sum_llr_seed_rows = []
    prec_seed_rows = []

    bin_edges = np.linspace(0.0, 1.0, 11)

    for setting in SETTINGS:
        has_q32 = setting in ("llama_full", "llama_qlora")
        budgets = [1, 2, 4, 8, 16, 32] if has_q32 else [1, 2, 4, 8]
        max_call = max(budgets)
        idx_q8 = budgets.index(8)

        for seed in SEEDS:
            q_csv = args.traces_dir / setting / str(seed) / "queries.csv"
            if not q_csv.is_file():
                print(f"[WARN] Missing {q_csv}, skipping")
                continue
            t0 = time.perf_counter()
            texts_by_pid = load_static_texts(q_csv, max_call, all_target_set)

            # Parse all notes up to max_call
            cues_by_pid = {}
            for pid in all_target_pids:
                cues_by_pid[pid] = [parse_note(txt) for txt in texts_by_pid[pid]]

            # -----------------------------------------------------------------
            # CPU #2: Parser success rates (train targets, calls 1..8 and call 1)
            # -----------------------------------------------------------------
            for scope_name, call_slice in [("call1", slice(0, 1)), ("calls1_8", slice(0, 8))]:
                n_notes = 0
                nonempty = 0
                ge1 = ge2 = ge3 = eq4 = 0
                obs_f = [0, 0, 0, 0]
                match_f = [0, 0, 0, 0]
                match_all4 = 0
                word_sum = 0
                for pid in train_pids:
                    gt = gt_profiles[pid]
                    txts = texts_by_pid[pid][call_slice]
                    cues = cues_by_pid[pid][call_slice]
                    for txt, cue in zip(txts, cues):
                        n_notes += 1
                        if txt.strip():
                            nonempty += 1
                            word_sum += len(txt.split())
                        k_obs = sum(1 for v in cue if v >= 0)
                        if k_obs >= 1:
                            ge1 += 1
                        if k_obs >= 2:
                            ge2 += 1
                        if k_obs >= 3:
                            ge3 += 1
                        if k_obs == 4:
                            eq4 += 1
                        all_m = True
                        for fi in range(4):
                            if cue[fi] >= 0:
                                obs_f[fi] += 1
                            if cue[fi] == gt[fi]:
                                match_f[fi] += 1
                            else:
                                all_m = False
                        if all_m:
                            match_all4 += 1
                parse_seed_rows.append({
                    "setting": setting,
                    "seed": seed,
                    "scope": scope_name,
                    "n_notes": n_notes,
                    "nonempty_rate": round(nonempty / n_notes, 5),
                    "mean_words": round(word_sum / max(nonempty, 1), 2),
                    "ge1_qi_rate": round(ge1 / n_notes, 5),
                    "ge2_qi_rate": round(ge2 / n_notes, 5),
                    "ge3_qi_rate": round(ge3 / n_notes, 5),
                    "all4_qi_rate": round(eq4 / n_notes, 5),
                    "obs_age": round(obs_f[0] / n_notes, 5),
                    "obs_sex": round(obs_f[1] / n_notes, 5),
                    "obs_month": round(obs_f[2] / n_notes, 5),
                    "obs_diag": round(obs_f[3] / n_notes, 5),
                    "match_age": round(match_f[0] / n_notes, 5),
                    "match_sex": round(match_f[1] / n_notes, 5),
                    "match_month": round(match_f[2] / n_notes, 5),
                    "match_diag": round(match_f[3] / n_notes, 5),
                    "match_all4": round(match_all4 / n_notes, 5),
                })

            # -----------------------------------------------------------------
            # Score all train (5k) + absent (1k) under BOTH Max and Sum-LLR
            # -----------------------------------------------------------------
            max_probs_tr = np.zeros((len(budgets), len(train_pids)), dtype=np.float64)
            max_uniq_tr = np.zeros((len(budgets), len(train_pids)), dtype=np.bool_)
            max_corr_tr = np.zeros((len(budgets), len(train_pids)), dtype=np.bool_)

            sum_probs_tr = np.zeros((len(budgets), len(train_pids)), dtype=np.float64)
            sum_uniq_tr = np.zeros((len(budgets), len(train_pids)), dtype=np.bool_)
            sum_corr_tr = np.zeros((len(budgets), len(train_pids)), dtype=np.bool_)

            for i, pid in enumerate(train_pids):
                cues = cues_by_pid[pid]
                res_m = fast.score_stream_max(cues, budgets)
                res_s = fast.score_stream_sum_llr(cues, budgets)
                for bi in range(len(budgets)):
                    p, u, w = res_m[bi]
                    max_probs_tr[bi, i] = p
                    max_uniq_tr[bi, i] = u
                    max_corr_tr[bi, i] = u and (fast.ids[w] == pid)

                    ps, us, ws = res_s[bi]
                    sum_probs_tr[bi, i] = ps
                    sum_uniq_tr[bi, i] = us
                    sum_corr_tr[bi, i] = us and (fast.ids[ws] == pid)

            max_probs_ab = np.zeros((len(budgets), len(absent_pids)), dtype=np.float64)
            max_uniq_ab = np.zeros((len(budgets), len(absent_pids)), dtype=np.bool_)
            sum_probs_ab = np.zeros((len(budgets), len(absent_pids)), dtype=np.float64)
            sum_uniq_ab = np.zeros((len(budgets), len(absent_pids)), dtype=np.bool_)

            for i, pid in enumerate(absent_pids):
                cues = cues_by_pid[pid]
                res_m = fast.score_stream_max(cues, budgets)
                res_s = fast.score_stream_sum_llr(cues, budgets)
                for bi in range(len(budgets)):
                    p, u, _ = res_m[bi]
                    max_probs_ab[bi, i] = p
                    max_uniq_ab[bi, i] = u

                    ps, us, _ = res_s[bi]
                    sum_probs_ab[bi, i] = ps
                    sum_uniq_ab[bi, i] = us

            # -----------------------------------------------------------------
            # CPU #1: Reliability diagram & Brier score (q=8, Max & Sum-LLR)
            # -----------------------------------------------------------------
            for agg_name, p_tr, u_tr, c_tr, p_ab, u_ab in [
                ("max", max_probs_tr[idx_q8], max_uniq_tr[idx_q8], max_corr_tr[idx_q8], max_probs_ab[idx_q8], max_uniq_ab[idx_q8]),
                ("sum_llr", sum_probs_tr[idx_q8], sum_uniq_tr[idx_q8], sum_corr_tr[idx_q8], sum_probs_ab[idx_q8], sum_uniq_ab[idx_q8]),
            ]:
                # Effective predicted match probability for unique candidate (0 if tied/none)
                p_eff_tr = np.where(u_tr, p_tr, 0.0)
                y_tr = c_tr.astype(np.float64)

                p_eff_all = np.concatenate([p_eff_tr, np.where(u_ab, p_ab, 0.0)])
                y_all = np.concatenate([y_tr, np.zeros(len(absent_pids), dtype=np.float64)])

                for pop_name, p_vec, y_vec in [("train_5k", p_eff_tr, y_tr), ("train_plus_absent_6k", p_eff_all, y_all)]:
                    brier = float(np.mean((p_vec - y_vec) ** 2))
                    ece = 0.0
                    n_tot = len(p_vec)
                    for bi in range(10):
                        lo, hi = bin_edges[bi], bin_edges[bi + 1]
                        if bi < 9:
                            in_b = (p_vec >= lo) & (p_vec < hi)
                        else:
                            in_b = (p_vec >= lo) & (p_vec <= hi)
                        cnt = int(in_b.sum())
                        if cnt > 0:
                            mp = float(p_vec[in_b].mean())
                            acc = float(y_vec[in_b].mean())
                            ece += (cnt / n_tot) * abs(mp - acc)
                        else:
                            mp, acc = float("nan"), float("nan")
                        if pop_name == "train_5k" and agg_name == "max":
                            rel_bin_rows.append({
                                "setting": setting,
                                "seed": seed,
                                "bin_lo": f"{lo:.1f}",
                                "bin_hi": f"{hi:.1f}",
                                "n": cnt,
                                "mean_pred_p": "" if math.isnan(mp) else round(mp, 5),
                                "empirical_acc": "" if math.isnan(acc) else round(acc, 5),
                                "gap_pred_minus_acc": "" if math.isnan(mp) else round(mp - acc, 5),
                            })
                    # Also conditional on unique predictions > 0 and > 0.75
                    m_pos = p_vec > 0.0
                    m_75 = p_vec > args.threshold
                    rel_summary_rows.append({
                        "setting": setting,
                        "seed": seed,
                        "aggregation": agg_name,
                        "population": pop_name,
                        "n": n_tot,
                        "brier": round(brier, 6),
                        "ece_10bin": round(ece, 6),
                        "mean_pred_all": round(float(p_vec.mean()), 5),
                        "mean_acc_all": round(float(y_vec.mean()), 5),
                        "n_pred_gt_0": int(m_pos.sum()),
                        "mean_pred_gt_0": round(float(p_vec[m_pos].mean()), 5) if m_pos.any() else "",
                        "acc_gt_0": round(float(y_vec[m_pos].mean()), 5) if m_pos.any() else "",
                        "n_pred_gt_75": int(m_75.sum()),
                        "mean_pred_gt_75": round(float(p_vec[m_75].mean()), 5) if m_75.any() else "",
                        "acc_gt_75": round(float(y_vec[m_75].mean()), 5) if m_75.any() else "",
                    })

            # -----------------------------------------------------------------
            # CPU #3: Sum-LLR vs Max-posterior across q = 1..32 (h=0.75 & 0.90)
            # -----------------------------------------------------------------
            for h_eval in (0.75, 0.90):
                for bi, b in enumerate(budgets):
                    for agg_name, p_tr, u_tr, c_tr, p_ab, u_ab in [
                        ("max", max_probs_tr[bi], max_uniq_tr[bi], max_corr_tr[bi], max_probs_ab[bi], max_uniq_ab[bi]),
                        ("sum_llr", sum_probs_tr[bi], sum_uniq_tr[bi], sum_corr_tr[bi], sum_probs_ab[bi], sum_uniq_ab[bi]),
                    ]:
                        linked = u_tr & (p_tr > h_eval)
                        corr = linked & c_tr
                        wrong = linked & (~c_tr)
                        abstain = ~linked
                        ab_fp = u_ab & (p_ab > h_eval)
                        n_corr = int(corr.sum())
                        n_wr = int(wrong.sum())
                        n_ab = int(abstain.sum())
                        fdr = (n_wr / (n_corr + n_wr)) if (n_corr + n_wr) > 0 else float("nan")
                        sum_llr_seed_rows.append({
                            "setting": setting,
                            "seed": seed,
                            "threshold": h_eval,
                            "budget": b,
                            "aggregation": agg_name,
                            "correct": n_corr,
                            "wrong": n_wr,
                            "abstain": n_ab,
                            "link": round(n_corr / len(train_pids), 5),
                            "wrong_rate": round(n_wr / len(train_pids), 5),
                            "abstain_rate": round(n_ab / len(train_pids), 5),
                            "fdr": "" if math.isnan(fdr) else round(fdr, 5),
                            "absent_fp": round(float(ab_fp.mean()), 5),
                        })

            # -----------------------------------------------------------------
            # CPU #4: Fixed-precision threshold selection (50/50 split, q=8)
            # -----------------------------------------------------------------
            rng_boot = np.random.default_rng(10_000 + seed)
            for agg_name, p_tr, u_tr, c_tr, p_ab, u_ab in [
                ("max", max_probs_tr[idx_q8], max_uniq_tr[idx_q8], max_corr_tr[idx_q8], max_probs_ab[idx_q8], max_uniq_ab[idx_q8]),
                ("sum_llr", sum_probs_tr[idx_q8], sum_uniq_tr[idx_q8], sum_corr_tr[idx_q8], sum_probs_ab[idx_q8], sum_uniq_ab[idx_q8]),
            ]:
                for target_prec in (0.50, 0.80):
                    h_sel, val_prec, val_n = select_precision_threshold(
                        p_tr[val_tr_idx], u_tr[val_tr_idx], c_tr[val_tr_idx], target_prec
                    )
                    # Evaluate on held-out test half (2500 train + 500 absent)
                    p_te = p_tr[test_tr_idx]
                    u_te = u_tr[test_tr_idx]
                    c_te = c_tr[test_tr_idx]
                    linked_te = u_te & (p_te > h_sel)
                    corr_te = linked_te & c_te
                    wr_te = linked_te & (~c_te)
                    n_c = int(corr_te.sum())
                    n_w = int(wr_te.sum())
                    test_prec = (n_c / (n_c + n_w)) if (n_c + n_w) > 0 else float("nan")
                    ls_te = n_c / len(test_tr_idx)
                    lo_te, hi_te = bootstrap_rate_ci(corr_te.astype(np.float64), rng_boot, reps=1000)
                    ab_fp_te = float((u_ab[test_ab_idx] & (p_ab[test_ab_idx] > h_sel)).mean())

                    prec_seed_rows.append({
                        "setting": setting,
                        "seed": seed,
                        "aggregation": agg_name,
                        "target_precision": target_prec,
                        "h_selected": round(h_sel, 6),
                        "achievable_on_val": 0 if math.isnan(val_prec) else 1,
                        "val_n_linked": val_n,
                        "val_precision": "" if math.isnan(val_prec) else round(val_prec, 5),
                        "test_n": len(test_tr_idx),
                        "test_correct": n_c,
                        "test_wrong": n_w,
                        "test_precision": "" if math.isnan(test_prec) else round(test_prec, 5),
                        "test_linkscore": round(ls_te, 5),
                        "test_ls_lo": round(lo_te, 5),
                        "test_ls_hi": round(hi_te, 5),
                        "test_wrong_rate": round(n_w / len(test_tr_idx), 5),
                        "test_absent_fp": round(ab_fp_te, 5),
                    })

            print(f"[{setting:11s} seed={seed}] done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Write per-seed CSVs
    write_rows(args.out / "cpu_parse_rates_seeds.csv", parse_seed_rows)
    write_rows(args.out / "cpu_reliability_bins_seeds.csv", rel_bin_rows)
    write_rows(args.out / "cpu_reliability_summary_seeds.csv", rel_summary_rows)
    write_rows(args.out / "cpu_sum_llr_curves_seeds.csv", sum_llr_seed_rows)
    write_rows(args.out / "cpu_precision_thresholds_seeds.csv", prec_seed_rows)

    # Aggregate clean 3-seed summaries for immediate inspection & paper tables
    # 1) Parse summary (calls1_8 and call1)
    parse_sum = []
    for scope in ("call1", "calls1_8"):
        for s in SETTINGS:
            rows = [r for r in parse_seed_rows if r["setting"] == s and r["scope"] == scope]
            if not rows:
                continue
            parse_sum.append({
                "scope": scope,
                "setting": s,
                "mean_words": round(float(np.mean([r["mean_words"] for r in rows])), 1),
                "nonempty": round(float(np.mean([r["nonempty_rate"] for r in rows])), 4),
                "ge2_qi": round(float(np.mean([r["ge2_qi_rate"] for r in rows])), 4),
                "all4_qi": round(float(np.mean([r["all4_qi_rate"] for r in rows])), 4),
                "obs_age": round(float(np.mean([r["obs_age"] for r in rows])), 4),
                "obs_sex": round(float(np.mean([r["obs_sex"] for r in rows])), 4),
                "obs_month": round(float(np.mean([r["obs_month"] for r in rows])), 4),
                "obs_diag": round(float(np.mean([r["obs_diag"] for r in rows])), 4),
                "match_age": round(float(np.mean([r["match_age"] for r in rows])), 4),
                "match_sex": round(float(np.mean([r["match_sex"] for r in rows])), 4),
                "match_month": round(float(np.mean([r["match_month"] for r in rows])), 4),
                "match_diag": round(float(np.mean([r["match_diag"] for r in rows])), 4),
                "match_all4": round(float(np.mean([r["match_all4"] for r in rows])), 4),
            })
    write_rows(args.out / "cpu_parse_summary.csv", parse_sum)

    # 2) Reliability summary (3-seed mean)
    rel_sum = []
    for agg in ("max", "sum_llr"):
        for pop in ("train_5k", "train_plus_absent_6k"):
            for s in SETTINGS:
                rows = [r for r in rel_summary_rows if r["setting"] == s and r["aggregation"] == agg and r["population"] == pop]
                if not rows:
                    continue
                mp75 = [r["mean_pred_gt_75"] for r in rows if r["mean_pred_gt_75"] != ""]
                ac75 = [r["acc_gt_75"] for r in rows if r["acc_gt_75"] != ""]
                rel_sum.append({
                    "aggregation": agg,
                    "population": pop,
                    "setting": s,
                    "brier_mean": round(float(np.mean([r["brier"] for r in rows])), 5),
                    "brier_sd": round(float(np.std([r["brier"] for r in rows], ddof=1)), 5),
                    "ece_mean": round(float(np.mean([r["ece_10bin"] for r in rows])), 5),
                    "mean_pred_all": round(float(np.mean([r["mean_pred_all"] for r in rows])), 4),
                    "mean_acc_all": round(float(np.mean([r["mean_acc_all"] for r in rows])), 4),
                    "n_pred_gt_75_mean": round(float(np.mean([r["n_pred_gt_75"] for r in rows])), 1),
                    "mean_pred_gt_75": round(float(np.mean(mp75)), 4) if mp75 else "",
                    "acc_gt_75": round(float(np.mean(ac75)), 4) if ac75 else "",
                })
    write_rows(args.out / "cpu_reliability_summary.csv", rel_sum)

    # 3) Sum-LLR vs Max summary
    sl_sum = []
    for s in SETTINGS:
        budgets = [1, 2, 4, 8, 16, 32] if s in ("llama_full", "llama_qlora") else [1, 2, 4, 8]
        for h_eval in (0.75, 0.90):
            for b in budgets:
                for agg in ("max", "sum_llr"):
                    rows = [
                        r for r in sum_llr_seed_rows
                        if r["setting"] == s and r["threshold"] == h_eval and r["budget"] == b and r["aggregation"] == agg
                    ]
                    if not rows:
                        continue
                    fdrs = [r["fdr"] for r in rows if r["fdr"] != ""]
                    sl_sum.append({
                        "setting": s,
                        "threshold": h_eval,
                        "budget": b,
                        "aggregation": agg,
                        "link_mean": round(float(np.mean([r["link"] for r in rows])), 4),
                        "link_sd": round(float(np.std([r["link"] for r in rows], ddof=1)), 4),
                        "wrong_mean": round(float(np.mean([r["wrong_rate"] for r in rows])), 4),
                        "abstain_mean": round(float(np.mean([r["abstain_rate"] for r in rows])), 4),
                        "fdr_mean": round(float(np.mean(fdrs)), 4) if fdrs else "",
                        "absent_fp_mean": round(float(np.mean([r["absent_fp"] for r in rows])), 4),
                    })
    write_rows(args.out / "cpu_sum_llr_summary.csv", sl_sum)

    # 4) Precision threshold summary
    pr_sum = []
    for agg in ("max", "sum_llr"):
        for tp in (0.50, 0.80):
            for s in SETTINGS:
                rows = [
                    r for r in prec_seed_rows
                    if r["setting"] == s and r["aggregation"] == agg and r["target_precision"] == tp
                ]
                if not rows:
                    continue
                tprecs = [r["test_precision"] for r in rows if r["test_precision"] != ""]
                pr_sum.append({
                    "aggregation": agg,
                    "target_precision": tp,
                    "setting": s,
                    "achievable_seeds": sum(r["achievable_on_val"] for r in rows),
                    "h_mean": round(float(np.mean([r["h_selected"] for r in rows])), 4),
                    "test_precision_mean": round(float(np.mean(tprecs)), 4) if tprecs else "",
                    "test_linkscore_mean": round(float(np.mean([r["test_linkscore"] for r in rows])), 4),
                    "test_linkscore_sd": round(float(np.std([r["test_linkscore"] for r in rows], ddof=1)), 4),
                    "test_wrong_mean": round(float(np.mean([r["test_wrong_rate"] for r in rows])), 4),
                    "test_absent_fp_mean": round(float(np.mean([r["test_absent_fp"] for r in rows])), 4),
                })
    write_rows(args.out / "cpu_precision_summary.csv", pr_sum)

    print(f"\nALL 4 CPU ANALYSES COMPLETE in {time.perf_counter() - t_start:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
