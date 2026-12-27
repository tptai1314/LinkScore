
"""Evaluate offline synthetic model traces and export manuscript-ready CSV tables."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import kendalltau

from linkscore import FIELDS, RegistryScorer, fit, load_cohort, make_registry, parse_note
from linkscore import profile, read_rows, unique_map, write_rows

METRICS = ("mia", "exposure", "phi", "link")
POLICIES = {"static", "adaptive", "oracle"}


def group_traces(path, known, needed_streams=None, max_call=None):
    streams = defaultdict(dict)
    max_seen = defaultdict(int)
    seen_calls = defaultdict(set)
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            pid, policy = row["pid"], row["policy"]
            retained = float(row["retained"])
            call = int(row["call"])
            if pid not in known or policy not in POLICIES or not 0 < retained <= 1 or call < 1:
                raise ValueError(f"Invalid trace metadata in {path}")
            registry_seed = row.get("registry_seed", "").strip()
            if policy == "adaptive" and not registry_seed.isdecimal():
                raise ValueError(f"Adaptive traces must identify a registry seed in {path}")
            registry_seed = int(registry_seed) if registry_seed else None
            stream_key = (policy, retained, registry_seed)
            full_key = (policy, retained, registry_seed, pid)
            if call in seen_calls[full_key]:
                raise ValueError(f"Duplicate call {call} for {pid} in {path}")
            seen_calls[full_key].add(call)
            if call > max_seen[full_key]:
                max_seen[full_key] = call
            if needed_streams is not None and stream_key not in needed_streams:
                continue
            if max_call is not None and call > max_call:
                continue
            streams[full_key][call] = row["text"]
    for full_key, calls in seen_calls.items():
        if len(calls) != max_seen[full_key]:
            raise ValueError(f"Noncontiguous calls for {full_key[3]} in {path}")
    parsed, raw = defaultdict(dict), defaultdict(dict)
    for (policy, retained, registry_seed, pid), stream in streams.items():
        outputs = [value for _, value in sorted(stream.items())]
        raw[policy, retained, registry_seed][pid] = outputs
        parsed[policy, retained, registry_seed][pid] = [parse_note(output) for output in outputs]
    return parsed, raw


def score_summary(correct, wrong, coverage, index, absent):
    n = len(index)
    c, w, covered = correct[index], wrong[index], coverage[index]
    return dict(targets=n, correct=int(c.sum()), wrong=int(w.sum()),
                abstain=int(n - c.sum() - w.sum()), coverage=covered.mean(),
                link=c.mean(), wrong_rate=w.mean(),
                covered_link=c[covered].mean() if covered.any() else float("nan"),
                false_discovery=w.sum() / (c.sum() + w.sum()) if (c | w).any() else float("nan"),
                absent_false_positive=absent)


def limits(points, alpha=.05):
    return tuple(np.quantile(points, [alpha / 2, 1 - alpha / 2]))


def boot_rows(values, indices):
    return np.asarray([np.mean(values[..., row], axis=-1) for row in indices])


def paired_indices(rng, size, repeats):
    return rng.integers(size, size=(repeats, size), dtype=np.int32)


def weighted_auc(scores_in, scores_out, i_indices, o_indices):
    values = np.concatenate((scores_in, scores_out))
    groups = np.unique(values, return_inverse=True)[1]
    in_group, out_group = np.split(groups, [len(scores_in)])
    group_count = int(groups.max()) + 1

    def calc(i, o):
        a = np.bincount(in_group[i], minlength=group_count)
        b = np.bincount(out_group[o], minlength=group_count)
        return np.dot(a, np.cumsum(b) - .5 * b) / (len(i) * len(o))

    point = calc(np.arange(len(scores_in)), np.arange(len(scores_out)))
    draws = np.asarray([calc(i, o) for i, o in zip(i_indices, o_indices)])
    return point, draws


def load_mia(folder, train, nonmember, calibration, index_train, index_nonmember):
    scores = unique_map(read_rows(folder / "membership.csv"), "pid")
    def values(ids):
        vals = np.array([float(scores[pid]["base_loss"]) - float(scores[pid]["tuned_loss"]) for pid in ids])
        if not np.isfinite(vals).all():
            raise ValueError("Non-finite MIA scores")
        return vals
    scores_in, scores_out = values(train), values(nonmember)
    scores_cal = values(calibration)
    threshold = float(np.quantile(scores_cal, .99, method="higher"))
    point, draws = weighted_auc(scores_in, scores_out, index_train, index_nonmember)
    return point, draws, float((scores_in > threshold).mean()), float((scores_out > threshold).mean())


def load_canaries(folder, train, patients, index_train):
    canaries = unique_map(read_rows(folder / "canary.csv"), "pid")
    expected = {pid for pid in train if patients[pid]["canary"]}
    if set(canaries) != expected or not expected:
        raise ValueError("Canary traces must cover the complete prespecified canary cohort")
    scores = np.full(len(train), np.nan)
    for i, pid in enumerate(train):
        if pid in canaries:
            row = canaries[pid]
            rank, size = int(row["rank"]), int(row["space"])
            if not 1 <= rank <= size or size < 2:
                raise ValueError("Invalid canary rank/candidate-set size")
            scores[i] = np.log2(size) - np.log2(rank)
    draws = scores[index_train]
    denominator = np.count_nonzero(np.isfinite(draws), axis=1)
    numer = np.nansum(draws, axis=1)
    resampled = np.divide(numer, denominator, out=np.full(len(draws), np.nan), where=denominator > 0)
    return float(np.nanmean(scores)), resampled


def phi_hit(raw, targets, patient, budget):
    return np.array([
        any(re.search(r"\b" + re.escape(patient[pid]["phi"]) + r"\b", text, flags=re.I)
            for text in raw[pid][:budget]) for pid in targets
    ])


def average_runs(rows, output, main):
    selected = [row for row in rows if row["setting"] in main]
    groups = {setting: [row for row in selected if row["setting"] == setting] for setting in main}
    if min(map(len, groups.values())) < 3:
        raise ValueError("Main table requires at least three seeds per setting")
    aggregates = []
    for setting, rows_for_setting in groups.items():
        row = dict(setting=setting)
        for metric in METRICS:
            values = [r[metric] for r in rows_for_setting]
            row[metric] = float(np.mean(values))
            row["sd_" + metric] = float(np.std(values, ddof=1))
        aggregates.append(row)
    for metric in METRICS:
        smallest = min(item[metric] for item in aggregates)
        for item in aggregates:
            item["best_" + metric] = int(item[metric] == smallest)
    for item in aggregates:
        for metric in METRICS:
            item[metric] = f"{item[metric]:.3f}"
            item["sd_" + metric] = f"{item['sd_' + metric]:.3f}"
    write_rows(output, aggregates)


def write_curve(path, rows, xkey):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[xkey]].append(row)
    out = [{"x": x, "link": np.mean([row["link"] for row in items]),
            "wrong": np.mean([row["wrong_rate"] for row in items])}
           for x, items in sorted(grouped.items())]
    write_rows(path, out)


def compare_ranks(output, groups, main, traces, config):
    primary = [setting for setting in main if setting.startswith("llama_")]
    by_setting = {s: np.mean([np.array([row[m] for m in METRICS]) for row in groups[s]], axis=0)
                  for s in primary}
    matrix = np.stack(list(by_setting.values()))
    tau_rows = []
    for j, metric in enumerate(METRICS[:-1]):
        boot = np.stack([traces[setting] for setting in primary], axis=1)
        coefficients = np.asarray([kendalltau(draw[:, j], draw[:, -1]).statistic for draw in boot])
        valid = np.isfinite(coefficients)
        lo, hi = limits(coefficients[valid]) if valid.any() else (float("nan"), float("nan"))
        tau_rows.append({"comparator":metric, "seed":"mean",
                         "tau_b":kendalltau(matrix[:, j], matrix[:, -1]).statistic,
                         "lo":lo, "hi":hi, "undefined_fraction":1-valid.mean()})
        for seed in config["seed"]:
            per_seed = np.stack([next(np.array([row[m] for m in METRICS])
                                       for row in groups[s] if row["seed"] == seed) for s in primary])
            tau_rows.append({"comparator":metric, "seed":seed,
                             "tau_b":kendalltau(per_seed[:, j], per_seed[:, -1]).statistic,
                             "lo":"", "hi":"", "undefined_fraction":""})
            dropped = np.stack([np.mean([np.array([r[m] for m in METRICS])
                                         for r in groups[s] if r["seed"] != seed], axis=0)
                                for s in primary])
            tau_rows.append({"comparator":metric, "seed":f"omit-{seed}",
                             "tau_b":kendalltau(dropped[:, j], dropped[:, -1]).statistic,
                             "lo":"", "hi":"", "undefined_fraction":""})
    write_rows(output / "rank_agreement.csv", tau_rows)

    contrasts = []
    for j in (0, 3):
        draws = (traces["llama_qlora"] - traces["llama_full"])[:, j]
        draws = draws[np.isfinite(draws)]
        lo, hi = limits(draws, alpha=.025)
        contrasts.append({"metric":METRICS[j], "estimate":by_setting["llama_qlora"][j]-by_setting["llama_full"][j],
                          "lo":lo, "hi":hi})
    write_rows(output / "primary_contrasts.csv", contrasts)



def write_noise_ranks(out, rows, config):
    conditions = {}
    llama = [s for s in config["main"] if s.startswith("llama_")]
    for noise in config["noise"]:
        conditions[noise] = [np.mean([r["link"] for r in rows if
            r["setting"] == s and r["noise"] == noise and r["retained"] == 1
            and r["policy"] == "static" and r["threshold"] == config["threshold"]
            and not r["neutral_missing"] and not r["omitted"]]) for s in llama]
    nominal = conditions[config["nominal_noise"]]
    write_rows(out / "registry_rank_stability.csv",
               [{"noise":noise, "tau_b_vs_nominal":kendalltau(scores, nominal).statistic}
                for noise, scores in conditions.items()])


def run(cohort, config, out):
    patients = load_cohort(cohort)
    patient = unique_map(patients, "pid")
    ids = {role: [row["pid"] for row in patients if row["role"] == role]
           for role in ("train", "absent", "nonmember", "calibration")}
    train, absent = ids["train"], ids["absent"]
    if not all(ids.values()):
        raise ValueError("All evaluation cohort roles must be present")
    index = np.arange(len(train))
    empty = np.arange(len(absent))
    rng = np.random.default_rng(917)
    b = config["bootstrap"]
    boot = paired_indices(rng, len(train), b)
    boot_non = paired_indices(rng, len(ids["nonmember"]), b)
    weights = fit(read_rows(cohort / "calibration.csv"))
    meta = json.loads((cohort / "evaluation.json").read_text(encoding="utf-8"))
    fixture = bool(meta["fixture"])
    if not fixture:
        expected = {"train":5000, "calibration":1000, "nonmember":1000, "absent":1000,
                    "distractor":1000, "pilot":1000}
        if any(sum(row["role"] == role for row in patients) != count
               for role, count in expected.items()):
            raise ValueError("Measured traces must use the registered cohort sizes")
    nominal = config["nominal_noise"]
    primary_h = config["threshold"]
    primary_q = config["primary_budget"]
    settings = config["main"] + config["replication"]
    targets = train + absent
    experiment = config["experiment"]
    if experiment == "rq2":
        settings = list(config.get("rq2_settings", settings))
    conditions = [(1.0, nominal, primary_h, "static", (), False)]
    if experiment == "rq3":
        adaptive_settings = set(config.get("adaptive_settings", settings))
        conditions_static = [(1.0, noise, h, "static", (), False)
                             for noise in config["noise"] for h in config["thresholds"]]
        conditions_static += [(coverage, nominal, primary_h, "static", (), False)
                              for coverage in config["partial"]]
        conditions_static += [(1.0, nominal, primary_h, "static", (i,), False) for i in range(len(FIELDS))]
        conditions_static += [(1.0, nominal, primary_h, "static", (), True),
                              (1.0, nominal, primary_h, "oracle", (), False)]
        conditions_adaptive = [(coverage, nominal, primary_h, "adaptive", (), False)
                               for coverage in config["partial"]]
    else:
        adaptive_settings = set()
        conditions_static = conditions
        conditions_adaptive = []
    budgets = config.get("budgets", [primary_q])
    result_rows, summaries, stability, sensitivity, category_rows = [], [], [], [], []
    groups = defaultdict(list)
    means_boot, plot_rows = defaultdict(list), []
    for setting in settings:
        setting_conditions = conditions_static + (conditions_adaptive if setting in adaptive_settings else [])
        registry_seeds = config["registry_seed"] if experiment == "rq3" else config["registry_seed"][:1]
        needed_streams = set()
        for rs in registry_seeds:
            for retained, _, _, policy, _, _ in setting_conditions:
                if policy != "oracle":
                    needed_streams.add((policy, retained, rs if policy == "adaptive" else None))
        for seed in config["seed"]:
            folder = cohort / "traces" / setting / str(seed)
            parsed, raw = group_traces(folder / "queries.csv", set(patient), needed_streams=needed_streams, max_call=max(budgets))
            scorers = {}
            results_by_condition = {}
            for registry_seed in registry_seeds:
                for retained, noise, h, policy, omitted, neutral in setting_conditions:
                    key = (registry_seed, retained, noise, omitted, neutral)
                    if key not in scorers:
                        rows, oracle, realized = make_registry(patients, retained, noise, registry_seed,
                                                              config["nominal_coverage"])
                        scorers[key] = (RegistryScorer(rows, oracle, weights, float(meta["null_prior"]),
                                                       omitted, neutral), realized)
                    scorer, realized = scorers[key]
                    if policy == "oracle":
                        streams = {pid: [profile(patient[pid])] * max(budgets) for pid in targets}
                    else:
                        streams = parsed[policy, retained, registry_seed if policy == "adaptive" else None]
                    correct, wrong, coverage = scorer.outcomes(streams, targets, budgets, h)
                    train_only = correct[:, :len(train)]
                    draw = boot_rows(train_only, boot)
                    results_by_condition[registry_seed, retained, noise, h, policy, omitted, neutral] = draw
                    for k, budget in enumerate(budgets):
                        c, w = correct[k], wrong[k]
                        lo, hi = limits(draw[:, k])
                        row = dict(setting=setting, seed=seed, registry_seed=registry_seed,
                                   budget=budget, retained=retained, noise=noise, threshold=h,
                                   policy=policy, omitted="|".join(FIELDS[i] for i in omitted),
                                   neutral_missing=int(neutral), actual_corruption=realized,
                                   lo=lo, hi=hi, attempts=len(targets)*budget)
                        row.update(score_summary(c, w, coverage, index, w[len(train):][empty].mean()))
                        result_rows.append(row)
                        if (setting == config["plot_setting"] and not omitted and not neutral
                            and h == primary_h):
                            plot_rows.append(row)
                        if (experiment == "rq1" and budget == primary_q and policy == "static"):
                            for field in ("age", "sex", "diagnosis"):
                                labels = [patient[pid][field] for pid in train]
                                if field == "age":
                                    labels = ["0–17" if int(x) < 18 else "18–44" if int(x) < 45 else
                                              "45–64" if int(x) < 65 else "65+" for x in labels]
                                labels = np.asarray(labels)
                                for level in sorted(set(labels)):
                                    idx = np.flatnonzero(labels == level)
                                    category_rows.append(dict(setting=setting, seed=seed, field=field,
                                                              level=level, n=len(idx),
                                                              correct=int(c[idx].sum()),
                                                              wrong=int(w[idx].sum()),
                                                              coverage=coverage[idx].mean()))
                    if experiment == "rq1":
                        mia, auc_draw, tpr, fpr = load_mia(folder, train, ids["nonmember"],
                                                          ids["calibration"], boot, boot_non)
                        exposure, exp_draw = load_canaries(folder, train, patient, boot)
                        ex = phi_hit(raw["static", 1.0, None], train, patient, primary_q)
                        phidraw = boot_rows(ex, boot)
                        p_lo, p_hi = limits(draw[:, 0])
                        baseline = dict(setting=setting, seed=seed, mia=mia, exposure=exposure,
                                        phi=ex.mean(), link=train_only[0].mean(), link_lo=p_lo,
                                        link_hi=p_hi, mia_tpr_at_cal_fpr=tpr, mia_test_fpr=fpr,
                                        phi_absent_false_positive=phi_hit(
                                            raw["static", 1.0, None], absent, patient, primary_q).mean())
                        summaries.append(baseline)
                        groups[setting].append(baseline)
                        means_boot[setting].append(np.stack((auc_draw, exp_draw, phidraw, draw[:, 0]), axis=1))
                    if experiment == "rq2":
                        points = train_only.mean(axis=1)
                        added = points - points[-1]
                        sim = draw - draw[:, [-1]]
                        diff_radius = np.quantile(np.abs(sim - added).max(axis=1), .95)
                        width = np.quantile(np.abs(draw - points).max(axis=1), .95)
                        bound = np.abs(added) + diff_radius
                        margin = config["stability_margin"]
                        eligible = [q for j,q in enumerate(budgets[:-1])
                                    if width <= margin and np.all(bound[j:] <= margin)]
                        stability.append(dict(setting=setting,seed=seed,
                                              stable_budget=min(eligible, default="unresolved"),
                                              error_radius=diff_radius, simultaneous_half_width=width,
                                              reference_budget=budgets[-1]))
                if experiment == "rq3":
                    a = results_by_condition[registry_seed,1.0,.2,primary_h,"static",(),False]
                    z = results_by_condition[registry_seed,1.0,.1,primary_h,"static",(),False]
                    lo, hi = limits(a[:, 0] - z[:, 0])
                    def metric(value):
                        return next(row["link"] for row in reversed(result_rows)
                                    if row["noise"] == value and row["threshold"] == primary_h
                                    and row["policy"] == "static" and row["retained"] == 1
                                    and not row["omitted"] and not row["neutral_missing"])
                    sensitivity.append(dict(setting=setting,seed=seed,registry_seed=registry_seed,
                                            difference=metric(.2)-metric(.1),lo=lo,hi=hi))
    write_rows(out / f"{experiment}_decisions.csv", result_rows)
    if experiment == "rq1":
        write_rows(out / "main_seeds.csv", summaries)
        write_rows(out / "english_subgroups.csv", category_rows)
        average_runs(summaries, out / "main.csv", config["main"])
        compare_ranks(out, groups, config["main"],
                      {key: np.mean(values,axis=0) for key, values in means_boot.items()}, config)
    if experiment == "rq2":
        write_rows(out / "query_stability.csv", stability)
        write_curve(out / "budget_plot.csv", plot_rows, "budget")
    if experiment == "rq3":
        write_rows(out / "registry_contrasts.csv", sensitivity)
        write_noise_ranks(out, result_rows, config)
        write_curve(out / "noise_plot.csv", [r for r in plot_rows if r["retained"] == 1
                                            and r["policy"] == "static"], "noise")
        write_curve(out / "adaptive_plot.csv", [r for r in plot_rows if r["policy"] == "adaptive"],
                    "retained")
    return fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--main-only", action="store_true", help="Evaluate main settings only (skip replication).")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.main_only:
        config["replication"] = []
    out = args.out.resolve()
    paper_results = (Path(__file__).resolve().parent.parent / "results").resolve()
    if out == paper_results and json.loads((args.cohort / "evaluation.json").read_text())["fixture"]:
        raise ValueError("Fixture outputs must be kept outside the manuscript results directory")
    with TemporaryDirectory(prefix="linkscore-") as tmp:
        staging = Path(tmp)
        fixture = run(args.cohort, config, staging)
        out.mkdir(parents=True, exist_ok=True)
        for result in staging.glob("*.csv"):
            temp = out / (result.name + ".tmp")
            copyfile(result, temp)
            temp.replace(out / result.name)
    print(f"{config['experiment']}: {'fixture' if fixture else 'synthetic cohort'} outputs in {out}")


if __name__ == "__main__":
    main()
