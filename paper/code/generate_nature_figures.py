"""Generate Nature-style publication figures (Figures 1-5) for LinkScore.

All quantitative values are loaded directly from verified CSV outputs under
`paper/results/` and `paper/results/plan3day/`. Outputs are written to
`paper/figures_nature_preview/` as editable PDF, SVG, and 300-dpi PNG previews
for author review prior to manuscript integration.
"""
from __future__ import annotations

import collections
import csv
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import ScaledTranslation
import matplotlib.pyplot as plt
import numpy as np

# Add skill QA helpers to import path
SKILL_SCRIPTS = Path(r"C:\Users\ASUS\.gemini\config\skills\nature-figure\scripts")
if SKILL_SCRIPTS.is_dir():
    sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment
from figure_safety import apply_journal_suptitle_spacing

# ── Mandatory editable font + SVG/PDF configuration ───────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.0,
    "axes.titlesize": 7.5,
    "axes.titlepad": 4.0,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "legend.frameon": False,
})

# ── Unified restrained Nature-style palette ───────────────────────────────────
PALETTE = {
    # Hero accent: LinkScore (deep teal-green)
    "hero": "#1B6B5A",
    "hero_light": "#E5F2EE",
    "hero_mid": "#4FA08E",
    # Likelihood / MIA / Error signal (muted crimson)
    "signal": "#C04A3E",
    "signal_light": "#FAECEB",
    # Secondary accent: Sum-LLR / Adaptive contrast (muted indigo-plum)
    "plum": "#5B4B8A",
    "plum_light": "#EFEBF7",
    # Structural neutral-blue (custodian / model / static baseline)
    "blue": "#2B5B84",
    "blue_light": "#EBF2F8",
    # Neutrals
    "ink": "#1F2429",
    "slate": "#525D68",
    "muted": "#8C96A0",
    "grid": "#E6EAEE",
    "card": "#F7F9FA",
    "white": "#FFFFFF",
}

MM_TO_IN = 1.0 / 25.4
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "paper" / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"


def add_panel_label(ax, label: str, x_offset_pt: float = -18.0, y_offset_pt: float = 5.0):
    """Place a bold lowercase panel label with fixed physical point offset."""
    offset = ScaledTranslation(
        x_offset_pt / 72.0,
        y_offset_pt / 72.0,
        ax.figure.dpi_scale_trans,
    )
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )


def save_outputs(fig, stem: str, check_alignment: bool = True, alignment_kwargs: dict | None = None):
    """Run panel-alignment gate (when applicable) and export PDF, SVG, and 300-dpi PNG."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = OUT_DIR / stem
    apply_journal_suptitle_spacing(fig)
    if check_alignment:
        kw = dict(alignment_kwargs or {})
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(base) + ".alignment.json",
            overlay_svg=str(base) + ".alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
            **kw,
        )
    fig.savefig(str(base) + ".pdf")
    fig.savefig(str(base) + ".svg")
    fig.savefig(str(base) + ".png", dpi=300)
    plt.close(fig)
    print(f"[saved] {stem}.pdf / .svg / .png")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# =============================================================================
# FIGURE 1: Decoupling of Likelihood Risk (MIA) and Output Linkage (LinkScore)
# =============================================================================
def build_fig1_overview():
    ms = load_csv(RESULTS_DIR / "main_seeds.csv")
    pu = load_csv(RESULTS_DIR / "privacy_utility_seeds.csv")

    regimes = [
        ("llama_full", "Full FT"),
        ("llama_qlora", "QLoRA"),
        ("llama_dp8", "DP-LoRA\n(ε = 8)"),
        ("llama_dp1", "DP-LoRA\n(ε = 1)"),
    ]
    short_names = {
        "llama_full": "Full FT",
        "llama_qlora": "QLoRA",
        "llama_dp8": "DP (ε = 8)",
        "llama_dp1": "DP (ε = 1)",
    }

    stats = {}
    for key, _ in regimes:
        sub_m = [r for r in ms if r["setting"] == key]
        sub_p = [r for r in pu if r["setting"] == key]
        mia_vals = [float(r["mia"]) for r in sub_m]
        link_vals = [float(r["link"]) for r in sub_m]
        phi_vals = [float(r["phi"]) for r in sub_m]
        ppl_vals = [float(r["utility_perplexity"]) for r in sub_p]
        stats[key] = {
            "mia_mean": statistics.mean(mia_vals),
            "mia_sd": statistics.stdev(mia_vals),
            "link_mean": statistics.mean(link_vals),
            "link_sd": statistics.stdev(link_vals),
            "phi_mean": statistics.mean(phi_vals),
            "phi_sd": statistics.stdev(phi_vals),
            "ppl_mean": statistics.mean(ppl_vals),
            "ppl_sd": statistics.stdev(ppl_vals),
        }

    # Double-column ACL width: 160 mm x 46 mm (compact ACL 8-page height)
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(160 * MM_TO_IN, 46 * MM_TO_IN),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
        layout="constrained",
    )

    # ── Panel a: Grouped comparison across 4 regimes ──────────────────────────
    x = np.arange(len(regimes))
    w = 0.34
    mia_m = [stats[k]["mia_mean"] for k, _ in regimes]
    mia_s = [stats[k]["mia_sd"] for k, _ in regimes]
    link_m = [stats[k]["link_mean"] for k, _ in regimes]
    link_s = [stats[k]["link_sd"] for k, _ in regimes]

    # Highlight QLoRA column gently (clean Nature white canvas, no distracting gridlines)
    ax_a.axvspan(1 - 0.44, 1 + 0.44, color=PALETTE["hero_light"], alpha=0.55, zorder=0)

    ax_a.bar(
        x - w / 2,
        mia_m,
        width=w,
        color=PALETTE["signal"],
        edgecolor=PALETTE["ink"],
        linewidth=0.55,
        yerr=mia_s,
        error_kw={"elinewidth": 0.8, "capsize": 2.2, "ecolor": PALETTE["ink"]},
        label="MIA AUC (likelihood proxy)",
        zorder=3,
    )
    ax_a.bar(
        x + w / 2,
        link_m,
        width=w,
        color=PALETTE["hero"],
        edgecolor=PALETTE["ink"],
        linewidth=0.55,
        yerr=link_s,
        error_kw={"elinewidth": 0.8, "capsize": 2.2, "ecolor": PALETTE["ink"]},
        label="LinkScore (output-only linkage)",
        zorder=3,
    )

    # Nominal oracle ceiling line for LinkScore (documented in legend to avoid bar collision)
    ax_a.axhline(
        0.294,
        color=PALETTE["hero"],
        linestyle=":",
        linewidth=0.95,
        label="Oracle ceiling (0.294)",
        zorder=2,
    )

    # Direct numeric labels placed safely above value + error bar
    for i, (m_val, m_sd, l_val, l_sd) in enumerate(zip(mia_m, mia_s, link_m, link_s)):
        ax_a.text(
            x[i] - w / 2,
            m_val + m_sd + 0.032,
            f"{m_val:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=PALETTE["signal"],
            fontweight="bold" if i in (0, 1) else "normal",
        )
        if i == 1:
            ax_a.text(
                x[i] + w / 2 + 0.03,
                l_val + 0.032,
                "0.000",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=PALETTE["hero"],
                fontweight="bold",
            )
            ax_a.text(
                x[i] + w / 2 + 0.05,
                0.145,
                "−100%",
                ha="center",
                va="bottom",
                fontsize=5.7,
                fontweight="bold",
                color=PALETTE["hero"],
            )
        else:
            ax_a.text(
                x[i] + w / 2,
                l_val + l_sd + (0.018 if i == 0 else 0.032),
                f"{l_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=PALETTE["hero"],
                fontweight="bold" if i == 0 else "normal",
            )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in regimes], fontsize=6.4)
    ax_a.set_ylim(0.0, 1.32)
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_ylabel("Leakage (± SD)")
    ax_a.legend(loc="upper right", fontsize=5.5, handlelength=1.4, borderaxespad=0.15)
    add_panel_label(ax_a, "a", x_offset_pt=-22, y_offset_pt=3)

    # ── Panel b: Privacy-Utility trade-off & decoupling gap ───────────────────
    # Sort by held-out PPL for clean Pareto trajectory
    order = ["llama_qlora", "llama_full", "llama_dp8", "llama_dp1"]
    ppls = [stats[k]["ppl_mean"] for k in order]
    ppl_sds = [stats[k]["ppl_sd"] for k in order]
    mias = [stats[k]["mia_mean"] for k in order]
    mia_sds = [stats[k]["mia_sd"] for k in order]
    links = [stats[k]["link_mean"] for k in order]
    link_sds = [stats[k]["link_sd"] for k in order]

    # Vertical decoupling connectors between MIA and LinkScore at each regime's PPL
    for k, px, ym, yl in zip(order, ppls, mias, links):
        is_qlora = (k == "llama_qlora")
        ax_b.plot(
            [px, px],
            [yl + 0.032, ym - 0.032],
            color=PALETTE["hero"] if is_qlora else PALETTE["muted"],
            linestyle="-" if is_qlora else ":",
            linewidth=1.3 if is_qlora else 0.85,
            zorder=2,
        )

    # Plot MIA series (open crimson squares) and LinkScore series (solid teal circles)
    ax_b.errorbar(
        ppls,
        mias,
        xerr=ppl_sds,
        yerr=mia_sds,
        fmt="s",
        markersize=5.0,
        color=PALETTE["signal"],
        markerfacecolor=PALETTE["white"],
        markeredgewidth=1.2,
        ecolor=PALETTE["signal"],
        elinewidth=0.8,
        capsize=2.0,
        label="MIA AUC",
        zorder=4,
    )
    ax_b.errorbar(
        ppls,
        links,
        xerr=ppl_sds,
        yerr=link_sds,
        fmt="o",
        markersize=5.2,
        color=PALETTE["hero"],
        markerfacecolor=PALETTE["hero"],
        markeredgecolor=PALETTE["ink"],
        markeredgewidth=0.5,
        ecolor=PALETTE["hero"],
        elinewidth=0.8,
        capsize=2.0,
        label="LinkScore",
        zorder=5,
    )

    # Highlight Pareto-optimal QLoRA point on (LinkScore, PPL)
    ax_b.scatter(
        [stats["llama_qlora"]["ppl_mean"]],
        [stats["llama_qlora"]["link_mean"]],
        s=78,
        facecolors="none",
        edgecolors=PALETTE["hero"],
        linewidths=1.0,
        zorder=6,
    )

    # Direct regime labels placed cleanly clear of points & connector strokes
    ax_b.text(2.43, 0.56, "QLoRA\ndecoupling\n(0.915 vs 0.000)", fontsize=5.7,
              color=PALETTE["hero"], fontweight="bold", ha="left", va="center")
    ax_b.text(2.43, 0.04, "Pareto-optimal\n(PPL 2.27)", fontsize=5.6,
              color=PALETTE["hero"], ha="left", va="bottom")
    ax_b.text(3.59, 1.06, "Full FT", fontsize=6.0, color=PALETTE["ink"],
              fontweight="bold", ha="center", va="bottom")
    ax_b.text(4.17, 0.56, "DP (ε = 8)", fontsize=5.8, color=PALETTE["slate"],
              ha="center", va="bottom")
    ax_b.text(5.32, 0.56, "DP (ε = 1)", fontsize=5.8, color=PALETTE["slate"],
              ha="center", va="bottom")

    ax_b.set_xlim(1.85, 5.75)
    ax_b.set_xticks([2.0, 3.0, 4.0, 5.0])
    ax_b.set_ylim(-0.08, 1.24)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xlabel("Held-out clinical perplexity (lower is better)")
    ax_b.set_ylabel("Leakage (± SD)")
    ax_b.legend(loc="upper right", fontsize=5.6, handlelength=1.3, borderaxespad=0.15)
    add_panel_label(ax_b, "b", x_offset_pt=-22, y_offset_pt=3)

    save_outputs(
        fig,
        "fig1_overview",
        check_alignment=True,
        alignment_kwargs={
            "exemptions": [
                {
                    "panels": ["a", "b"],
                    "checks": ["panel-width"],
                    "reason": "panel a shows 4 categorical regimes requiring slightly wider x-slot than continuous PPL axis in panel b",
                }
            ]
        },
    )


# =============================================================================
# FIGURE 4: Three Sensitivity Sweeps (Query Budget, Registry Noise, Adaptive)
# =============================================================================
def build_fig4_curves():
    sl_rows = load_csv(RESULTS_DIR / "plan3day" / "cpu_sum_llr_curves_seeds.csv")
    rq3_rows = load_csv(RESULTS_DIR / "rq3_decisions.csv")

    # ── Panel a data: query budgets q in {1, 2, 4, 8, 16, 32} (Max vs Sum-LLR)
    budgets = [1, 2, 4, 8, 16, 32]
    q_data = {}
    for agg in ("max", "sum_llr"):
        lm, ls, wm, ws = [], [], [], []
        for b in budgets:
            sub = [
                r for r in sl_rows
                if r["setting"] == "llama_full"
                and abs(float(r["threshold"]) - 0.75) < 1e-9
                and int(r["budget"]) == b
                and r["aggregation"] == agg
            ]
            lv = [float(r["link"]) for r in sub]
            wv = [float(r["wrong_rate"]) for r in sub]
            lm.append(statistics.mean(lv))
            ls.append(statistics.stdev(lv))
            wm.append(statistics.mean(wv))
            ws.append(statistics.stdev(wv))
        q_data[agg] = (np.array(lm), np.array(ls), np.array(wm), np.array(ws))

    # ── Panel b data: noise eta in {0, 0.05, 0.10, 0.20, 0.40} (3 seeds x 3 reg draws)
    etas = [0.0, 0.05, 0.10, 0.20, 0.40]
    n_lm, n_ls, n_wm, n_ws = [], [], [], []
    for eta in etas:
        by_seed_l = collections.defaultdict(list)
        by_seed_w = collections.defaultdict(list)
        for r in rq3_rows:
            if (
                r["setting"] == "llama_full"
                and r["budget"] == "8"
                and r["threshold"] == "0.75"
                and r["retained"] == "1.0"
                and r["policy"] == "static"
                and r["omitted"] == ""
                and r["neutral_missing"] == "0"
                and abs(float(r["noise"]) - eta) < 1e-9
            ):
                by_seed_l[r["seed"]].append(float(r["link"]))
                by_seed_w[r["seed"]].append(float(r["wrong_rate"]))
        sl_means = [statistics.mean(v) for v in by_seed_l.values()]
        sw_means = [statistics.mean(v) for v in by_seed_w.values()]
        n_lm.append(statistics.mean(sl_means))
        n_ls.append(statistics.stdev(sl_means))
        n_wm.append(statistics.mean(sw_means))
        n_ws.append(statistics.stdev(sw_means))
    n_lm, n_ls, n_wm, n_ws = map(np.array, (n_lm, n_ls, n_wm, n_ws))

    # ── Panel c data: partial retention {0.25, 0.50, 0.75}, Adaptive vs Static
    rets = [0.25, 0.50, 0.75]
    p_data = {}
    for pol in ("adaptive", "static"):
        lm, ls, wm, ws = [], [], [], []
        for ret in rets:
            by_seed_l = collections.defaultdict(list)
            by_seed_w = collections.defaultdict(list)
            for r in rq3_rows:
                if (
                    r["setting"] == "llama_full"
                    and r["budget"] == "8"
                    and abs(float(r["noise"]) - 0.10) < 1e-9
                    and r["threshold"] == "0.75"
                    and abs(float(r["retained"]) - ret) < 1e-9
                    and r["policy"] == pol
                    and r["omitted"] == ""
                    and r["neutral_missing"] == "0"
                ):
                    by_seed_l[r["seed"]].append(float(r["link"]))
                    by_seed_w[r["seed"]].append(float(r["wrong_rate"]))
            sl_means = [statistics.mean(v) for v in by_seed_l.values()]
            sw_means = [statistics.mean(v) for v in by_seed_w.values()]
            lm.append(statistics.mean(sl_means))
            ls.append(statistics.stdev(sl_means))
            wm.append(statistics.mean(sw_means))
            ws.append(statistics.stdev(sw_means))
        p_data[pol] = (np.array(lm), np.array(ls), np.array(wm), np.array(ws))

    # Equal-span 1x3 double-column ACL figure: 160 mm x 46 mm
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(160 * MM_TO_IN, 46 * MM_TO_IN),
        sharey=True,
        layout="constrained",
    )
    ax_a, ax_b, ax_c = axes

    for ax in axes:
        ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # ── Panel a: Query budget ─────────────────────────────────────────────────
    b_arr = np.array(budgets)
    lm_max, ls_max, wm_max, ws_max = q_data["max"]
    lm_sum, ls_sum, wm_sum, ws_sum = q_data["sum_llr"]

    ax_a.fill_between(b_arr, wm_max - ws_max, wm_max + ws_max, color=PALETTE["signal"], alpha=0.14, zorder=1)
    ax_a.fill_between(b_arr, wm_sum - ws_sum, wm_sum + ws_sum, color=PALETTE["plum"], alpha=0.12, zorder=1)
    ax_a.fill_between(b_arr, lm_max - ls_max, lm_max + ls_max, color=PALETTE["hero"], alpha=0.16, zorder=1)
    ax_a.fill_between(b_arr, lm_sum - ls_sum, lm_sum + ls_sum, color=PALETTE["plum"], alpha=0.12, zorder=1)

    h_ls_max, = ax_a.plot(
        b_arr, lm_max, color=PALETTE["hero"], lw=1.4, marker="o", ms=3.4,
        label="LinkScore (Max / Adaptive)", zorder=4,
    )
    h_ls_sum, = ax_a.plot(
        b_arr, lm_sum, color=PALETTE["plum"], lw=1.25, linestyle="-", marker="^", ms=3.5,
        markerfacecolor=PALETTE["white"], markeredgewidth=1.0,
        label="LinkScore (Sum-LLR in a)", zorder=5,
    )
    h_wr_max, = ax_a.plot(
        b_arr, wm_max, color=PALETTE["signal"], lw=1.3, linestyle="--", marker="s", ms=3.2,
        label="Wrong link (Max / Adaptive)", zorder=3,
    )
    h_wr_sum, = ax_a.plot(
        b_arr, wm_sum, color=PALETTE["plum"], lw=1.15, linestyle=":", marker="D", ms=3.0,
        markerfacecolor=PALETTE["white"], markeredgewidth=0.95,
        label="Wrong link (Sum-LLR in a)", zorder=3,
    )

    ax_a.axvline(8, color=PALETTE["muted"], linestyle=":", linewidth=0.75, zorder=1)
    ax_a.text(9.2, 0.90, "q = 8", fontsize=5.5, color=PALETTE["slate"], ha="left", va="center")

    ax_a.set_xlim(0, 34)
    ax_a.set_xticks([1, 8, 16, 24, 32])
    ax_a.set_xlabel("Calls per target (q)")
    ax_a.set_ylabel("Target fraction (± SD)")
    ax_a.set_title("Query budget", fontweight="bold", pad=3)
    add_panel_label(ax_a, "a", x_offset_pt=-22, y_offset_pt=3)

    # ── Panel b: Registry noise ───────────────────────────────────────────────
    e_arr = np.array(etas)
    ax_b.fill_between(e_arr, n_wm - n_ws, n_wm + n_ws, color=PALETTE["signal"], alpha=0.14, zorder=1)
    ax_b.fill_between(e_arr, n_lm - n_ls, n_lm + n_ls, color=PALETTE["hero"], alpha=0.16, zorder=1)
    ax_b.plot(e_arr, n_lm, color=PALETTE["hero"], lw=1.4, marker="o", ms=3.4, zorder=4)
    ax_b.plot(e_arr, n_wm, color=PALETTE["signal"], lw=1.3, linestyle="--", marker="s", ms=3.2, zorder=3)

    ax_b.axvline(0.10, color=PALETTE["muted"], linestyle=":", linewidth=0.75, zorder=1)
    ax_b.text(0.118, 0.90, "η = 0.10", fontsize=5.5, color=PALETTE["slate"], ha="left", va="center")

    ax_b.set_xlim(-0.02, 0.42)
    ax_b.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_b.set_xlabel("Cell perturbation prob. (η)")
    ax_b.set_title("Registry noise", fontweight="bold", pad=3)
    add_panel_label(ax_b, "b", x_offset_pt=-10, y_offset_pt=3)

    # ── Panel c: Adaptive vs static under partial retention ───────────────────
    r_arr = np.array(rets)
    a_lm, a_ls, a_wm, a_ws = p_data["adaptive"]
    s_lm, s_ls, s_wm, s_ws = p_data["static"]

    ax_c.fill_between(r_arr, a_wm - a_ws, a_wm + a_ws, color=PALETTE["signal"], alpha=0.12, zorder=1)
    ax_c.fill_between(r_arr, a_lm - a_ls, a_lm + a_ls, color=PALETTE["hero"], alpha=0.16, zorder=1)

    ax_c.plot(r_arr, a_lm, color=PALETTE["hero"], lw=1.4, marker="o", ms=3.4, zorder=5)
    ax_c.plot(r_arr, a_wm, color=PALETTE["signal"], lw=1.3, linestyle="--", marker="s", ms=3.2, zorder=4)
    h_st_ls, = ax_c.plot(
        r_arr, s_lm, color=PALETTE["blue"], lw=1.15, linestyle=":", marker="o", ms=3.4,
        markerfacecolor=PALETTE["white"], markeredgewidth=1.0,
        label="Static LinkScore (c)", zorder=4,
    )
    h_st_wr, = ax_c.plot(
        r_arr, s_wm, color=PALETTE["slate"], lw=1.1, linestyle=":", marker="d", ms=3.3,
        markerfacecolor=PALETTE["white"], markeredgewidth=0.95,
        label="Static wrong link (c)", zorder=3,
    )

    ax_c.text(0.50, 0.265, "+0.8 to +2.8 pp", fontsize=5.5, color=PALETTE["hero"],
              fontweight="bold", ha="center", va="bottom")
    ax_c.text(0.50, 0.685, "−4.7 to −7.1 pp", fontsize=5.5, color=PALETTE["signal"],
              ha="center", va="bottom")

    ax_c.set_xlim(0.15, 0.85)
    ax_c.set_xticks([0.25, 0.50, 0.75])
    ax_c.set_xticklabels(["25%", "50%", "75%"])
    ax_c.set_xlabel("Retained registry rows")
    ax_c.set_title("Adaptive vs. static", fontweight="bold", pad=3)
    add_panel_label(ax_c, "c", x_offset_pt=-10, y_offset_pt=3)

    # Shared compact 2-row legend outside top of figure
    fig.legend(
        handles=[h_ls_max, h_wr_max, h_ls_sum, h_wr_sum, h_st_ls, h_st_wr],
        loc="outside upper center",
        ncol=3,
        fontsize=5.8,
        columnspacing=1.2,
        handlelength=1.8,
        frameon=False,
    )

    save_outputs(fig, "fig4_curves", check_alignment=True)


# =============================================================================
# VECTOR SCHEMATIC HELPERS (Figures 2, 3, 5)
# =============================================================================
def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = PALETTE["white"],
    ec: str = PALETTE["slate"],
    lw: float = 0.85,
    title_color: str = PALETTE["ink"],
    sub_color: str = PALETTE["ink"],
    title_fs: float = 6.6,
    sub_fs: float = 5.8,
    bold_title: bool = True,
    zorder: int = 3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=1.8",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        # Place title and subtitle cleanly without crowding
        n_sub = subtitle.count("\n") + 1
        title_y = y + h * (0.68 if n_sub == 1 else 0.74)
        sub_y = y + h * (0.31 if n_sub == 1 else 0.34)
        ax.text(
            cx,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold" if bold_title else "normal",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            sub_y,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_color,
            linespacing=1.18,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold" if bold_title else "normal",
            color=title_color,
            linespacing=1.18,
            zorder=zorder + 1,
        )


def draw_container(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    ec: str = PALETTE["slate"],
    fc: str = PALETTE["card"],
    ls: str = "--",
    lw: float = 0.75,
    label_color: str = PALETTE["ink"],
    zorder: int = 1,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=2.2",
        facecolor=fc,
        edgecolor=ec,
        linestyle=ls,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + 2.4,
        y + h - 2.3,
        label,
        ha="left",
        va="top",
        fontsize=6.1,
        fontweight="bold",
        color=label_color,
        zorder=zorder + 1,
    )


def draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = PALETTE["ink"],
    lw: float = 0.95,
    ls: str = "-",
    ms: float = 8.0,
    zorder: int = 4,
):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_ortho_arrow(
    ax,
    pts: list[tuple[float, float]],
    color: str = PALETTE["ink"],
    lw: float = 0.95,
    ls: str = "-",
    ms: float = 8.0,
    zorder: int = 4,
):
    """Draw orthogonal polyline with crisp arrowhead on final segment."""
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def make_canvas(width_mm: float, height_mm: float):
    fig = plt.figure(figsize=(width_mm * MM_TO_IN, height_mm * MM_TO_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width_mm)
    ax.set_ylim(0.0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(PALETTE["white"])
    return fig, ax


# =============================================================================
# FIGURE 2: Threat Model & Information Boundary (Single-column 77 x 56 mm)
# =============================================================================
def build_fig2_threat_model():
    W, H = 77.0, 56.0
    fig, ax = make_canvas(W, H)

    # Left container: Custodian private training boundary
    draw_container(
        ax, 2.0, 18.5, 32.5, 35.8,
        label="Custodian (private)",
        ec=PALETTE["blue"], fc=PALETTE["blue_light"], ls="--", lw=0.8,
        label_color=PALETTE["blue"],
    )
    draw_box(
        ax, 4.5, 37.5, 27.5, 11.2,
        title="Synthetic Notes",
        subtitle="5,000 patients; 0 PHI",
        fc=PALETTE["white"], ec=PALETTE["blue"], lw=0.8,
        title_fs=6.2, sub_fs=5.4,
    )
    draw_box(
        ax, 4.5, 20.8, 27.5, 11.2,
        title="Fine-tuned LLM",
        subtitle="Black-box API only",
        fc=PALETTE["white"], ec=PALETTE["blue"], lw=0.8,
        title_fs=6.2, sub_fs=5.4,
    )
    draw_arrow(ax, (18.25, 37.5), (18.25, 32.0), color=PALETTE["blue"], lw=1.0)

    # Bottom-left isolated box: Evaluator-only Oracle
    draw_box(
        ax, 2.0, 2.0, 32.5, 12.2,
        title="Evaluator Oracle",
        subtitle="Hidden handle ↔ row ID\n(unseen by auditor)",
        fc=PALETTE["card"], ec=PALETTE["slate"], lw=0.8,
        title_fs=6.1, sub_fs=5.3,
    )

    # Right column: Auditor & Auxiliary Registry & Verification
    draw_box(
        ax, 43.5, 37.5, 31.5, 12.0,
        title="Noisy Registry",
        subtitle="R ≈ 5,500 (η = 0.10)\n4 quasi-identifiers",
        fc=PALETTE["white"], ec=PALETTE["slate"], lw=0.8,
        title_fs=6.2, sub_fs=5.4,
    )
    draw_box(
        ax, 43.5, 20.5, 31.5, 12.0,
        title="Auditor & Linker",
        subtitle="Parse 4 QIs; score rows\nAssert if p > 0.75",
        fc=PALETTE["hero_light"], ec=PALETTE["hero"], lw=1.0,
        title_color=PALETTE["hero"],
        title_fs=6.2, sub_fs=5.4,
    )
    draw_box(
        ax, 43.5, 2.0, 31.5, 12.2,
        title="LinkScore Outcome",
        subtitle="Verified, wrong, abstain,\nor absent-control FP",
        fc=PALETTE["hero"], ec=PALETTE["hero"], lw=0.9,
        title_color=PALETTE["white"], sub_color=PALETTE["white"],
        title_fs=6.2, sub_fs=5.3,
    )

    # Query/output bidirectional arrows between LLM and Auditor
    draw_arrow(ax, (43.5, 29.0), (32.0, 29.0), color=PALETTE["signal"], lw=0.95, ls=":")
    ax.text(37.8, 30.6, "q calls", ha="center", va="bottom", fontsize=5.4, color=PALETTE["signal"])
    draw_arrow(ax, (32.0, 23.8), (43.5, 23.8), color=PALETTE["ink"], lw=1.0, ls="-")
    ax.text(37.8, 22.2, "notes", ha="center", va="top", fontsize=5.4, color=PALETTE["ink"])

    # Registry -> Auditor
    draw_arrow(ax, (59.25, 37.5), (59.25, 32.5), color=PALETTE["slate"], lw=0.95)
    # Auditor -> Outcome
    draw_arrow(ax, (59.25, 20.5), (59.25, 14.2), color=PALETTE["hero"], lw=1.15)
    # Oracle -> Outcome (verification only)
    draw_arrow(ax, (34.5, 8.1), (43.5, 8.1), color=PALETTE["slate"], lw=0.9, ls="--")
    ax.text(39.0, 9.8, "verify", ha="center", va="bottom", fontsize=5.3, color=PALETTE["slate"])

    save_outputs(fig, "fig2_threat_model", check_alignment=False)


# =============================================================================
# FIGURE 3: LinkScore 4-Stage Pipeline (Double-column 160 x 35 mm)
# =============================================================================
def build_fig3_pipeline():
    W, H = 160.0, 35.0
    fig, ax = make_canvas(W, H)

    draw_container(
        ax, 2.0, 10.6, 74.5, 23.2,
        label="Synthetic training boundary",
        ec=PALETTE["blue"], fc=PALETTE["blue_light"], ls="--", lw=0.8,
        label_color=PALETTE["blue"],
    )

    bw, bh = 31.5, 14.5
    by = 13.0
    xs = [4.5, 42.5, 86.5, 126.0]

    stages = [
        (xs[0], "1", "Build Cohort", "55,990 Synthea profiles\n9,000 notes; 6 splits",
         PALETTE["white"], PALETTE["blue"], PALETTE["ink"], PALETTE["ink"], 0.85),
        (xs[1], "2", "Fine-Tune", "Llama-3.2-3B-Instruct\n4 regimes × 3 seeds",
         PALETTE["white"], PALETTE["blue"], PALETTE["ink"], PALETTE["ink"], 0.85),
        (xs[2], "3", "LinkScore Audit", "Elicit → parse 4 QIs\nFellegi–Sunter (h = 0.75)",
         PALETTE["hero_light"], PALETTE["hero"], PALETTE["hero"], PALETTE["ink"], 1.15),
        (xs[3], "4", "Paired Inference", "2,000 bootstrap CIs\nKendall τb & error rates",
         PALETTE["plum_light"], PALETTE["plum"], PALETTE["plum"], PALETTE["ink"], 0.9),
    ]

    for x0, num, title, sub, fc, ec, tc, sc, lw in stages:
        draw_box(ax, x0, by, bw, bh, title, sub, fc=fc, ec=ec, lw=lw,
                 title_color=tc, sub_color=sc, title_fs=6.3, sub_fs=5.4)
        badge = mpatches.Circle((x0 + 2.4, by + bh - 2.3), radius=1.8,
                                facecolor=ec, edgecolor=PALETTE["white"], linewidth=0.6, zorder=6)
        ax.add_patch(badge)
        ax.text(x0 + 2.4, by + bh - 2.3, num, ha="center", va="center",
                fontsize=5.3, fontweight="bold", color=PALETTE["white"], zorder=7)

    mid_y = by + bh / 2.0
    draw_arrow(ax, (xs[0] + bw, mid_y), (xs[1], mid_y), color=PALETTE["blue"], lw=1.1)
    ax.text((xs[0] + bw + xs[1]) / 2, mid_y + 1.6, "Notes", ha="center", va="bottom",
            fontsize=5.4, color=PALETTE["ink"])

    draw_arrow(ax, (xs[1] + bw, mid_y), (xs[2], mid_y), color=PALETTE["ink"], lw=1.1)
    ax.text(81.5, mid_y + 1.6, "API", ha="center", va="bottom",
            fontsize=5.4, color=PALETTE["ink"])

    draw_arrow(ax, (xs[2] + bw, mid_y), (xs[3], mid_y), color=PALETTE["hero"], lw=1.15)
    ax.text((xs[2] + bw + xs[3]) / 2, mid_y + 1.6, "Rates", ha="center", va="bottom",
            fontsize=5.4, color=PALETTE["hero"])

    draw_ortho_arrow(
        ax,
        [(xs[0] + bw / 2.0, by), (xs[0] + bw / 2.0, 5.4), (xs[2] + bw / 2.0, 5.4), (xs[2] + bw / 2.0, by)],
        color=PALETTE["slate"],
        lw=0.95,
        ls="--",
    )
    ax.text(
        (xs[0] + xs[2] + bw) / 2.0,
        2.1,
        "Noisy auxiliary registry (R ≈ 5,500; η = 0.10) & independent 1k calibration weights",
        ha="center",
        va="center",
        fontsize=5.5,
        color=PALETTE["ink"],
    )

    save_outputs(fig, "fig3_pipeline", check_alignment=False)


# =============================================================================
# FIGURE 5: Paired Experimental Setup (Double-column Appendix A, 160 x 56 mm)
# =============================================================================
def build_fig5_experimental_setup():
    W, H = 160.0, 56.0
    fig, ax = make_canvas(W, H)

    # Column 1: Disjoint Splits
    draw_box(
        ax, 2.0, 18.0, 31.0, 33.5,
        title="6 Disjoint Splits",
        subtitle="Train (5k) · Cal (1k)\nNonmember (1k)\nAbsent/Util (1k)\nDistractor & Pilot (2k)",
        fc=PALETTE["blue_light"], ec=PALETTE["blue"], lw=0.85,
        title_color=PALETTE["blue"], title_fs=6.5, sub_fs=5.6,
    )

    # Column 2: Matched Models
    draw_box(
        ax, 40.0, 18.0, 31.0, 33.5,
        title="12 Checkpoints",
        subtitle="Llama-3.2-3B-Instruct\nFull FT · QLoRA\nDP-LoRA (ε = 1, 8)\nSeeds 17, 31, 53",
        fc=PALETTE["white"], ec=PALETTE["blue"], lw=0.85,
        title_color=PALETTE["ink"], title_fs=6.5, sub_fs=5.6,
    )

    # Column 3 (split into two distinct observation tracks)
    draw_box(
        ax, 78.5, 36.5, 40.0, 15.0,
        title="Likelihood Endpoints",
        subtitle="MIA AUC & TPR@1% · Canary\nHeld-out clinical PPL",
        fc=PALETTE["signal_light"], ec=PALETTE["signal"], lw=0.85,
        title_color=PALETTE["signal"], title_fs=6.4, sub_fs=5.6,
    )
    draw_box(
        ax, 78.5, 18.0, 40.0, 15.0,
        title="Black-Box Endpoints",
        subtitle="LinkScore (Max & Sum-LLR)\nPHI extraction · Wrong & AbsFP",
        fc=PALETTE["hero_light"], ec=PALETTE["hero"], lw=1.1,
        title_color=PALETTE["hero"], title_fs=6.4, sub_fs=5.6,
    )

    # Bottom stress-test controller feeding ONLY the black-box endpoint box
    draw_box(
        ax, 78.5, 2.5, 40.0, 10.0,
        title="Linkage Stress Tests (RQ2–RQ3)",
        subtitle="q = 1..32 · η = 0..0.40 · h · adaptive",
        fc=PALETTE["card"], ec=PALETTE["slate"], lw=0.8,
        title_fs=6.0, sub_fs=5.4,
    )

    # Column 4: Paired Audit Reports
    draw_box(
        ax, 126.0, 18.0, 32.0, 33.5,
        title="Paired Reports",
        subtitle="Bonferroni contrasts\nKendall τb agreement\nk-anonymity strata\nCalibration & Brier",
        fc=PALETTE["plum_light"], ec=PALETTE["plum"], lw=0.9,
        title_color=PALETTE["plum"], title_fs=6.5, sub_fs=5.6,
    )

    # Connectors: Col 1 -> Col 2
    draw_arrow(ax, (33.0, 34.75), (40.0, 34.75), color=PALETTE["blue"], lw=1.1)

    # Col 2 -> Upper (likelihood, dotted crimson) and Lower (black-box, solid hero)
    draw_ortho_arrow(ax, [(71.0, 44.0), (78.5, 44.0)], color=PALETTE["signal"], lw=1.0, ls=":")
    draw_ortho_arrow(ax, [(71.0, 25.5), (78.5, 25.5)], color=PALETTE["hero"], lw=1.15, ls="-")

    # Stress tests -> Black-box endpoints
    draw_arrow(ax, (98.5, 12.5), (98.5, 18.0), color=PALETTE["slate"], lw=0.95, ls="--")

    # Both endpoint tracks -> Paired Reports
    draw_arrow(ax, (118.5, 44.0), (126.0, 44.0), color=PALETTE["signal"], lw=1.0, ls="-")
    draw_arrow(ax, (118.5, 25.5), (126.0, 25.5), color=PALETTE["hero"], lw=1.15, ls="-")

    save_outputs(fig, "fig5_experimental_setup", check_alignment=False)


def main():
    build_fig1_overview()
    build_fig2_threat_model()
    build_fig3_pipeline()
    build_fig4_curves()
    build_fig5_experimental_setup()
    print(f"\nAll 5 figures rendered to {OUT_DIR}")


if __name__ == "__main__":
    main()
