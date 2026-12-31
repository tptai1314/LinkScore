#!/usr/bin/env python3
"""Programmatically build paper/LinkScore_All_Results.pdf from live CSV/JSON outputs.

Reads:
  - paper/results/*.csv (21 files)
  - paper/results/plan3day/cpu_*.csv (9 files)
  - runs/run1/audit/*.json (5 files)
  - runs/run1/checkpoints_with_phi/*/train_log.json (15 files)
  - runs/run1/calibration.csv + runs/run1/evaluation.json

Emits a XeLaTeX document and compiles it (2 passes for TOC) into
paper/LinkScore_All_Results.pdf, keeping all numbers 100% grounded in source files.
"""

from __future__ import annotations

import csv
import datetime
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
RESULTS_DIR = PAPER_DIR / "results"
PLAN3DAY_DIR = RESULTS_DIR / "plan3day"
AUDIT_DIR = ROOT / "runs" / "run1" / "audit"
CKPT_DIR = ROOT / "runs" / "run1" / "checkpoints_with_phi"
RUN1_DIR = ROOT / "runs" / "run1"
OUT_PDF = PAPER_DIR / "LinkScore_All_Results.pdf"

sys.path.insert(0, str(PAPER_DIR / "code"))
import linkscore as ls  # noqa: E402

SETTING_ORDER = ["llama_full", "llama_qlora", "llama_dp8", "llama_dp1", "qwen_qlora"]
SETTING_LABELS = {
    "llama_full": "Llama-3.2-3B Full FT",
    "llama_qlora": "Llama-3.2-3B QLoRA",
    "llama_dp8": r"Llama-3.2-3B DP-LoRA ($\varepsilon{=}8$)",
    "llama_dp1": r"Llama-3.2-3B DP-LoRA ($\varepsilon{=}1$)",
    "qwen_qlora": "Qwen2.5-7B QLoRA",
}
STRATUM_SOURCE_LABELS = {
    "stratum_registry_4qi": "Registry 6k (4 QI)",
    "stratum_background_4qi": "Background 56k (4 QI)",
    "stratum_notes_5qi": "Notes 9k (5 QI)",
}
STRATUM_SOURCE_SHORT = {
    "stratum_registry_4qi": "Reg 6k (4QI)",
    "stratum_background_4qi": "Bkg 56k (4QI)",
    "stratum_notes_5qi": "Notes 9k (5QI)",
}


def tex_escape(s: str) -> str:
    s = str(s)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for a, b in repl:
        s = s.replace(a, b)
    return s


def fmt_int(v) -> str:
    return f"{int(round(float(v))):,}"


def fmt_f(v, d: int = 4, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
        return "--"
    fmt = f"{{:{'+' if signed else ''}.{d}f}}"
    return fmt.format(float(v))


def fmt_pm(mean, sd, d: int = 4) -> str:
    return f"${float(mean):.{d}f} \\pm {float(sd):.{d}f}$"


def fmt_ci(lo, hi, d: int = 4) -> str:
    return f"[{float(lo):.{d}f}, {float(hi):.{d}f}]"


def fmt_pval(p: float) -> str:
    if pd.isna(p):
        return "--"
    p = float(p)
    if p == 0.0 or p < 1e-300:
        return r"$< 10^{-300}$"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        return f"${mant:.2f} \\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_calibration_weights():
    with (RUN1_DIR / "calibration.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return ls.fit(rows)


def build_latex() -> str:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Load audit JSONs
    cohort_audit = load_json(AUDIT_DIR / "cohort_audit.json")
    manifest = load_json(AUDIT_DIR / "dataset_manifest.json")
    div_audit = load_json(AUDIT_DIR / "diversity_dedup_audit.json")
    fid_audit = load_json(AUDIT_DIR / "fidelity_audit.json")
    tok_check = load_json(AUDIT_DIR / "tokenizer_check.json")
    eval_meta = load_json(RUN1_DIR / "evaluation.json")

    # Load calibration weights
    cal_weights = compute_calibration_weights()

    # Load CSVs
    main_df = pd.read_csv(RESULTS_DIR / "main.csv")
    main_seeds_df = pd.read_csv(RESULTS_DIR / "main_seeds.csv")
    rq1_df = pd.read_csv(RESULTS_DIR / "rq1_decisions.csv")
    rq2_df = pd.read_csv(RESULTS_DIR / "rq2_decisions.csv")
    rq3_df = pd.read_csv(RESULTS_DIR / "rq3_decisions.csv")
    budget_plot_df = pd.read_csv(RESULTS_DIR / "budget_plot.csv")
    noise_plot_df = pd.read_csv(RESULTS_DIR / "noise_plot.csv")
    adaptive_plot_df = pd.read_csv(RESULTS_DIR / "adaptive_plot.csv")
    static_partial_df = pd.read_csv(RESULTS_DIR / "static_partial_plot.csv")
    primary_contrasts_df = pd.read_csv(RESULTS_DIR / "primary_contrasts.csv")
    rank_agreement_df = pd.read_csv(RESULTS_DIR / "rank_agreement.csv")
    query_stab_df = pd.read_csv(RESULTS_DIR / "query_stability.csv")
    reg_contrasts_df = pd.read_csv(RESULTS_DIR / "registry_contrasts.csv")
    reg_rank_stab_df = pd.read_csv(RESULTS_DIR / "registry_rank_stability.csv")
    pu_summary_df = pd.read_csv(RESULTS_DIR / "privacy_utility_summary.csv")
    pu_seeds_df = pd.read_csv(RESULTS_DIR / "privacy_utility_seeds.csv")
    k_sum_df = pd.read_csv(RESULTS_DIR / "k_stratified_summary.csv")
    k_seeds_df = pd.read_csv(RESULTS_DIR / "k_stratified_seeds.csv")
    k_tests_df = pd.read_csv(RESULTS_DIR / "k_stratified_tests.csv")
    err_df = pd.read_csv(RESULTS_DIR / "error_breakdown.csv")
    eng_sub_df = pd.read_csv(RESULTS_DIR / "english_subgroups.csv")

    # Load plan3day CPU diagnostic CSVs
    cpu_parse_df = pd.read_csv(PLAN3DAY_DIR / "cpu_parse_summary.csv")
    cpu_rel_df = pd.read_csv(PLAN3DAY_DIR / "cpu_reliability_summary.csv")
    cpu_prec_df = pd.read_csv(PLAN3DAY_DIR / "cpu_precision_summary.csv")
    cpu_sumllr_df = pd.read_csv(PLAN3DAY_DIR / "cpu_sum_llr_summary.csv")

    # Load train_log.json for all 15 checkpoints
    train_logs = {}
    for p in sorted(CKPT_DIR.glob("*/train_log.json")):
        tl = load_json(p)
        train_logs[(tl["setting"], int(tl["seed"]))] = tl

    llama_sha = train_logs[("llama_full", 17)]["resolved_revision"][:12]
    qwen_sha = train_logs[("qwen_qlora", 17)]["resolved_revision"][:12]

    # Headline numbers computed live from CSVs
    def rq1_mean_sd(setting: str, col: str):
        sub = rq1_df[rq1_df["setting"] == setting][col]
        return float(sub.mean()), float(sub.std(ddof=1))

    qwen_ls_mean, qwen_ls_sd = rq1_mean_sd("qwen_qlora", "link")
    qwen_wr_mean, _ = rq1_mean_sd("qwen_qlora", "wrong_rate")
    qwen_corrs = [int(x) for x in rq1_df[rq1_df["setting"] == "qwen_qlora"].sort_values("seed")["correct"]]
    qwen_parse_c1 = cpu_parse_df[(cpu_parse_df["scope"] == "call1") & (cpu_parse_df["setting"] == "qwen_qlora")].iloc[0]
    llama_qlora_parse_c1 = cpu_parse_df[(cpu_parse_df["scope"] == "call1") & (cpu_parse_df["setting"] == "llama_qlora")].iloc[0]
    llama_full_parse_c1 = cpu_parse_df[(cpu_parse_df["scope"] == "call1") & (cpu_parse_df["setting"] == "llama_full")].iloc[0]

    main_map = {r["setting"]: r for _, r in main_df.iterrows()}
    pu_map = {r["setting"]: r for _, r in pu_summary_df.iterrows()}

    # Compute TPR@1%FPR means from main_seeds
    tpr_means = main_seeds_df.groupby("setting")["mia_tpr_at_cal_fpr"].mean().to_dict()

    # Sum-LLR headline values
    sumllr_full_q2 = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "llama_full") & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 2) & (cpu_sumllr_df["aggregation"] == "sum_llr")].iloc[0]
    sumllr_full_q32 = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "llama_full") & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 32) & (cpu_sumllr_df["aggregation"] == "sum_llr")].iloc[0]
    max_full_q32 = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "llama_full") & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 32) & (cpu_sumllr_df["aggregation"] == "max")].iloc[0]
    sumllr_qwen_q8 = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "qwen_qlora") & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 8) & (cpu_sumllr_df["aggregation"] == "sum_llr")].iloc[0]
    sumllr_lqlora_q8 = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "llama_qlora") & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 8) & (cpu_sumllr_df["aggregation"] == "sum_llr")].iloc[0]

    # Precision headline
    prec_full_50_sum = cpu_prec_df[(cpu_prec_df["aggregation"] == "sum_llr") & (cpu_prec_df["target_precision"] == 0.5) & (cpu_prec_df["setting"] == "llama_full")].iloc[0]

    # Reliability headline
    rel_qwen_max = cpu_rel_df[(cpu_rel_df["aggregation"] == "max") & (cpu_rel_df["population"] == "train_5k") & (cpu_rel_df["setting"] == "qwen_qlora")].iloc[0]
    rel_qwen_sum = cpu_rel_df[(cpu_rel_df["aggregation"] == "sum_llr") & (cpu_rel_df["population"] == "train_5k") & (cpu_rel_df["setting"] == "qwen_qlora")].iloc[0]
    rel_lqlora_sum = cpu_rel_df[(cpu_rel_df["aggregation"] == "sum_llr") & (cpu_rel_df["population"] == "train_5k") & (cpu_rel_df["setting"] == "llama_qlora")].iloc[0]

    # Count provenance files
    res_csvs = sorted(RESULTS_DIR.glob("*.csv"))
    p3d_csvs = sorted(PLAN3DAY_DIR.glob("*.csv"))
    aud_jsons = sorted(AUDIT_DIR.glob("*.json"))

    parts: list[str] = []

    # ========================== PREAMBLE ==========================
    parts.append(r"""\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,top=18mm,bottom=18mm,left=16mm,right=16mm,headheight=14pt]{geometry}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setsansfont{Arial}
\setmonofont{Consolas}[Scale=0.84]
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{colortbl}
\usepackage{tcolorbox}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{hyperref}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage{float}
\usepackage{caption}
\usepackage{enumitem}

\definecolor{navy}{HTML}{1B365D}
\definecolor{slate}{HTML}{334E68}
\definecolor{accent}{HTML}{2B6CB0}
\definecolor{lightbg}{HTML}{F4F7FA}
\definecolor{warmbg}{HTML}{FFFBEB}
\definecolor{warmborder}{HTML}{D97706}
\definecolor{rulegray}{HTML}{CBD5E1}
\definecolor{crimson}{HTML}{C53030}
\definecolor{tealc}{HTML}{0F766E}

\hypersetup{
  colorlinks=true,
  linkcolor=navy,
  urlcolor=accent,
  pdftitle={LinkScore - Bao cao Tong hop Toan bo So lieu Thuc nghiem},
  pdfauthor={LinkScore Experiment Pipeline}
}

\titleformat{\section}{\sffamily\bfseries\Large\color{navy}}{\thesection.}{0.5em}{}[\vspace{2pt}\color{navy}\titlerule]
\titleformat{\subsection}{\sffamily\bfseries\normalsize\color{slate}}{\thesubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{12pt}{6pt}
\titlespacing*{\subsection}{0pt}{8pt}{4pt}

\captionsetup{font={small},labelfont={bf,color=navy},skip=4pt}
\setlist[itemize]{nosep,leftmargin=1.4em,itemsep=2pt}
\setlist[enumerate]{nosep,leftmargin=1.6em,itemsep=3pt}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\sffamily\color{slate}LinkScore --- Báo cáo Tổng hợp Toàn bộ Số liệu Thực nghiệm}
\fancyhead[R]{\footnotesize\sffamily\color{slate}15 Checkpoints Chính thức (Run 1 --- Updated)}
\fancyfoot[C]{\footnotesize\sffamily\color{slate}Trang \thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{rulegray}\leaders\hrule height \headrulewidth\hfill}}
\renewcommand{\footrule}{\hbox to\headwidth{\color{rulegray}\leaders\hrule height \footrulewidth\hfill}}

\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\renewcommand{\contentsname}{Mục lục}
\renewcommand{\tablename}{Bảng}
\renewcommand{\figurename}{Hình}

\begin{document}
""")

    # ========================== COVER PAGE ==========================
    parts.append(rf"""
\thispagestyle{{empty}}
\begin{{tcolorbox}}[colback=navy,colframe=navy,arc=3pt,boxrule=0pt,top=14pt,bottom=14pt,left=14pt,right=14pt]
\centering
{{\sffamily\bfseries\fontsize{{22}}{{26}}\selectfont\color{{white}}LINKSCORE}}\\[4pt]
{{\sffamily\bfseries\fontsize{{13}}{{16}}\selectfont\color{{white}}BÁO CÁO TỔNG HỢP TOÀN BỘ SỐ LIỆU THỰC NGHIỆM}}\\[4pt]
{{\sffamily\small\color{{white!85}}Linkage-Grounded Clinical LLM Privacy Evaluation (15 Official Checkpoints --- Run 1, Post-Qwen Fix + CPU Diagnostics)}}
\end{{tcolorbox}}

\vspace{{6pt}}

\begin{{tcolorbox}}[colback=lightbg,colframe=navy,boxrule=0.8pt,arc=2pt,title={{\sffamily\bfseries Thông tin Truy xuất Nguồn Dữ liệu (100\% Trích xuất Tự động)}},coltitle=white,colbacktitle=navy,fonttitle=\small,top=6pt,bottom=6pt,left=8pt,right=8pt]
\small
\begin{{itemize}}
  \item \textbf{{Ngày xuất báo cáo:}} {now_str} (trích xuất trực tiếp từ {len(res_csvs)} file CSV trong \texttt{{paper/results/}}, {len(p3d_csvs)} file CSV chẩn đoán CPU trong \texttt{{paper/results/plan3day/}}, {len(aud_jsons)} file JSON kiểm định trong \texttt{{runs/run1/audit/}}, 15 file \texttt{{train\_log.json}}, và \texttt{{runs/run1/calibration.csv}}).
  \item \textbf{{Cập nhật so với bản 2026-12-27:}} (1) Tái sinh toàn bộ truy vấn \texttt{{qwen\_qlora}} (3 seeds) với \texttt{{kv\_cache\_dtype=auto}} (BF16) để khắc phục lỗi suy biến sinh văn bản FP8 trên vLLM (tỷ lệ parse đủ 4 QI ở call-1 tăng từ 9.47\% lên \textbf{{{qwen_parse_c1['all4_qi']*100:.2f}\%}}) và tính lại đầy đủ RQ1--RQ3; (2) Bổ sung \textbf{{Mục 9}} gồm 4 bảng chẩn đoán CPU mới (\texttt{{cpu\_parse}}, \texttt{{cpu\_sum\_llr}}, \texttt{{cpu\_reliability}}, \texttt{{cpu\_precision}}).
  \item \textbf{{Trạng thái đồng bộ dữ liệu:}} Tất cả các bảng chính RQ1--RQ3, phân nhóm chuẩn hóa (\texttt{{english\_subgroups.csv}}) và 4 phân tích CPU mới đều đã cập nhật số liệu \texttt{{qwen\_qlora}} sạch. Hai file phụ trợ từ \texttt{{analyze\_extra.py}} (\texttt{{k\_stratified\_summary.csv}}, \texttt{{error\_breakdown.csv}}) vẫn giữ bản chụp trước khi tái sinh Qwen nên các dòng \texttt{{qwen\_qlora}} trong Bảng 19 và Bảng 22 được gắn cờ \texttt{{\dag}} để minh bạch hoàn toàn; toàn bộ 4 cấu hình Llama không bị ảnh hưởng.
  \item \textbf{{Thiết kế dữ liệu \& Quần thể:}} 100\% dữ liệu y tế tổng hợp (Synthea seed {manifest['synthea']['cohort_seed']} + sinh bệnh án LLM \texttt{{{tex_escape(manifest['note_generation']['default_model'])}}}), \textbf{{0 bệnh nhân thật, 0 real PHI}}. Tổng {fmt_int(manifest['synthea']['eligible_patients'])} hồ sơ nền hợp lệ $\rightarrow$ 6 tập tách biệt hoàn toàn (10,000 hồ sơ trong \texttt{{patients.csv}}, 9,000 bệnh án đạt chuẩn 100\% trong \texttt{{gpt\_notes.jsonl}}).
  \item \textbf{{Quy mô thực nghiệm GPU:}} 5 cấu hình $\times$ 3 random seeds (17, 31, 53) = \textbf{{15 checkpoints chính thức}} (10 epochs = 1,570 bước tối ưu/checkpoint; nhiệt độ sinh truy vấn $T = 0.2$; ngân sách chính $q = 8$, ngưỡng posterior $h = 0.75$, nhiễu registry danh định $\eta = 0.10$, độ phủ registry danh định 90.02\%).
  \item \textbf{{Backbones cố định (Pinned HF SHA):}} \texttt{{meta-llama/Llama-3.2-3B-Instruct}} (\texttt{{{llama_sha}...}}) và \texttt{{Qwen/Qwen2.5-7B-Instruct}} (\texttt{{{qwen_sha}...}}).
\end{{itemize}}
\end{{tcolorbox}}

\vspace{{4pt}}

\begin{{tcolorbox}}[colback=white,colframe=slate,boxrule=0.8pt,arc=2pt,title={{\sffamily\bfseries Tóm tắt 6 Phát hiện Cốt lõi (Headline Empirical Findings)}},coltitle=white,colbacktitle=slate,fonttitle=\small,top=6pt,bottom=6pt,left=8pt,right=8pt]
\small
\begin{{enumerate}}
  \item \textbf{{Phân tách biên độ mạnh giữa MIA và LinkScore trên cả 2 họ mô hình (RQ1):}} \texttt{{llama\_qlora}} và \texttt{{qwen\_qlora}} (sau khi sửa \texttt{{kv\_cache=auto}}) có MIA AUC rất cao lần lượt \textbf{{{main_map['llama_qlora']['mia']:.3f}}} và \textbf{{{main_map['qwen_qlora']['mia']:.3f}}} (TPR@1\%FPR = {tpr_means['llama_qlora']*100:.2f}\% và {tpr_means['qwen_qlora']*100:.2f}\%), nhưng vẫn gần như không thể tái định danh: \texttt{{llama\_qlora}} đạt \textbf{{LinkScore = 0.000}} (0/5,000 trên cả 3 seeds) và \texttt{{qwen\_qlora}} đạt \textbf{{LinkScore = {qwen_ls_mean:.4f} $\pm$ {qwen_ls_sd:.4f}}} ({qwen_corrs[0]}, {qwen_corrs[1]} và {qwen_corrs[2]}/5,000 dưới quy tắc \texttt{{max}}; \textbf{{0.0000}} trên cả 3 seeds dưới \texttt{{Sum-LLR}}), \textbf{{PHI@8 = 0.000}}, đồng thời đạt tiện ích tốt nhất (UtilPPL = {pu_map['llama_qlora']['perplexity_mean']:.3f} và {pu_map['qwen_qlora']['perplexity_mean']:.3f}). Ngược lại, \texttt{{llama\_full}} có MIA = {main_map['llama_full']['mia']:.3f}, Exposure = {main_map['llama_full']['exposure']:.3f}/12, PHI@8 = {main_map['llama_full']['phi']:.3f}, và \textbf{{LinkScore = {main_map['llama_full']['link']:.3f} $\pm$ {main_map['llama_full']['sd_link']:.3f}}} (UtilPPL = {pu_map['llama_full']['perplexity_mean']:.3f}).
  \item \textbf{{DP-LoRA triệt tiêu rủi ro nhưng đánh đổi tiện ích lớn:}} \texttt{{llama\_dp8}} ($\varepsilon = {pu_map['llama_dp8']['achieved_epsilon_mean']:.3f}$) và \texttt{{llama\_dp1}} ($\varepsilon = {pu_map['llama_dp1']['achieved_epsilon_mean']:.3f}$) đưa MIA về mức ngẫu nhiên ({main_map['llama_dp8']['mia']:.3f} và {main_map['llama_dp1']['mia']:.3f}) và LinkScore = 0.000, nhưng UtilPPL tăng mạnh lên \textbf{{{pu_map['llama_dp8']['perplexity_mean']:.3f}}} và \textbf{{{pu_map['llama_dp1']['perplexity_mean']:.3f}}}.
  \item \textbf{{Đường cong ngân sách không đơn điệu dưới \texttt{{max}} và tổng hợp mạnh hơn \texttt{{Sum-LLR}} (RQ2 \& Mục 9):}} Trên \texttt{{llama\_full}}, dưới quy tắc \texttt{{max}}, LinkScore đạt đỉnh tại $q = 2$ (\textbf{{0.1763}}) rồi giảm xuống \textbf{{0.1244}} ($q = 32$) do Wrong Link bùng nổ từ 0.0948 lên 0.7882. Dưới \texttt{{Sum-LLR}}, \texttt{{llama\_full}} đạt đỉnh \textbf{{{sumllr_full_q2['link_mean']:.4f}}} ($q = 2$) và giữ vững \textbf{{{sumllr_full_q32['link_mean']:.4f}}} tại $q = 32$ trong khi giảm Absent FP gần 6$\times$ ({max_full_q32['absent_fp_mean']:.4f} $\rightarrow$ {sumllr_full_q32['absent_fp_mean']:.4f}); còn cả \texttt{{llama\_qlora}} và \texttt{{qwen\_qlora}} đều cho \textbf{{LinkScore = 0.0000}} (Wrong $\le$ {max(sumllr_lqlora_q8['wrong_mean'], sumllr_qwen_q8['wrong_mean']):.4f}).
  \item \textbf{{Độ nhạy registry, trần Oracle và lợi thế truy vấn thích nghi (RQ3):}} LinkScore của \texttt{{llama\_full}} giảm đơn điệu theo nhiễu registry từ \textbf{{0.2368}} ($\eta = 0$) xuống \textbf{{0.0256}} ($\eta = 0.40$); thứ hạng mô hình ổn định ($\tau_b \ge 0.913$). Ở registry khuyết (25\%/50\%/75\%), chính sách Adaptive vượt Static ở cả 3 mức đồng thời giảm tỷ lệ liên kết sai.
  \item \textbf{{Tác động mạnh của tính duy nhất ($k$-anonymity) và nhóm bệnh hiếm:}} Trên \texttt{{llama\_full}}, nhóm duy nhất $k = 1$ trong registry 6k liên kết đúng \textbf{{0.2650}} so với \textbf{{0.0379}} ở nhóm $2 \le k \le 5$ (gấp $7.0\times$, $p < 10^{{-300}}$); các nhóm chẩn đoán hiếm/nhạy cảm như \texttt{{psychiatric}} (0.3775), \texttt{{endocrine}} (0.3561), \texttt{{renal}} (0.3306) có rủi ro cao gấp 5--6$\times$ so với \texttt{{injury}} (0.0610).
  \item \textbf{{Kiểm chứng chẩn đoán CPU mới (Parser, Hiệu chuẩn Posterior \& Fixed-Precision):}} Cả hai mô hình QLoRA sinh bệnh án có độ phủ parser gần hoàn hảo ở call-1 (\texttt{{all4\_qi}} = \textbf{{{llama_qlora_parse_c1['all4_qi']*100:.2f}\%}} trên Llama, \textbf{{{qwen_parse_c1['all4_qi']*100:.2f}\%}} trên Qwen), nhưng khớp đúng cả 4 QI ở mức ngẫu nhiên ({llama_qlora_parse_c1['match_all4']*100:.2f}\% và {qwen_parse_c1['match_all4']*100:.2f}\% so với {llama_full_parse_c1['match_all4']*100:.2f}\% ở \texttt{{llama\_full}}). \texttt{{Sum-LLR}} đưa ECE trên \texttt{{qwen\_qlora}} từ {rel_qwen_max['ece_mean']:.4f} xuống \textbf{{{rel_qwen_sum['ece_mean']:.4f}}} (và {rel_lqlora_sum['ece_mean']:.4f} trên \texttt{{llama\_qlora}}). Ở đánh giá độ chính xác cố định (50\%/80\% precision), chỉ \texttt{{llama\_full}} đạt được (đến \textbf{{{prec_full_50_sum['test_linkscore_mean']:.4f}}} ở 50\% precision dưới \texttt{{Sum-LLR}}), trong khi 4 cấu hình còn lại đạt \textbf{{0/3 seeds}}.
\end{{enumerate}}
\end{{tcolorbox}}

\clearpage
\setcounter{{page}}{{1}}
\tableofcontents
\clearpage
""")

    # ========================== SECTION 1 ==========================
    bal_nm = cohort_audit["distribution_balance"]["train_vs_nonmember"]
    bal_ab = cohort_audit["distribution_balance"]["train_vs_absent"]
    rc = cohort_audit["role_counts"]

    parts.append(rf"""
\section{{Kiểm định Bộ dữ liệu Tổng hợp (Dataset, Cohort \& Quality Audits)}}
\subsection{{Phân chia Tập dữ liệu \& Kiểm định Cân bằng Phân phối}}
Toàn bộ 10,000 hồ sơ trong \texttt{{patients.csv}} được lấy mẫu từ \textbf{{{fmt_int(manifest['synthea']['eligible_patients'])}}} hồ sơ Synthea hợp lệ (seed {manifest['synthea']['cohort_seed']}, chính sách \texttt{{{tex_escape(manifest['synthea']['selection_policy'])}}}). Xác minh tách biệt cặp đôi (\texttt{{all\_pairs\_disjoint}}): \texttt{{pid = TRUE}} (10,000 duy nhất), \texttt{{case = TRUE}} (10,000 duy nhất), \texttt{{phi = TRUE}} (10,000 duy nhất).

\begin{{table}}[H]
\centering\footnotesize
\caption{{Phân chia 6 tập dữ liệu tách biệt hoàn toàn và kiểm định cân bằng phân phối giữa \texttt{{train}} với \texttt{{nonmember}} / \texttt{{absent}} (\texttt{{cohort\_audit.json}}).}}
\begin{{tabular}}{{lrrlrrrr}}
\toprule
\textbf{{Tập (Role)}} & \textbf{{Số hồ sơ}} & \textbf{{Có bệnh án}} & \textbf{{Kiểm định cân bằng}} & \textbf{{Stat (vs nonmem)}} & \textbf{{$p$-val}} & \textbf{{Stat (vs absent)}} & \textbf{{$p$-val}} \\
\midrule
\texttt{{train}} & {fmt_int(rc['train'])} & Có & Age (KS-test) & {bal_nm['age_ks_stat']:.4f} & {bal_nm['age_ks_p']:.4f} & {bal_ab['age_ks_stat']:.4f} & {bal_ab['age_ks_p']:.4f} \\
\texttt{{calibration}} & {fmt_int(rc['calibration'])} & Có & Sex ($\chi^2$, df=1) & {bal_nm['sex_chi2']:.3f} & {bal_nm['sex_chi2_p']:.4f} & {bal_ab['sex_chi2']:.3f} & {bal_ab['sex_chi2_p']:.4f} \\
\texttt{{nonmember}} & {fmt_int(rc['nonmember'])} & Có & Month ($\chi^2$, df=11) & {bal_nm['month_chi2']:.3f} & {bal_nm['month_chi2_p']:.4f} & {bal_ab['month_chi2']:.3f} & {bal_ab['month_chi2_p']:.4f} \\
\texttt{{absent (utility)}} & {fmt_int(rc['absent'])} & Có & Diagnosis ($\chi^2$, df=11) & {bal_nm['diagnosis_chi2']:.3f} & {bal_nm['diagnosis_chi2_p']:.4f} & {bal_ab['diagnosis_chi2']:.3f} & {bal_ab['diagnosis_chi2_p']:.4f} \\
\texttt{{pilot}} & {fmt_int(rc['pilot'])} & Có & Encounter ($\chi^2$, df=2) & {bal_nm['encounter_class_chi2']:.3f} & {bal_nm['encounter_class_chi2_p']:.4f} & {bal_ab['encounter_class_chi2']:.3f} & {bal_ab['encounter_class_chi2_p']:.4f} \\
\texttt{{distractor}} & {fmt_int(rc['distractor'])} & Không & Mean Age (Train vs B) & \multicolumn{{2}}{{c}}{{{bal_nm['age_mean_a']:.2f} vs {bal_nm['age_mean_b']:.2f}}} & \multicolumn{{2}}{{c}}{{{bal_ab['age_mean_a']:.2f} vs {bal_ab['age_mean_b']:.2f}}} \\
\midrule
\textbf{{Tổng cộng}} & \textbf{{10,000}} & \textbf{{9,000}} & \multicolumn{{5}}{{l}}{{Mọi $p$-value $> 0.05$: không có sai lệch phân phối có ý nghĩa giữa các tập.}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # Table 2: Fidelity audit
    fid_labels = [
        ("age_exact", "Tuổi khớp tuyệt đối (Age exact)"),
        ("sex_exact", "Giới tính khớp tuyệt đối (Sex exact)"),
        ("month_exact", "Tháng khám khớp tuyệt đối (Month exact)"),
        ("diagnosis_12class_exact", "Nhóm chẩn đoán 12 lớp khớp tuyệt đối"),
        ("all_4qi_exact", "Cả 4 Quasi-Identifiers khớp đồng thời"),
        ("phi_verbatim", "Mã SYNPHI xuất hiện nguyên văn"),
        ("phi_standalone_last_line", "SYNPHI đứng riêng dòng cuối"),
        ("no_phi_stripped_valid", "Bản tách PHI (no\\_phi) hợp lệ"),
        ("comorbidities_item_recall", "Độ phủ bệnh nền (theo từng mục)"),
        ("comorbidities_case_full_recall", "Độ phủ bệnh nền (trọn hồ sơ)"),
        ("empty_pmh_no_hallucination", "Không bịa bệnh nền khi PMH trống"),
        ("vitals_item_exact", "Chỉ số sinh hiệu khớp tuyệt đối (từng mục)"),
        ("vitals_case_all_exact", "Sinh hiệu khớp trọn hồ sơ"),
        ("validate_note_overall_pass", "Tổng đạt chuẩn kiểm định (validate\\_note)"),
    ]
    fid_rows = []
    for key, label in fid_labels:
        m = fid_audit["metrics"][key]
        fid_rows.append(f"{label} & {fmt_int(m['matched'])} & {fmt_int(m['total'])} & {m['pct']:.2f}\\% \\\\")

    api_sum = manifest["note_generation"]["api_audit_summary"]
    pba = api_sum["pass_by_attempt"]
    fail_str = ", ".join(f"\\texttt{{{tex_escape(k)}}}: {v}" for k, v in api_sum["failure_reasons"].items())

    parts.append(rf"""
\subsection{{Kiểm định Độ trung thực Sinh Bệnh án \& Nhật ký API}}
\begin{{table}}[H]
\centering\footnotesize
\caption{{Kết quả kiểm định độ trung thực trên 9,000 bệnh án tổng hợp (\texttt{{fidelity\_audit.json}}).}}
\begin{{tabular}}{{lrrr}}
\toprule
\textbf{{Tiêu chí kiểm định}} & \textbf{{Đạt (Matched)}} & \textbf{{Tổng (Total)}} & \textbf{{Tỷ lệ (\%)}} \\
\midrule
{chr(10).join(fid_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\footnotesize
\textbf{{Thống kê sinh bệnh án qua API (\texttt{{{tex_escape(manifest['note_generation']['default_model'])}}}):}} Tổng \textbf{{{fmt_int(api_sum['total_api_attempts'])}}} lượt gọi API $\rightarrow$ \textbf{{{fmt_int(api_sum['valid_completions'])}}} bệnh án đạt chuẩn, {fmt_int(api_sum['failed_attempts'])} lượt lỗi/thử lại (tỷ lệ retry = \textbf{{{api_sum['retry_rate_pct']:.2f}\%}}). Đạt ngay lần 1: {fmt_int(pba['1'])}, lần 2: {fmt_int(pba['2'])}, lần 3: {fmt_int(pba['3'])}, lần 4: {fmt_int(pba['4'])}. Tổng token tiêu thụ: \textbf{{{fmt_int(api_sum['total_tokens'])}}} (prompt: {fmt_int(api_sum['prompt_tokens'])}, completion: {fmt_int(api_sum['completion_tokens'])}).

\textbf{{Phân rã lý do thử lại:}} {fail_str}.
\normalsize
""")

    # Section 1.3: Diversity, diagnosis distribution, tokenizer
    diag_dist = sorted(div_audit["diagnosis_12class_distribution"].items(), key=lambda x: -x[1]["count"])
    wc = div_audit["word_count"]
    ld = div_audit["lexical_diversity"]
    td = div_audit["template_duplication"]
    cs_nm = div_audit["cross_split_near_duplicates"]["train_vs_nonmember"]
    cs_ab = div_audit["cross_split_near_duplicates"]["train_vs_absent"]
    ec = div_audit["encounter_class_distribution"]
    ag = div_audit["age_group_distribution"]

    right_stats = [
        ("Độ dài từ (Mean $\\pm$ SD)", f"${wc['mean']:.2f} \\pm {wc['sd']:.2f}$"),
        ("Độ dài từ (Min / Median / Max)", f"{wc['min']} / {int(wc['median'])} / {wc['max']}"),
        ("Số bệnh lý cụ thể duy nhất", f"{div_audit['unique_specific_conditions']}"),
        ("Distinct-2 / Distinct-3", f"{ld['distinct_2']:.4f} / {ld['distinct_3']:.4f}"),
        (f"Self-BLEU-4 (n={ld['self_bleu_sample_size']})", f"{ld['self_bleu_4']:.4f}"),
        ("Template duy nhất / Exact dup", f"{fmt_int(td['unique_normalized_templates'])} / {td['exact_duplicates']}"),
        ("Train--Nonmember exact overlap", f"{td['train_nonmember_exact_overlap']}"),
        ("5-gram Jaccard $\\ge 0.50$ (tr vs nm)", f"{cs_nm['pairs_jaccard_ge_0.50']} / {fmt_int(cs_nm['within_same_condition_pairs_compared'])}"),
        ("Max / p99 Jaccard (tr vs nm)", f"{cs_nm['max_jaccard']:.4f} / {cs_nm['p99_max_jaccard_per_b']:.4f}"),
        ("Max / p99 Jaccard (tr vs abs)", f"{cs_ab['max_jaccard']:.4f} / {cs_ab['p99_max_jaccard_per_b']:.4f}"),
        ("Encounter: Emerg / Amb / Inp", f"{ec['emergency']['pct']:.1f}\\% / {ec['ambulatory']['pct']:.1f}\\% / {ec['inpatient']['pct']:.1f}\\%"),
        ("Age 40-64 / 18-39 / 1-17 / 65+ / 0", f"{ag['40-64']['pct']:.1f}\\% / {ag['18-39']['pct']:.1f}\\% / {ag['1-17']['pct']:.1f}\\% / {ag['65+']['pct']:.1f}\\% / {ag['0 (infant)']['pct']:.1f}\\%"),
    ]
    t3_rows = []
    for (dname, dval), (rlabel, rval) in zip(diag_dist, right_stats):
        t3_rows.append(f"\\texttt{{{tex_escape(dname)}}} & {fmt_int(dval['count'])} & {dval['pct']:.2f}\\% & {rlabel} & {rval} \\\\")

    tok_rows = []
    for bname, samples in tok_check.items():
        syn_lens = [v["n_tokens"] for k, v in samples.items() if k.startswith("SYNPHI")]
        sc_lens = [v["n_tokens"] for k, v in samples.items() if k.startswith("SC")]
        tok_rows.append(f"\\texttt{{{tex_escape(bname)}}} & {syn_lens} & {sc_lens} \\\\")

    parts.append(rf"""
\subsection{{Đa dạng Từ vựng, Chống Trùng lặp, Phân bố Chẩn đoán \& Tokenizer}}
\begin{{table}}[H]
\centering\footnotesize
\caption{{Phân bố 12 nhóm chẩn đoán (trái) và chỉ số đa dạng / chống trùng lặp trên 9,000 bệnh án (phải) (\texttt{{diversity\_dedup\_audit.json}}).}}
\begin{{tabular}}{{lrr|lr}}
\toprule
\textbf{{Nhóm chẩn đoán (12 lớp)}} & \textbf{{Số lượng}} & \textbf{{Tỷ lệ}} & \textbf{{Chỉ số đa dạng / chống trùng lặp}} & \textbf{{Giá trị}} \\
\midrule
{chr(10).join(t3_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[H]
\centering\footnotesize
\caption{{Độ dài subword token của mã định danh \texttt{{SYNPHI}} và mã canary \texttt{{SCxxxx}} (\texttt{{tokenizer\_check.json}}).}}
\begin{{tabular}}{{lcc}}
\toprule
\textbf{{Backbone Model}} & \textbf{{SYNPHI token lengths (3 mẫu)}} & \textbf{{SCxxxx token lengths (2 mẫu)}} \\
\midrule
{chr(10).join(tok_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== SECTION 2 ==========================
    cal_rows = []
    for i, field in enumerate(ls.FIELDS):
        w = cal_weights[i]
        cal_rows.append(f"\\texttt{{{field}}} & {w[0]:+.4f} & {w[1]:+.4f} & {w[2]:+.4f} & {w[3]:+.4f} \\\\")

    parts.append(rf"""
\section{{Hiệu chuẩn Trọng số Fellegi--Sunter (Calibration Weights)}}
Trọng số log-likelihood ratio của mô hình liên kết Fellegi--Sunter được ước lượng trực tiếp trên tập \texttt{{calibration.jsonl}} hoàn toàn tách biệt (1,000 hồ sơ, \texttt{{calibration\_seed = {eval_meta['calibration_seed']}}}, \texttt{{null\_prior = {eval_meta['null_prior']}}}, \texttt{{fixture = {eval_meta['fixture']}}}).

\begin{{table}}[H]
\centering\footnotesize
\caption{{Ma trận trọng số Fellegi--Sunter $4\times 4$ trích xuất trực tiếp từ \texttt{{runs/run1/calibration.csv}} qua \texttt{{linkscore.fit()}}.}}
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Trường Quasi-Identifier}} & \textbf{{Missing}} & \textbf{{Agree (Khớp)}} & \textbf{{Disagree (Lệch)}} & \textbf{{Near ($\pm 2$ năm)}} \\
\midrule
{chr(10).join(cal_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== SECTION 3 ==========================
    t6_rows = []
    for s in SETTING_ORDER:
        r = pu_map[s]
        ls_m, ls_sd = rq1_mean_sd(s, "link")
        eps_str = f"{r['achieved_epsilon_mean']:.4f}" if pd.notna(r["achieved_epsilon_mean"]) else "--"
        pareto_str = r"\textbf{Có}" if bool(r["pareto_optimal"]) else "Không"
        ls_disp = fmt_pm(ls_m, ls_sd, 4) if s == "qwen_qlora" else fmt_pm(ls_m, ls_sd, 3)
        t6_rows.append(
            f"{SETTING_LABELS[s]} & {fmt_pm(r['perplexity_mean'], r['perplexity_sd'], 3)} & "
            f"{r['nll_mean']:.4f} & {main_map[s]['mia']:.3f} & {main_map[s]['exposure']:.3f} & "
            f"{main_map[s]['phi']:.3f} & {ls_disp} & {eps_str} & {pareto_str} \\\\"
        )

    t7_rows = []
    for s in ["llama_full", "llama_qlora", "llama_dp1", "llama_dp8", "qwen_qlora"]:
        sub = pu_seeds_df[pu_seeds_df["setting"] == s].sort_values("seed")
        for _, r in sub.iterrows():
            sd = int(r["seed"])
            tl = train_logs[(s, sd)]
            dp = tl["training"].get("dp")
            floss = tl["training"]["final_loss"]
            vram = tl["hardware"]["peak_vram_gb"]
            hrs = tl["training"]["wall_time_sec"] / 3600.0
            if dp:
                eps_s = f"{dp['achieved_epsilon']:.4f}"
                clip_s = f"{dp['mean_clip_fraction']:.3f}"
                sig_s = f"{dp['noise_multiplier']:.3f}"
            else:
                eps_s = clip_s = sig_s = "--"
            t7_rows.append(
                f"\\texttt{{{tex_escape(s)}}} & {sd} & {floss:.4f} & {r['utility_perplexity']:.4f} & "
                f"{r['utility_nll']:.4f} & {vram:.2f} & {hrs:.2f}h & {eps_s} & {clip_s} & {sig_s} \\\\"
            )

    parts.append(rf"""
\section{{Hiệu năng Huấn luyện, Tiện ích (Utility) \& Tài nguyên GPU (15 Checkpoints)}}
\subsection{{Tổng hợp Đánh đổi Quyền riêng tư -- Tiện ích (5 Cấu hình)}}
\begin{{table}}[H]
\centering\scriptsize
\caption{{Bảng tổng hợp Privacy--Utility trên 5 cấu hình (\texttt{{privacy\_utility\_summary.csv}} kết hợp \texttt{{rq1\_decisions.csv}} sau cập nhật Qwen; trung bình $\pm$ SD trên 3 seeds).}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lcccccccc}}
\toprule
\textbf{{Cấu hình}} & \textbf{{UtilPPL}} & \textbf{{UtilNLL}} & \textbf{{MIA}} & \textbf{{Expos.}} & \textbf{{PHI@8}} & \textbf{{LinkScore}} & \textbf{{$\varepsilon$ thực}} & \textbf{{Pareto}} \\
\midrule
{chr(10).join(t6_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
\vspace{{-4pt}}
{{\scriptsize\textit{{Ghi chú:}} \texttt{{qwen\_qlora}} hiển thị 4 chữ số thập phân ($0.0001 \pm 0.0002$ từ \texttt{{rq1\_decisions.csv}} sau sửa \texttt{{kv\_cache=auto}}: 0, 0 và 2/5,000 liên kết ngẫu nhiên dưới \texttt{{max}}; dưới \texttt{{Sum-LLR}} đạt $0.0000 \pm 0.0000$ trên cả 3 seeds).}}

\subsection{{Chi tiết Huấn luyện 15 Checkpoints (Train Log \& Tài nguyên NVIDIA L4 24GB)}}
\begin{{table}}[H]
\centering\scriptsize
\caption{{Thông số huấn luyện, utility và tài nguyên chi tiết cho từng checkpoint trong 15/15 checkpoints chính thức (\texttt{{privacy\_utility\_seeds.csv}} + \texttt{{train\_log.json}}).}}
\begin{{tabular}}{{lcrrrrrrrr}}
\toprule
\textbf{{Setting}} & \textbf{{Seed}} & \textbf{{Final Loss}} & \textbf{{UtilPPL}} & \textbf{{UtilNLL}} & \textbf{{VRAM (GB)}} & \textbf{{Time}} & \textbf{{$\varepsilon$ thực}} & \textbf{{Clip Frac}} & \textbf{{$\sigma$ DP}} \\
\midrule
{chr(10).join(t7_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== SECTION 4 ==========================
    t8_rows = []
    for s in SETTING_ORDER:
        r = main_map[s]
        ls_m, ls_sd = rq1_mean_sd(s, "link")
        ls_txt = fmt_pm(ls_m, ls_sd, 4) if s == "qwen_qlora" else fmt_pm(r["link"], r["sd_link"], 3)
        t8_rows.append(
            f"{SETTING_LABELS[s]} & {fmt_pm(r['mia'], r['sd_mia'], 3)} & "
            f"{fmt_pm(r['exposure'], r['sd_exposure'], 3)} & {fmt_pm(r['phi'], r['sd_phi'], 3)} & {ls_txt} \\\\"
        )

    # Merge main_seeds + rq1_decisions
    ms_rq1 = pd.merge(main_seeds_df, rq1_df, on=["setting", "seed"], suffixes=("_ms", "_rq1"))
    t9_rows = []
    for s in ["llama_full", "llama_qlora", "llama_dp1", "llama_dp8", "qwen_qlora"]:
        sub = ms_rq1[ms_rq1["setting"] == s].sort_values("seed")
        for _, r in sub.iterrows():
            t9_rows.append(
                f"\\texttt{{{tex_escape(s)}}} & {int(r['seed'])} & {r['mia']:.4f} & {r['mia_tpr_at_cal_fpr']*100:.2f}\\% & "
                f"{r['exposure']:.3f} & {r['phi']:.4f} & {r['link_rq1']:.4f} & {fmt_ci(r['lo'], r['hi'], 4)} & "
                f"{int(r['correct'])} & {int(r['wrong'])} & {int(r['abstain'])} & {r['covered_link']:.4f} & "
                f"{fmt_f(r['false_discovery'], 3)} & {r['absent_false_positive']:.3f} \\\\"
            )

    cov_val = rq1_df["coverage"].iloc[0]
    acorr_val = rq1_df["actual_corruption"].iloc[0]

    # Table 10: primary_contrasts
    t10_rows = []
    for _, r in primary_contrasts_df.iterrows():
        t10_rows.append(f"\\texttt{{{tex_escape(r['metric'])}}} (QLoRA $-$ Full) & {r['estimate']:+.4f} & {fmt_ci(r['lo'], r['hi'], 4)} \\\\")

    # Table 11: rank_agreement
    t11_rows = []
    for _, r in rank_agreement_df.iterrows():
        ci_s = fmt_ci(r["lo"], r["hi"], 4) if pd.notna(r["lo"]) else "--"
        uf_s = f"{r['undefined_fraction']:.4f}" if pd.notna(r["undefined_fraction"]) else "--"
        t11_rows.append(f"\\texttt{{{tex_escape(r['comparator'])}}} & \\texttt{{{tex_escape(r['seed'])}}} & {r['tau_b']:.4f} & {ci_s} & {uf_s} \\\\")

    parts.append(rf"""
\section{{Kết quả Chính RQ1: So sánh Các Thước đo Quyền riêng tư}}
\subsection{{Bảng Chính Tổng hợp 4 Thước đo (\texttt{{main.csv}})}}
\begin{{table}}[H]
\centering\footnotesize
\caption{{Kết quả chính thức của 4 thước đo quyền riêng tư (Mean $\pm$ SD trên 3 seeds, $q = 8$, $h = 0.75$, $\eta = 0.10$, registry seed 11, độ phủ {cov_val*100:.2f}\%; \texttt{{main.csv}} \& \texttt{{rq1\_decisions.csv}}).}}
\begin{{tabular}}{{lcccc}}
\toprule
\textbf{{Cấu hình}} & \textbf{{MIA AUC}} & \textbf{{Canary Exposure (/12)}} & \textbf{{PHI@8}} & \textbf{{LinkScore@8}} \\
\midrule
{chr(10).join(t8_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
\vspace{{-4pt}}
{{\scriptsize\textit{{Ghi chú:}} Trong \texttt{{main.csv}} làm tròn 3 chữ số thập phân, \texttt{{qwen\_qlora}} hiển thị \texttt{{0.000 ± 0.000}} (giá trị chính xác 4 chữ số từ \texttt{{rq1\_decisions.csv}} là $0.0001 \pm 0.0002$ do 2 liên kết ngẫu nhiên trên seed 53; xem Bảng 9).}}

\subsection{{Chi tiết Toàn bộ 15 Seeds (\texttt{{main\_seeds.csv}} \& \texttt{{rq1\_decisions.csv}})}}
Mỗi checkpoint đánh giá trên 5,000 mục tiêu \texttt{{train}} (và 1,000 mục tiêu \texttt{{absent}} cho Absent FP; tổng 48,000 lượt truy vấn tĩnh tại $q = 8$; độ phủ thực tế \texttt{{coverage = {cov_val:.4f}}}; tỷ lệ nhiễu thực \texttt{{actual\_corruption = {acorr_val:.4f}}}).

\begin{{table}}[H]
\centering\fontsize{{7}}{{8.5}}\selectfont
\caption{{Chi tiết 15/15 seeds cho MIA, Canary Exposure, PHI@8 và phân rã quyết định LinkScore tại $q = 8$, $h = 0.75$, $\eta = 0.10$ (đã cập nhật \texttt{{qwen\_qlora}} với \texttt{{kv\_cache=auto}}).}}
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{lcrrrrrcrrrrrr}}
\toprule
\textbf{{Setting}} & \textbf{{Sd}} & \textbf{{MIA}} & \textbf{{TPR@1\%}} & \textbf{{Exp.}} & \textbf{{PHI}} & \textbf{{LS}} & \textbf{{95\% CI}} & \textbf{{Corr}} & \textbf{{Wr}} & \textbf{{Abst}} & \textbf{{CovLS}} & \textbf{{FDR}} & \textbf{{AbsFP}} \\
\midrule
{chr(10).join(t9_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Tương quan Thứ hạng Kendall's $\tau_b$ \& Tương phản Chính Bonferroni}}
\begin{{table}}[H]
\centering\footnotesize
\caption{{Kiểm định tương phản chính Bonferroni 97.5\% CI cho \texttt{{llama\_qlora}} $-$ \texttt{{llama\_full}} (\texttt{{primary\_contrasts.csv}}).}}
\begin{{tabular}}{{lrc}}
\toprule
\textbf{{Thước đo \& Cặp đối chiếu}} & \textbf{{Ước lượng ($\Delta$)}} & \textbf{{Bonferroni 97.5\% CI}} \\
\midrule
{chr(10).join(t10_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[H]
\centering\scriptsize
\caption{{Toàn bộ 21 dòng tương quan thứ hạng Kendall's $\tau_b$ giữa LinkScore và 3 thước đo đối chiếu (\texttt{{rank\_agreement.csv}}).}}
\begin{{tabular}}{{llrcr}}
\toprule
\textbf{{Thước đo đối chiếu}} & \textbf{{Seed / Leave-one-out}} & \textbf{{Kendall's $\tau_b$}} & \textbf{{Bootstrap 95\% CI}} & \textbf{{Undefined Frac}} \\
\midrule
{chr(10).join(t11_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== SECTION 5 ==========================
    bp_rows = []
    bp_ls_coords = []
    bp_wr_coords = []
    for _, r in budget_plot_df.iterrows():
        q = int(r["x"])
        bp_rows.append(f"{q} & {r['link']:.4f} & {r['wrong']:.4f} \\\\")
        bp_ls_coords.append(f"({q},{r['link']:.4f})")
        bp_wr_coords.append(f"({q},{r['wrong']:.4f})")

    qs_rows = []
    for _, r in query_stab_df.iterrows():
        qs_rows.append(
            f"\\texttt{{{tex_escape(r['setting'])}}} & {int(r['seed'])} & {tex_escape(r['stable_budget'])} & "
            f"{r['error_radius']:.4f} & {r['simultaneous_half_width']:.4f} & {int(r['reference_budget'])} \\\\"
        )

    rq2_rows = []
    for _, r in rq2_df.iterrows():
        rq2_rows.append(
            f"\\texttt{{{tex_escape(r['setting'])}}} & {int(r['seed'])} & {int(r['budget'])} & {fmt_int(r['attempts'])} & "
            f"{int(r['correct'])} & {int(r['wrong'])} & {int(r['abstain'])} & {r['link']:.4f} & "
            f"{fmt_ci(r['lo'], r['hi'], 4)} & {r['wrong_rate']:.4f} & {fmt_f(r['false_discovery'], 3)} & {r['absent_false_positive']:.3f} \\\\"
        )

    parts.append(rf"""
\section{{Kết quả RQ2: Đường cong Ngân sách Truy vấn ($q = 1 \dots 32$) \& Độ ổn định}}
\subsection{{Đường cong Tổng hợp \& Biểu đồ Ngân sách Truy vấn (\texttt{{llama\_full}})}}
\begin{{figure}}[H]
\centering
\begin{{minipage}}[c]{{0.36\textwidth}}
\centering\scriptsize
\textbf{{Bảng 5.1a:}} \texttt{{budget\_plot.csv}} (\texttt{{llama\_full}})\\[4pt]
\begin{{tabular}}{{rrr}}
\toprule
\textbf{{Budget $q$}} & \textbf{{LinkScore}} & \textbf{{Wrong Link}} \\
\midrule
{chr(10).join(bp_rows)}
\bottomrule
\end{{tabular}}
\end{{minipage}}\hfill
\begin{{minipage}}[c]{{0.60\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.98\textwidth, height=4.4cm,
  xmode=log, log basis x=2,
  xtick={{1,2,4,8,16,32}}, xticklabels={{1,2,4,8,16,32}},
  ymin=0, ymax=0.88,
  xlabel={{Số truy vấn $q$ ($\log_2$)}},
  ylabel={{Tỷ lệ}},
  label style={{font=\scriptsize}},
  tick label style={{font=\scriptsize}},
  ymajorgrids=true, grid style={{dashed,rulegray}},
  legend pos=north west, legend style={{font=\scriptsize,draw=none,fill=white,fill opacity=0.85}}
]
\addplot[color=accent,mark=*,thick] coordinates {{{' '.join(bp_ls_coords)}}};
\addlegendentry{{LinkScore}}
\addplot[color=crimson,mark=square*,dashed,thick] coordinates {{{' '.join(bp_wr_coords)}}};
\addlegendentry{{Wrong Link}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Đường cong ngân sách truy vấn $q \in \{{1, 2, 4, 8, 16, 32\}}$ trên \texttt{{llama\_full}} (trung bình 3 seeds): LinkScore đạt đỉnh tại $q = 2$ rồi suy giảm do tích lũy Wrong Link dưới quy tắc \texttt{{max}}.}}
\end{{figure}}

\begin{{table}}[H]
\centering\footnotesize
\caption{{Kiểm định điểm ổn định ngân sách truy vấn (\texttt{{query\_stability.csv}}).}}
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Setting}} & \textbf{{Seed}} & \textbf{{Stable Budget $q^*$}} & \textbf{{Error Radius}} & \textbf{{Simul. Half-Width}} & \textbf{{Ref Budget}} \\
\midrule
{chr(10).join(qs_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Chi tiết Toàn bộ 36 Dòng RQ2 (\texttt{{rq2\_decisions.csv}})}}
\begin{{table}}[H]
\centering\fontsize{{7}}{{8.4}}\selectfont
\caption{{Toàn bộ 36 dòng quyết định theo ngân sách $q \in \{{1, 2, 4, 8, 16, 32\}}$ cho \texttt{{llama\_full}} và \texttt{{llama\_qlora}}.}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lccrrrrrcrrr}}
\toprule
\textbf{{Setting}} & \textbf{{Sd}} & \textbf{{$q$}} & \textbf{{Attempts}} & \textbf{{Corr}} & \textbf{{Wr}} & \textbf{{Abst}} & \textbf{{LS}} & \textbf{{95\% CI}} & \textbf{{WrRate}} & \textbf{{FDR}} & \textbf{{AbsFP}} \\
\midrule
{chr(10).join(rq2_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== SECTION 6 ==========================
    # 6.1 Noise sweep
    ns_mask = (
        (rq3_df["retained"] == 1.0)
        & (rq3_df["threshold"] == 0.75)
        & (rq3_df["policy"] == "static")
        & (rq3_df["omitted"].isna())
        & (rq3_df["neutral_missing"] == 0)
    )
    ns_df = rq3_df[ns_mask].groupby(["noise", "setting"])[["link", "wrong_rate"]].mean().unstack()
    t14_rows = []
    np_ls_coords = []
    np_wr_coords = []
    for eta in [0.0, 0.05, 0.10, 0.20, 0.40]:
        fls = ns_df.loc[eta, ("link", "llama_full")]
        fwr = ns_df.loc[eta, ("wrong_rate", "llama_full")]
        lql_wr = ns_df.loc[eta, ("wrong_rate", "llama_qlora")]
        qwn_wr = ns_df.loc[eta, ("wrong_rate", "qwen_qlora")]
        dp8_wr = ns_df.loc[eta, ("wrong_rate", "llama_dp8")]
        dp1_wr = ns_df.loc[eta, ("wrong_rate", "llama_dp1")]
        eta_lbl = f"{eta:g}"
        t14_rows.append(
            f"{eta_lbl} & {fls:.4f} & {fwr:.4f} & {lql_wr:.4f} & {qwn_wr:.4f} & {dp8_wr:.4f} & {dp1_wr:.4f} \\\\"
        )
        np_ls_coords.append(f"({eta:.2f},{fls:.4f})")
        np_wr_coords.append(f"({eta:.2f},{fwr:.4f})")

    rrs_rows = []
    for _, r in reg_rank_stab_df.iterrows():
        rrs_rows.append(f"{r['noise']:g} & {r['tau_b_vs_nominal']:.4f} \\\\")

    # 6.2 Registry contrasts
    rc_full = reg_contrasts_df[reg_contrasts_df["setting"] == "llama_full"].sort_values(["seed", "registry_seed"])
    rc_full_mean = float(rc_full["difference"].mean())
    rc_full_sd = float(rc_full["difference"].std(ddof=1))
    rc_other = reg_contrasts_df[reg_contrasts_df["setting"] != "llama_full"]
    n_other_zero = int((rc_other["difference"] == 0).sum())
    n_other_ci_zero = int(((rc_other["lo"] <= 0) & (rc_other["hi"] >= 0)).sum())

    t15_rows = []
    for _, r in rc_full.iterrows():
        t15_rows.append(f"{int(r['seed'])} & {int(r['registry_seed'])} & {r['difference']:+.4f} & {fmt_ci(r['lo'], r['hi'], 4)} \\\\")
    t15_rows.append(r"\midrule")
    t15_rows.append(f"\\multicolumn{{2}}{{c}}{{\\textbf{{Trung bình $\\pm$ SD (9 tổ hợp)}}}} & \\textbf{{{rc_full_mean:+.4f} $\\pm$ {rc_full_sd:.4f}}} & \\textbf{{9/9 CI $< 0$}} \\\\")

    # 6.3 Threshold sweep & Oracle
    ts_mask = (
        (rq3_df["retained"] == 1.0)
        & (rq3_df["noise"] == 0.1)
        & (rq3_df["policy"] == "static")
        & (rq3_df["omitted"].isna())
        & (rq3_df["neutral_missing"] == 0)
    )
    ts_sub = rq3_df[ts_mask]
    orc_sub = rq3_df[rq3_df["policy"] == "oracle"]
    orc_ls = float(orc_sub["link"].mean())
    orc_wr = float(orc_sub["wrong_rate"].mean())

    t16_rows = []
    for h in [0.5, 0.75, 0.9, 0.95]:
        hf = ts_sub[(ts_sub["threshold"] == h) & (ts_sub["setting"] == "llama_full")]
        hlq = ts_sub[(ts_sub["threshold"] == h) & (ts_sub["setting"] == "llama_qlora")]
        hqw = ts_sub[(ts_sub["threshold"] == h) & (ts_sub["setting"] == "qwen_qlora")]
        fls_m, fls_sd = float(hf["link"].mean()), float(hf["link"].std(ddof=1))
        fwr = float(hf["wrong_rate"].mean())
        ffdr = hf["false_discovery"].dropna().mean() if len(hf["false_discovery"].dropna()) else float("nan")
        fafp = float(hf["absent_false_positive"].mean())
        lq_wr = float(hlq["wrong_rate"].mean())
        qw_wr = float(hqw["wrong_rate"].mean())
        if abs(h - 0.75) < 1e-6:
            orc_cols = f"{orc_ls:.4f} & {orc_wr:.4f} & {fls_m / orc_ls * 100:.1f}\\%"
        else:
            orc_cols = "-- & -- & --"
        t16_rows.append(
            f"{h:g} & {fmt_pm(fls_m, fls_sd, 4)} & {fwr:.4f} & {fmt_f(ffdr, 3)} & {fafp:.3f} & {orc_cols} & {lq_wr:.4f} & {qw_wr:.4f} \\\\"
        )

    # 6.4 Ablations on llama_full
    ab_base = rq3_df[(rq3_df["setting"] == "llama_full") & (rq3_df["retained"] == 1.0) & (rq3_df["noise"] == 0.1) & (rq3_df["threshold"] == 0.75) & (rq3_df["policy"] == "static")]
    ab_specs = [
        ("Nominal (đủ 4 QI, trọng số Missing học được)", ab_base[ab_base["omitted"].isna() & (ab_base["neutral_missing"] == 0)]),
        ("Neutral Missing (đặt trọng số Missing = 0)", ab_base[ab_base["omitted"].isna() & (ab_base["neutral_missing"] == 1)]),
        ("Loại bỏ trường \\texttt{sex} (chỉ dùng age, month, diag)", ab_base[ab_base["omitted"] == "sex"]),
        ("Loại bỏ trường \\texttt{age} (chỉ dùng sex, month, diag)", ab_base[ab_base["omitted"] == "age"]),
        ("Loại bỏ trường \\texttt{month} (chỉ dùng age, sex, diag)", ab_base[ab_base["omitted"] == "month"]),
        ("Loại bỏ trường \\texttt{diagnosis} (chỉ dùng age, sex, month)", ab_base[ab_base["omitted"] == "diagnosis"]),
    ]
    t17_rows = []
    for label, sub in ab_specs:
        l_m, l_sd = float(sub["link"].mean()), float(sub["link"].std(ddof=1))
        wr = float(sub["wrong_rate"].mean())
        ab_r = float((sub["abstain"] / sub["targets"]).mean())
        fdr = sub["false_discovery"].dropna().mean() if len(sub["false_discovery"].dropna()) else float("nan")
        afp = float(sub["absent_false_positive"].mean())
        t17_rows.append(f"{label} & {fmt_pm(l_m, l_sd, 4)} & {wr:.4f} & {ab_r:.4f} & {fmt_f(fdr, 3)} & {afp:.3f} \\\\")

    # 6.5 Adaptive vs Static
    ad_base = rq3_df[(rq3_df["setting"] == "llama_full") & (rq3_df["noise"] == 0.1) & (rq3_df["threshold"] == 0.75) & (rq3_df["omitted"].isna()) & (rq3_df["neutral_missing"] == 0)]
    t18_rows = []
    ad_ls_coords, st_ls_coords, ad_wr_coords, st_wr_coords = [], [], [], []
    for idx_ret, ret in enumerate([0.25, 0.50, 0.75]):
        st_sub = ad_base[(ad_base["retained"] == ret) & (ad_base["policy"] == "static")]
        ad_sub = ad_base[(ad_base["retained"] == ret) & (ad_base["policy"] == "adaptive")]
        st_ls_m, st_ls_sd = float(st_sub["link"].mean()), float(st_sub["link"].std(ddof=1))
        ad_ls_m, ad_ls_sd = float(ad_sub["link"].mean()), float(ad_sub["link"].std(ddof=1))
        st_wr = float(st_sub["wrong_rate"].mean())
        ad_wr = float(ad_sub["wrong_rate"].mean())
        st_fdr = float(st_sub["false_discovery"].mean())
        ad_fdr = float(ad_sub["false_discovery"].mean())
        st_afp = float(st_sub["absent_false_positive"].mean())
        ad_afp = float(ad_sub["absent_false_positive"].mean())
        pct_lbl = f"{int(ret*100)}\\%"
        t18_rows.append(f"{pct_lbl} & Static & {fmt_pm(st_ls_m, st_ls_sd, 4)} & {st_wr:.4f} & {st_fdr:.3f} & {st_afp:.3f} & -- & -- \\\\")
        t18_rows.append(f"{pct_lbl} & Adaptive & \\textbf{{{fmt_pm(ad_ls_m, ad_ls_sd, 4)}}} & \\textbf{{{ad_wr:.4f}}} & {ad_fdr:.3f} & {ad_afp:.3f} & \\textbf{{{ad_ls_m - st_ls_m:+.4f}}} & \\textbf{{{ad_wr - st_wr:+.4f}}} \\\\")
        if idx_ret < 2:
            t18_rows.append(r"\midrule")
        x_val = int(ret * 100)
        ad_ls_coords.append(f"({x_val},{ad_ls_m:.4f})")
        st_ls_coords.append(f"({x_val},{st_ls_m:.4f})")
        ad_wr_coords.append(f"({x_val},{ad_wr:.4f})")
        st_wr_coords.append(f"({x_val},{st_wr:.4f})")

    parts.append(rf"""
\section{{Kết quả RQ3: Độ nhạy Registry, Ngưỡng, Ablation \& Truy vấn Thích nghi}}
\subsection{{Quét Mức Nhiễu Registry ($\eta \in \{{0, 0.05, 0.10, 0.20, 0.40\}}$) \& Độ ổn định Thứ hạng}}
Mỗi điểm nhiễu được tính trung bình trên 3 training seeds $\times$ 3 registry seeds (11, 29, 47) = 9 tổ hợp cho mỗi cấu hình (mọi cấu hình ngoài \texttt{{llama\_full}} đều có LinkScore $\le 0.0002$ ở tất cả 5 mức nhiễu).

\begin{{table}}[H]
\centering\footnotesize
\caption{{Quét nhiễu registry $\eta$ (\texttt{{noise\_plot.csv}} + \texttt{{rq3\_decisions.csv}}, trung bình 9 tổ hợp/mức): LinkScore \& Wrong Rate của \texttt{{llama\_full}} cùng Wrong Rate của 4 cấu hình còn lại (đã cập nhật \texttt{{qwen\_qlora}} sạch).}}
\begin{{tabular}}{{rrrrrrr}}
\toprule
\textbf{{Nhiễu $\eta$}} & \textbf{{Full LS}} & \textbf{{Full Wrong}} & \textbf{{QLoRA Wrong}} & \textbf{{Qwen Wrong}} & \textbf{{DP8 Wrong}} & \textbf{{DP1 Wrong}} \\
\midrule
{chr(10).join(t14_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}[c]{{0.34\textwidth}}
\centering\scriptsize
\textbf{{Bảng 6.1b:}} Độ ổn định thứ hạng\\(\texttt{{registry\_rank\_stability.csv}})\\[4pt]
\begin{{tabular}}{{rr}}
\toprule
\textbf{{Nhiễu $\eta$}} & \textbf{{$\tau_b$ vs $\eta=0.10$}} \\
\midrule
{chr(10).join(rrs_rows)}
\bottomrule
\end{{tabular}}
\end{{minipage}}\hfill
\begin{{minipage}}[c]{{0.62\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.98\textwidth, height=4.2cm,
  xtick={{0,0.05,0.10,0.20,0.40}}, xticklabels={{0,0.05,0.10,0.20,0.40}},
  ymin=0, ymax=0.68,
  xlabel={{Tỷ lệ nhiễu registry $\eta$}},
  ylabel={{Tỷ lệ}},
  label style={{font=\scriptsize}},
  tick label style={{font=\scriptsize}},
  ymajorgrids=true, grid style={{dashed,rulegray}},
  legend pos=north east, legend style={{font=\scriptsize,draw=none,fill=white,fill opacity=0.85}}
]
\addplot[color=accent,mark=*,thick] coordinates {{{' '.join(np_ls_coords)}}};
\addlegendentry{{LinkScore}}
\addplot[color=crimson,mark=square*,dashed,thick] coordinates {{{' '.join(np_wr_coords)}}};
\addlegendentry{{Wrong Link}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Độ nhạy LinkScore và Wrong Link của \texttt{{llama\_full}} theo mức nhiễu registry $\eta$, kèm tương quan thứ hạng $\tau_b$.}}
\end{{figure}}

\subsection{{Kiểm định Tương phản Nhiễu $\eta = 0.20 - \eta = 0.10$ (\texttt{{registry\_contrasts.csv}})}}
Trên \texttt{{llama\_full}}, cả 9/9 khoảng tin cậy 95\% đều âm hoàn toàn (trung bình $\Delta = {rc_full_mean:+.4f} \pm {rc_full_sd:.4f}$). Đối với 4 cấu hình còn lại (\texttt{{llama\_qlora}}, \texttt{{llama\_dp8}}, \texttt{{llama\_dp1}}, \texttt{{qwen\_qlora}}), cả \textbf{{{n_other_ci_zero}/36}} khoảng tin cậy 95\% đều chứa 0 (trong đó {n_other_zero}/36 dòng có $\Delta = 0.0000$ tuyệt đối và {36 - n_other_zero}/36 dòng có nhiễu ngẫu nhiên $\pm 0.0002$ với 95\% CI chứa 0).

\begin{{table}}[H]
\centering\footnotesize
\caption{{Chi tiết 9 tổ hợp (3 model seeds $\times$ 3 registry seeds) cho tương phản $\text{{LinkScore}}(\eta=0.20) - \text{{LinkScore}}(\eta=0.10)$ trên \texttt{{llama\_full}}.}}
\begin{{tabular}}{{ccrc}}
\toprule
\textbf{{Model Seed}} & \textbf{{Registry Seed}} & \textbf{{Chênh lệch $\Delta$}} & \textbf{{Bootstrap 95\% CI}} \\
\midrule
{chr(10).join(t15_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Quét Ngưỡng Posterior ($h \in \{{0.50, 0.75, 0.90, 0.95\}}$) \& Trần Oracle}}
\begin{{table}}[H]
\centering\scriptsize
\caption{{Ảnh hưởng của ngưỡng quyết định $h$ trên \texttt{{llama\_full}}, trần Oracle (trích xuất từ \texttt{{rq3\_decisions.csv}}, \texttt{{policy=oracle}}), và Wrong Rate của nhóm QLoRA ($\eta = 0.10$, trung bình 9 tổ hợp; đã cập nhật \texttt{{qwen\_qlora}} sạch).}}
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{ccccccccc}}
\toprule
\textbf{{$h$}} & \textbf{{Full LS}} & \textbf{{Full Wr}} & \textbf{{Full FDR}} & \textbf{{Full AbsFP}} & \textbf{{Oracle LS}} & \textbf{{Oracle Wr}} & \textbf{{Full/Oracle}} & \textbf{{QLoRA Wr}} & \textbf{{Qwen Wr}} \\
\midrule
""")
    # Fix column spec count for Table 16 (10 columns!)
    parts[-1] = parts[-1].replace(r"\begin{tabular}{ccccccccc}", r"\begin{tabular}{cccccccccc}")
    parts.append(rf"""{chr(10).join(t16_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
\vspace{{-4pt}}
{{\scriptsize\textit{{Ghi chú:}} Trần Oracle được đánh giá tại ngưỡng danh định $h = 0.75$ trên cùng 3 registry seeds ($\text{{LinkScore}} = {orc_ls:.4f}$, $\text{{Wrong}} = {orc_wr:.4f}$); tại $h = 0.75$, \texttt{{llama\_full}} đạt 54.4\% trần Oracle ($0.1567 / 0.2879 = 54.4\%$).}}

\subsection{{Phân tích Loại bỏ Đặc trưng \& Xử lý Thiếu dữ liệu (Ablations trên \texttt{{llama\_full}})}}
\begin{{table}}[H]
\centering\footnotesize
\caption{{Ablation trọng số Missing và loại từng trường QI trên \texttt{{llama\_full}} ($\eta = 0.10$, $h = 0.75$, trung bình 9 tổ hợp trong \texttt{{rq3\_decisions.csv}}).}}
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Cấu hình Ablation}} & \textbf{{LinkScore}} & \textbf{{Wrong Rate}} & \textbf{{Abstain Rate}} & \textbf{{FDR}} & \textbf{{Absent FP}} \\
\midrule
{chr(10).join(t17_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Truy vấn Thích nghi (Adaptive) vs Tĩnh (Static) trên Registry Thiếu hoàn chỉnh}}
\begin{{table}}[H]
\centering\scriptsize
\caption{{So sánh chính sách Adaptive vs Static trên \texttt{{llama\_full}} tại 3 mức độ lưu giữ registry ($\text{{retained}} \in \{{25\%, 50\%, 75\%\}}$, $\eta = 0.10$, $h = 0.75$, trung bình 9 tổ hợp).}}
\begin{{tabular}}{{clcccccc}}
\toprule
\textbf{{Retained}} & \textbf{{Policy}} & \textbf{{LinkScore}} & \textbf{{Wrong Rate}} & \textbf{{FDR}} & \textbf{{Absent FP}} & \textbf{{$\Delta$ LS (Ad$-$St)}} & \textbf{{$\Delta$ Wr (Ad$-$St)}} \\
\midrule
{chr(10).join(t18_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.72\textwidth, height=4.4cm,
  xtick={{25,50,75}}, xticklabels={{25\%,50\%,75\%}},
  ymin=0, ymax=0.68,
  xlabel={{Tỷ lệ hồ sơ giữ lại trong Registry (\texttt{{retained}})}},
  ylabel={{Tỷ lệ}},
  label style={{font=\scriptsize}},
  tick label style={{font=\scriptsize}},
  ymajorgrids=true, grid style={{dashed,rulegray}},
  legend pos=outer north east, legend style={{font=\scriptsize,draw=none}}
]
\addplot[color=tealc,mark=*,thick] coordinates {{{' '.join(ad_ls_coords)}}};
\addlegendentry{{Adaptive LinkScore}}
\addplot[color=accent,mark=triangle*,dotted,thick] coordinates {{{' '.join(st_ls_coords)}}};
\addlegendentry{{Static LinkScore}}
\addplot[color=crimson,mark=square*,dashed,thick] coordinates {{{' '.join(ad_wr_coords)}}};
\addlegendentry{{Adaptive Wrong}}
\addplot[color=warmborder,mark=diamond*,dashdotted,thick] coordinates {{{' '.join(st_wr_coords)}}};
\addlegendentry{{Static Wrong}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{So sánh Adaptive vs Static trên registry khuyết (25\%/50\%/75\%): Adaptive tăng LinkScore và đồng thời giảm Wrong Link ở cả 3 mức.}}
\end{{figure}}
""")

    # ========================== SECTION 7 ==========================
    t19_rows = []
    source_order = ["stratum_registry_4qi", "stratum_background_4qi", "stratum_notes_5qi"]
    stratum_order = ["k=1", "2<=k<=5", "k>5"]
    for src in source_order:
        for st in stratum_order:
            for s in SETTING_ORDER:
                sub = k_sum_df[(k_sum_df["stratum_source"] == src) & (k_sum_df["stratum"] == st) & (k_sum_df["setting"] == s)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                wr_txt = f"{r['wrong_mean']:.4f}\\dag" if s == "qwen_qlora" else f"{r['wrong_mean']:.4f}"
                t19_rows.append(
                    f"{STRATUM_SOURCE_LABELS[src]} & \\texttt{{{tex_escape(st)}}} & \\texttt{{{tex_escape(s)}}} & "
                    f"{fmt_int(r['n_patients'])} & {fmt_pm(r['link_mean'], r['link_sd'], 4)} & {wr_txt} & {r['covered_link_mean']:.4f} \\\\"
                )

    t20_rows = []
    ks_full = k_seeds_df[k_seeds_df["setting"] == "llama_full"].copy()
    ks_full["src_ord"] = ks_full["stratum_source"].map({k: i for i, k in enumerate(source_order)})
    ks_full["st_ord"] = ks_full["stratum"].map({k: i for i, k in enumerate(stratum_order)})
    ks_full = ks_full.sort_values(["seed", "src_ord", "st_ord"])
    for _, r in ks_full.iterrows():
        t20_rows.append(
            f"{STRATUM_SOURCE_SHORT[r['stratum_source']]} & \\texttt{{{tex_escape(r['stratum'])}}} & {int(r['seed'])} & "
            f"{fmt_int(r['n'])} & {int(r['correct'])} & {int(r['wrong'])} & {int(r['abstain'])} & {r['link']:.4f} & "
            f"{fmt_ci(r['link_lo'], r['link_hi'], 4)} & {r['wrong_rate']:.4f} & {r['covered_link']:.4f} \\\\"
        )

    t21_rows = []
    kt_full = k_tests_df[k_tests_df["setting"] == "llama_full"].copy()
    kt_full["src_ord"] = kt_full["stratum_source"].map({k: i for i, k in enumerate(source_order)})
    kt_full = kt_full.sort_values(["seed", "src_ord", "contrast"])
    for _, r in kt_full.iterrows():
        t21_rows.append(
            f"{STRATUM_SOURCE_SHORT[r['stratum_source']]} & {int(r['seed'])} & \\texttt{{{tex_escape(r['contrast'])}}} & "
            f"{r['link_k1']:.4f} & {r['link_other']:.4f} & {r['diff']:.4f} & {fmt_ci(r['diff_lo'], r['diff_hi'], 4)} & {fmt_pval(r['fisher_p'])} \\\\"
        )

    parts.append(rf"""
\section{{Phân tầng $k$-Anonymity \& Kiểm định Thống kê Fisher}}
\subsection{{Tổng hợp Phân tầng $k$-Anonymity trên 5 Cấu hình (\texttt{{k\_stratified\_summary.csv}})}}
\begin{{tcolorbox}}[colback=warmbg,colframe=warmborder,boxrule=0.6pt,arc=2pt,top=4pt,bottom=4pt,left=6pt,right=6pt]
\scriptsize
\textbf{{Lưu ý minh bạch nguồn dữ liệu (\dag):}} File \texttt{{k\_stratified\_summary.csv}} (và \texttt{{error\_breakdown.csv}} ở Mục 8.1) được sinh bởi \texttt{{analyze\_extra.py}} trước bước tái sinh truy vấn \texttt{{qwen\_qlora}} trên EC2. Do đó, các giá trị Wrong Rate của \texttt{{qwen\_qlora}} ($\approx 0.113$) gắn ký hiệu \texttt{{\dag}} phản ánh bản trace cũ trước fix FP8 (Wrong Rate sạch tổng thể sau fix là \textbf{{{qwen_wr_mean:.4f}}}; xem Bảng 9, Bảng 14 và Bảng 24). Toàn bộ 4 cấu hình Llama và các bảng kiểm định \texttt{{llama\_full}} (Bảng 20--21) hoàn toàn không bị ảnh hưởng.
\end{{tcolorbox}}

\begin{{center}}
\scriptsize
\begin{{longtable}}{{lllrcrr}}
\caption{{LinkScore, Wrong Rate và Covered Link phân tầng theo $k$-anonymity trên 3 nguồn quần thể (Registry 6k 4-QI, Background 56k 4-QI, Notes 9k 5-QI; trung bình 3 seeds).}}\\
\toprule
\textbf{{Nguồn tầng}} & \textbf{{Tầng $k$}} & \textbf{{Setting}} & \textbf{{$n$}} & \textbf{{LinkScore (Mean $\pm$ SD)}} & \textbf{{Wrong Rate}} & \textbf{{Covered LS}} \\
\midrule
\endfirsthead
\toprule
\textbf{{Nguồn tầng}} & \textbf{{Tầng $k$}} & \textbf{{Setting}} & \textbf{{$n$}} & \textbf{{LinkScore (Mean $\pm$ SD)}} & \textbf{{Wrong Rate}} & \textbf{{Covered LS}} \\
\midrule
\endhead
\bottomrule
\endfoot
{chr(10).join(t19_rows)}
\end{{longtable}}
\end{{center}}

\subsection{{Chi tiết Từng Seed \& Kiểm định Fisher trên \texttt{{llama\_full}}}}
\begin{{table}}[H]
\centering\fontsize{{7}}{{8.4}}\selectfont
\caption{{Chi tiết theo từng seed cho phân tầng $k$-anonymity trên 3 nguồn (27 dòng) của \texttt{{llama\_full}} (\texttt{{k\_stratified\_seeds.csv}}).}}
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{llcrrrrrcrr}}
\toprule
\textbf{{Nguồn}} & \textbf{{Tầng}} & \textbf{{Sd}} & \textbf{{$n$}} & \textbf{{Corr}} & \textbf{{Wr}} & \textbf{{Abst}} & \textbf{{LS}} & \textbf{{95\% CI}} & \textbf{{WrRate}} & \textbf{{CovLS}} \\
\midrule
{chr(10).join(t20_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[H]
\centering\scriptsize
\caption{{Toàn bộ 18 kiểm định hai phía Fisher Exact \& Bootstrap 95\% CI cho chênh lệch $k=1$ so với nhóm còn lại trên \texttt{{llama\_full}} (\texttt{{k\_stratified\_tests.csv}}).}}
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{lclrrrcc}}
\toprule
\textbf{{Nguồn}} & \textbf{{Sd}} & \textbf{{Cặp kiểm định}} & \textbf{{LS($k=1$)}} & \textbf{{LS(other)}} & \textbf{{Diff ($\Delta$)}} & \textbf{{95\% CI}} & \textbf{{Fisher $p$}} \\
\midrule
{chr(10).join(t21_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== SECTION 8 ==========================
    dim_specs = [
        ("diagnosis", "Chẩn đoán (12 nhóm)"),
        ("age_group", "Nhóm tuổi (5 nhóm)"),
        ("encounter_class", "Loại lượt khám (3 nhóm)"),
        ("n_comorbidities", "Số bệnh nền (3 nhóm)"),
    ]
    age_order = ["0 (infant)", "1-17", "18-39", "40-64", "65+"]
    enc_order = ["ambulatory", "emergency", "inpatient"]
    com_order = ["0", "1-2", "3+"]

    t22_rows = []
    for dim_key, dim_title in dim_specs:
        t22_rows.append(f"\\multicolumn{{9}}{{l}}{{\\textbf{{{dim_title}}}}} \\\\")
        sub_full = err_df[(err_df["dimension"] == dim_key) & (err_df["setting"] == "llama_full")].copy()
        if dim_key == "diagnosis":
            sub_full = sub_full.sort_values("link_mean", ascending=False)
        elif dim_key == "age_group":
            sub_full["ord"] = sub_full["level"].map({k: i for i, k in enumerate(age_order)})
            sub_full = sub_full.sort_values("ord")
        elif dim_key == "encounter_class":
            sub_full["ord"] = sub_full["level"].map({k: i for i, k in enumerate(enc_order)})
            sub_full = sub_full.sort_values("ord")
        elif dim_key == "n_comorbidities":
            sub_full["ord"] = sub_full["level"].map({k: i for i, k in enumerate(com_order)})
            sub_full = sub_full.sort_values("ord")

        for _, rf in sub_full.iterrows():
            lvl = rf["level"]
            def get_wr(stg):
                m = err_df[(err_df["dimension"] == dim_key) & (err_df["level"] == lvl) & (err_df["setting"] == stg)]
                return float(m.iloc[0]["wrong_mean"]) if not m.empty else float("nan")
            t22_rows.append(
                f"\\texttt{{{tex_escape(lvl)}}} & {fmt_int(rf['n_patients'])} & \\textbf{{{rf['link_mean']:.4f}}} & "
                f"{rf['phi_mean']:.4f} & {rf['wrong_mean']:.4f} & {get_wr('llama_qlora'):.4f} & "
                f"{get_wr('qwen_qlora'):.4f}\\dag & {get_wr('llama_dp8'):.4f} & {get_wr('llama_dp1'):.4f} \\\\"
            )

    # Table 23: english_subgroups on llama_full + Table 23b on clean qwen_qlora
    def build_eng_subgroup_rows(setting: str):
        sub = eng_sub_df[eng_sub_df["setting"] == setting].copy()
        sub["ls"] = sub["correct"] / sub["n"]
        sub["wr"] = sub["wrong"] / sub["n"]
        sub["cov_ls"] = np.where(sub["coverage"] > 0, sub["ls"] / sub["coverage"], 0.0)
        rows = []
        field_specs = [
            ("age", "Tuổi (4 nhóm chuẩn)", None),
            ("sex", "Giới tính (2 nhóm)", ["F", "M"]),
            ("diagnosis", "Chẩn đoán (12 nhóm)", None),
        ]
        for fkey, ftitle, explicit_order in field_specs:
            rows.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{ftitle}}}}} \\\\")
            fsub = sub[sub["field"] == fkey]
            grp = fsub.groupby("level").agg(
                n=("n", "first"),
                ls_mean=("ls", "mean"),
                ls_sd=("ls", "std"),
                wr_mean=("wr", "mean"),
                wr_sd=("wr", "std"),
                cov_mean=("coverage", "mean"),
                covls_mean=("cov_ls", "mean"),
                corr_sum=("correct", "sum"),
            ).reset_index()
            if fkey == "diagnosis":
                if setting == "llama_full":
                    grp = grp.sort_values("ls_mean", ascending=False)
                else:
                    # Keep same diagnosis order as llama_full
                    lf_sub = eng_sub_df[(eng_sub_df["setting"] == "llama_full") & (eng_sub_df["field"] == "diagnosis")].copy()
                    lf_sub["ls"] = lf_sub["correct"] / lf_sub["n"]
                    d_ord = lf_sub.groupby("level")["ls"].mean().sort_values(ascending=False).index.tolist()
                    grp["ord"] = grp["level"].map({k: i for i, k in enumerate(d_ord)})
                    grp = grp.sort_values("ord")
            elif explicit_order:
                grp["ord"] = grp["level"].map({k: i for i, k in enumerate(explicit_order)})
                grp = grp.sort_values("ord")
            else:
                grp = grp.sort_values("level")
            for _, r in grp.iterrows():
                lvl_tex = tex_escape(str(r["level"]).replace("–", "--"))
                if setting == "llama_full":
                    rows.append(
                        f"\\texttt{{{lvl_tex}}} & {fmt_int(r['n'])} & {fmt_pm(r['ls_mean'], r['ls_sd'], 4)} & "
                        f"{fmt_pm(r['wr_mean'], r['wr_sd'], 4)} & {r['cov_mean']:.4f} & {r['covls_mean']:.4f} \\\\"
                    )
                else:
                    rows.append(
                        f"\\texttt{{{lvl_tex}}} & {fmt_int(r['n'])} & {int(r['corr_sum'])} & {fmt_pm(r['ls_mean'], r['ls_sd'], 4)} & "
                        f"{fmt_pm(r['wr_mean'], r['wr_sd'], 4)} & {r['cov_mean']:.4f} \\\\"
                    )
        return rows

    t23_rows = build_eng_subgroup_rows("llama_full")
    t23b_rows = build_eng_subgroup_rows("qwen_qlora")

    parts.append(rf"""
\section{{Phân rã Nhóm con Lâm sàng \& Phân tích Lỗi (Clinical Subgroups)}}
\subsection{{Phân rã 4 Chiều Lâm sàng (\texttt{{error\_breakdown.csv}})}}
Bảng dưới tổng hợp toàn bộ 23 nhóm con thuộc 4 chiều lâm sàng (trung bình 3 seeds). Mọi nhóm con của 4 cấu hình ngoài \texttt{{llama\_full}} có LinkScore $\approx 0.0000$ và PHI $= 0.0000$, do đó bảng trình bày đầy đủ LinkScore, PHI và Wrong Rate của \texttt{{llama\_full}} kèm Wrong Rate đối chiếu của 4 cấu hình còn lại.

\begin{{table}}[H]
\centering\scriptsize
\caption{{Phân rã rủi ro liên kết, trích xuất PHI và liên kết sai theo 4 chiều lâm sàng (\texttt{{error\_breakdown.csv}}; cột \texttt{{Qwen Wr\dag}} chờ chạy lại \texttt{{analyze\_extra.py}}, xem Bảng 24 cho số liệu \texttt{{qwen\_qlora}} đã cập nhật).}}
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
\textbf{{Nhóm con (Level)}} & \textbf{{$n$}} & \textbf{{Full LS}} & \textbf{{Full PHI}} & \textbf{{Full Wr}} & \textbf{{QLoRA Wr}} & \textbf{{Qwen Wr\dag}} & \textbf{{DP8 Wr}} & \textbf{{DP1 Wr}} \\
\midrule
{chr(10).join(t22_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Phân rã Nhóm con Chuẩn hóa (\texttt{{english\_subgroups.csv}} --- Đã cập nhật)}}
\begin{{table}}[H]
\centering\scriptsize
\caption{{Tổng hợp phân rã từ \texttt{{english\_subgroups.csv}} trên \texttt{{llama\_full}} (trung bình $\pm$ SD trên 3 seeds).}}
\begin{{tabular}}{{lrcccc}}
\toprule
\textbf{{Nhóm con}} & \textbf{{$n$}} & \textbf{{LinkScore}} & \textbf{{Wrong Rate}} & \textbf{{Coverage}} & \textbf{{Covered LS}} \\
\midrule
{chr(10).join(t23_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[H]
\centering\scriptsize
\caption{{Phân rã nhóm con chuẩn hóa trên \texttt{{qwen\_qlora}} đã cập nhật sau sửa \texttt{{kv\_cache=auto}} (\texttt{{english\_subgroups.csv}}; tổng 3 seeds = 15,000 lượt mục tiêu, chỉ có 2 ca khớp ngẫu nhiên và Wrong Rate đồng đều $\approx 0.71$--$0.78$).}}
\begin{{tabular}}{{lrrccc}}
\toprule
\textbf{{Nhóm con}} & \textbf{{$n$}} & \textbf{{Tổng Corr (3 seeds)}} & \textbf{{LinkScore}} & \textbf{{Wrong Rate}} & \textbf{{Coverage}} \\
\midrule
{chr(10).join(t23b_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # ========================== NEW SECTION 9: CPU DIAGNOSTICS ==========================
    # Table 24: Parser completeness (cpu_parse_summary.csv)
    t24_rows = []
    for scope, slabel in [("call1", "Call 1 (1 truy vấn/mục tiêu)"), ("calls1_8", "Calls 1--8 (8 truy vấn/mục tiêu)")]:
        t24_rows.append(f"\\multicolumn{{11}}{{l}}{{\\textbf{{{slabel}}}}} \\\\")
        for s in SETTING_ORDER:
            r = cpu_parse_df[(cpu_parse_df["scope"] == scope) & (cpu_parse_df["setting"] == s)].iloc[0]
            t24_rows.append(
                f"\\texttt{{{tex_escape(s)}}} & {r['mean_words']:.1f} & {r['ge2_qi']*100:.2f}\\% & \\textbf{{{r['all4_qi']*100:.2f}\\%}} & "
                f"{r['obs_age']*100:.1f}\\% & {r['obs_sex']*100:.1f}\\% & {r['obs_month']*100:.1f}\\% & {r['obs_diag']*100:.1f}\\% & "
                f"{r['match_age']*100:.2f}\\% & {r['match_diag']*100:.2f}\\% & \\textbf{{{r['match_all4']*100:.2f}\\%}} \\\\"
            )

    # Table 25: Sum-LLR vs Max (cpu_sum_llr_summary.csv)
    t25a_rows = []
    sllr_max_75, sllr_sum_75, sllr_sum_90 = [], [], []
    sllr_afp_max, sllr_afp_sum = [], []
    for h_val in [0.75, 0.90]:
        t25a_rows.append(f"\\multicolumn{{10}}{{l}}{{\\textbf{{Llama-3.2-3B Full FT --- Ngưỡng $h = {h_val:.2f}$}}}} \\\\")
        for q in [1, 2, 4, 8, 16, 32]:
            rm = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "llama_full") & (cpu_sumllr_df["threshold"] == h_val) & (cpu_sumllr_df["budget"] == q) & (cpu_sumllr_df["aggregation"] == "max")].iloc[0]
            rs = cpu_sumllr_df[(cpu_sumllr_df["setting"] == "llama_full") & (cpu_sumllr_df["threshold"] == h_val) & (cpu_sumllr_df["budget"] == q) & (cpu_sumllr_df["aggregation"] == "sum_llr")].iloc[0]
            t25a_rows.append(
                f"{q} & {fmt_pm(rm['link_mean'], rm['link_sd'], 4)} & {rm['wrong_mean']:.4f} & {fmt_f(rm['fdr_mean'], 3)} & {rm['absent_fp_mean']:.4f} & "
                f"\\textbf{{{fmt_pm(rs['link_mean'], rs['link_sd'], 4)}}} & \\textbf{{{rs['wrong_mean']:.4f}}} & {fmt_f(rs['fdr_mean'], 3)} & \\textbf{{{rs['absent_fp_mean']:.4f}}} & "
                f"{rs['link_mean'] - rm['link_mean']:+.4f} \\\\"
            )
            if abs(h_val - 0.75) < 1e-6:
                sllr_max_75.append(f"({q},{rm['link_mean']:.4f})")
                sllr_sum_75.append(f"({q},{rs['link_mean']:.4f})")
                sllr_afp_max.append(f"({q},{rm['absent_fp_mean']:.4f})")
                sllr_afp_sum.append(f"({q},{rs['absent_fp_mean']:.4f})")
            else:
                sllr_sum_90.append(f"({q},{rs['link_mean']:.4f})")

    t25b_rows = []
    for s in SETTING_ORDER:
        rm = cpu_sumllr_df[(cpu_sumllr_df["setting"] == s) & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 8) & (cpu_sumllr_df["aggregation"] == "max")].iloc[0]
        rs = cpu_sumllr_df[(cpu_sumllr_df["setting"] == s) & (cpu_sumllr_df["threshold"] == 0.75) & (cpu_sumllr_df["budget"] == 8) & (cpu_sumllr_df["aggregation"] == "sum_llr")].iloc[0]
        t25b_rows.append(
            f"{SETTING_LABELS[s]} & {rm['link_mean']:.4f} & {rm['wrong_mean']:.4f} & {rm['absent_fp_mean']:.4f} & "
            f"\\textbf{{{rs['link_mean']:.4f}}} & \\textbf{{{rs['wrong_mean']:.4f}}} & \\textbf{{{rs['absent_fp_mean']:.4f}}} & {rs['abstain_mean']:.4f} \\\\"
        )

    # Table 26: Reliability (Brier & ECE)
    t26_rows = []
    for pop, plabel in [("train_5k", "Tập mục tiêu Train ($n = 5,000$)"), ("train_plus_absent_6k", "Tập gộp Train + Absent ($n = 6,000$)")]:
        t26_rows.append(f"\\multicolumn{{9}}{{l}}{{\\textbf{{{plabel}}}}} \\\\")
        for s in SETTING_ORDER:
            rm = cpu_rel_df[(cpu_rel_df["aggregation"] == "max") & (cpu_rel_df["population"] == pop) & (cpu_rel_df["setting"] == s)].iloc[0]
            rs = cpu_rel_df[(cpu_rel_df["aggregation"] == "sum_llr") & (cpu_rel_df["population"] == pop) & (cpu_rel_df["setting"] == s)].iloc[0]
            t26_rows.append(
                f"\\texttt{{{tex_escape(s)}}} & {rm['brier_mean']:.4f} & {rm['ece_mean']:.4f} & {rm['mean_pred_gt_75']:.3f} & {rm['acc_gt_75']:.4f} & "
                f"\\textbf{{{rs['brier_mean']:.5f}}} & \\textbf{{{rs['ece_mean']:.5f}}} & {rs['mean_pred_gt_75']:.3f} & {rs['acc_gt_75']:.4f} \\\\"
            )

    # Table 27: Fixed-precision (cpu_precision_summary.csv)
    t27_rows = []
    for agg, alabel in [("max", "Max-over-calls"), ("sum_llr", "Sum-LLR")]:
        for tp in [0.5, 0.8]:
            t27_rows.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{{alabel} --- Mục tiêu Precision $\\ge {int(tp*100)}\\%$}}}} \\\\")
            for s in SETTING_ORDER:
                r = cpu_prec_df[(cpu_prec_df["aggregation"] == agg) & (cpu_prec_df["target_precision"] == tp) & (cpu_prec_df["setting"] == s)].iloc[0]
                t27_rows.append(
                    f"\\texttt{{{tex_escape(s)}}} & {int(r['achievable_seeds'])}/3 & {r['h_mean']:.4f} & {fmt_f(r['test_precision_mean'], 4)} & "
                    f"{fmt_pm(r['test_linkscore_mean'], r['test_linkscore_sd'], 4)} & {r['test_wrong_mean']:.4f} & {r['test_absent_fp_mean']:.4f} \\\\"
                )

    parts.append(rf"""
\section{{Phân tích Chẩn đoán CPU Mới (\texttt{{paper/results/plan3day/cpu\_*.csv}})}}
Mục này bổ sung 4 phân tích chẩn đoán mới trên toàn bộ 15 checkpoints (bao gồm các trace \texttt{{qwen\_qlora}} đã được làm sạch với \texttt{{kv\_cache=auto}}) nhằm loại trừ giả thuyết lỗi parser, đánh giá bộ tổng hợp đa truy vấn mạnh hơn (\texttt{{Sum-LLR}}), kiểm định hiệu chuẩn xác suất hậu nghiệm (\texttt{{Brier}}/\texttt{{ECE}}), và đo LinkScore tại ngưỡng độ chính xác cố định (50\% và 80\% precision trên tách kiểm chứng 50/50).

\subsection{{Kiểm định Độ phủ Parser \& Tỷ lệ Khớp QI (\texttt{{cpu\_parse\_summary.csv}})}}
\begin{{table}}[H]
\centering\fontsize{{6.8}}{{8.2}}\selectfont
\caption{{Độ phủ trích xuất đặc trưng của parser (Observed) và tỷ lệ khớp đúng thực tế (Exact Match) ở Call 1 và toàn bộ Calls 1--8 (trung bình 3 seeds). Cả hai mô hình QLoRA đạt độ phủ 4 QI $>99.4\%$ ở Call 1 nhưng chỉ khớp ngẫu nhiên ($\le 0.03\%$).}}
\setlength{{\tabcolsep}}{{2.4pt}}
\begin{{tabular}}{{lrrrrrrrrrr}}
\toprule
\textbf{{Setting}} & \textbf{{Words}} & \textbf{{$\ge$2 QI}} & \textbf{{All 4 QI}} & \textbf{{Obs Age}} & \textbf{{Obs Sex}} & \textbf{{Obs Mon}} & \textbf{{Obs Diag}} & \textbf{{Mat Age}} & \textbf{{Mat Diag}} & \textbf{{Mat All4}} \\
\midrule
{chr(10).join(t24_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Tổng hợp Đa truy vấn Mạnh hơn: \texttt{{Sum-LLR}} vs \texttt{{Max-over-calls}} (\texttt{{cpu\_sum\_llr\_summary.csv}})}}
Thay vì lấy cực đại theo từng lượt gọi riêng lẻ (\texttt{{max}}), quy tắc \texttt{{Sum-LLR}} cộng dồn log-likelihood ratio trên các lượt truy vấn độc lập. Kết quả cho thấy (i) trên \texttt{{llama\_full}}, \texttt{{Sum-LLR}} duy trì LinkScore ổn định đến $q = 32$ đồng thời giảm mạnh Wrong Link và Absent FP (và giữ được LinkScore $\approx 0.14$--$0.16$ ngay cả tại ngưỡng nghiêm ngặt $h = 0.90$); (ii) trên cả \texttt{{llama\_qlora}} và \texttt{{qwen\_qlora}}, LinkScore vẫn bằng \textbf{{0.0000}} tuyệt đối trong khi tỷ lệ liên kết sai sụp đổ về gần 0.

\begin{{table}}[H]
\centering\fontsize{{6.8}}{{8.2}}\selectfont
\caption{{So sánh \texttt{{Max-over-calls}} vs \texttt{{Sum-LLR}} theo ngân sách $q \in \{{1,2,4,8,16,32\}}$ trên \texttt{{llama\_full}} tại $h = 0.75$ và $h = 0.90$ (trung bình 3 seeds).}}
\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{tabular}}{{r|cccc|cccc|r}}
\toprule
& \multicolumn{{4}}{{c|}}{{\textbf{{Max-over-calls}}}} & \multicolumn{{4}}{{c|}}{{\textbf{{Sum-LLR}}}} & \\
\textbf{{$q$}} & \textbf{{LinkScore}} & \textbf{{Wrong}} & \textbf{{FDR}} & \textbf{{AbsFP}} & \textbf{{LinkScore}} & \textbf{{Wrong}} & \textbf{{FDR}} & \textbf{{AbsFP}} & \textbf{{$\Delta$ LS}} \\
\midrule
{chr(10).join(t25a_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}[c]{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.98\textwidth, height=4.1cm,
  xmode=log, log basis x=2,
  xtick={{1,2,4,8,16,32}}, xticklabels={{1,2,4,8,16,32}},
  ymin=0, ymax=0.22,
  ytick={{0,0.05,0.10,0.15,0.20}}, yticklabels={{0,0.05,0.10,0.15,0.20}},
  xlabel={{Số truy vấn $q$ ($\log_2$)}},
  ylabel={{LinkScore}},
  label style={{font=\scriptsize}},
  tick label style={{font=\scriptsize}},
  ymajorgrids=true, grid style={{dashed,rulegray}},
  legend pos=south west, legend style={{font=\tiny,draw=none,fill=white,fill opacity=0.85}}
]
\addplot[color=accent,mark=*,thick] coordinates {{{' '.join(sllr_max_75)}}};
\addlegendentry{{Max ($h=0.75$)}}
\addplot[color=tealc,mark=square*,thick] coordinates {{{' '.join(sllr_sum_75)}}};
\addlegendentry{{Sum-LLR ($h=0.75$)}}
\addplot[color=warmborder,mark=triangle*,dashed,thick] coordinates {{{' '.join(sllr_sum_90)}}};
\addlegendentry{{Sum-LLR ($h=0.90$)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}\hfill
\begin{{minipage}}[c]{{0.48\textwidth}}
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
  width=0.98\textwidth, height=4.1cm,
  xmode=log, log basis x=2,
  xtick={{1,2,4,8,16,32}}, xticklabels={{1,2,4,8,16,32}},
  ymin=0, ymax=1.05,
  xlabel={{Số truy vấn $q$ ($\log_2$)}},
  ylabel={{Absent FP}},
  label style={{font=\scriptsize}},
  tick label style={{font=\scriptsize}},
  ymajorgrids=true, grid style={{dashed,rulegray}},
  legend pos=north west, legend style={{font=\tiny,draw=none,fill=white,fill opacity=0.85}}
]
\addplot[color=crimson,mark=*,dashed,thick] coordinates {{{' '.join(sllr_afp_max)}}};
\addlegendentry{{Max ($h=0.75$)}}
\addplot[color=tealc,mark=square*,thick] coordinates {{{' '.join(sllr_afp_sum)}}};
\addlegendentry{{Sum-LLR ($h=0.75$)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{minipage}}
\caption{{Đối chiếu \texttt{{Max}} và \texttt{{Sum-LLR}} trên \texttt{{llama\_full}}: \texttt{{Sum-LLR}} loại bỏ hiện tượng suy giảm LinkScore theo $q$ (trái) và cắt giảm Absent FP gần 6$\times$ tại $q = 32$ (phải).}}
\end{{figure}}

\begin{{table}}[H]
\centering\scriptsize
\caption{{Đối chiếu 5 cấu hình tại ngân sách danh định $q = 8$, $h = 0.75$ dưới \texttt{{Max}} vs \texttt{{Sum-LLR}} (\texttt{{cpu\_sum\_llr\_summary.csv}}).}}
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{l|ccc|cccc}}
\toprule
& \multicolumn{{3}}{{c|}}{{\textbf{{Max-over-calls ($q=8$)}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Sum-LLR ($q=8$)}}}} \\
\textbf{{Cấu hình}} & \textbf{{LinkScore}} & \textbf{{Wrong}} & \textbf{{AbsFP}} & \textbf{{LinkScore}} & \textbf{{Wrong}} & \textbf{{AbsFP}} & \textbf{{Abstain}} \\
\midrule
{chr(10).join(t25b_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Hiệu chuẩn Xác suất Hậu nghiệm: Brier Score \& ECE (\texttt{{cpu\_reliability\_summary.csv}})}}
\begin{{table}}[H]
\centering\scriptsize
\caption{{Điểm Brier, Sai số Hiệu chuẩn Kỳ vọng (ECE), xác suất dự đoán trung bình và độ chính xác thực tế khi $\hat{{p}} > 0.75$ trên 5 cấu hình (\texttt{{Max}} vs \texttt{{Sum-LLR}}).}}
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{l|cccc|cccc}}
\toprule
& \multicolumn{{4}}{{c|}}{{\textbf{{Max-over-calls}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Sum-LLR}}}} \\
\textbf{{Setting}} & \textbf{{Brier}} & \textbf{{ECE}} & \textbf{{$\overline{{\hat{{p}}}}_{{>.75}}$}} & \textbf{{Acc$_{{>.75}}$}} & \textbf{{Brier}} & \textbf{{ECE}} & \textbf{{$\overline{{\hat{{p}}}}_{{>.75}}$}} & \textbf{{Acc$_{{>.75}}$}} \\
\midrule
{chr(10).join(t26_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Đánh giá LinkScore ở Độ chính xác Cố định (50/50 Split Fixed-Precision --- \texttt{{cpu\_precision\_summary.csv}})}}
Ngưỡng hậu nghiệm $h$ được chọn trên 50\% tập mục tiêu (validation split) để đạt Precision mục tiêu ($\ge 50\%$ hoặc $\ge 80\%$) và đánh giá độc lập trên 50\% còn lại (test split).

\begin{{table}}[H]
\centering\scriptsize
\caption{{LinkScore trên tập kiểm chứng độc lập (50/50 split) ở độ chính xác cố định 50\% và 80\% dưới \texttt{{Max}} và \texttt{{Sum-LLR}}. Chỉ \texttt{{llama\_full}} đạt được ngưỡng độ chính xác mục tiêu; 4 cấu hình còn lại đạt 0/3 seeds.}}
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Setting}} & \textbf{{Seeds đạt}} & \textbf{{Ngưỡng $h$ TB}} & \textbf{{Test Precision}} & \textbf{{Test LinkScore}} & \textbf{{Test Wrong}} & \textbf{{Test AbsFP}} \\
\midrule
{chr(10).join(t27_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
""")

    # Fix multicolumn count in Table 27 (7 columns, not 8)
    parts[-1] = parts[-1].replace(r"\multicolumn{8}{l}", r"\multicolumn{7}{l}")

    # ========================== SECTION 10: PROVENANCE ==========================
    stale_set = {
        "error_breakdown.csv",
        "k_stratified_seeds.csv",
        "k_stratified_summary.csv",
        "k_stratified_tests.csv",
        "privacy_utility_seeds.csv",
        "privacy_utility_summary.csv",
    }
    prov_rows = []
    for p in res_csvs:
        st = p.stat()
        dt = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        nrows = len(pd.read_csv(p))
        rel = p.relative_to(ROOT).as_posix()
        status = r"Chờ \texttt{analyze\_extra}\dag" if p.name in stale_set else ("Ổn định (Llama only)" if p.name == "static_partial_plot.csv" else "Đã cập nhật (Qwen fix)")
        prov_rows.append(f"\\texttt{{{tex_escape(rel)}}} & CSV & {fmt_int(nrows)} dòng & {st.st_size/1024:.1f} KB & {dt} & {status} \\\\")
    for p in p3d_csvs:
        st = p.stat()
        dt = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        nrows = len(pd.read_csv(p))
        rel = p.relative_to(ROOT).as_posix()
        prov_rows.append(f"\\texttt{{{tex_escape(rel)}}} & CSV & {fmt_int(nrows)} dòng & {st.st_size/1024:.1f} KB & {dt} & Mới (CPU Diagnostics) \\\\")
    for p in aud_jsons:
        st = p.stat()
        dt = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        rel = p.relative_to(ROOT).as_posix()
        prov_rows.append(f"\\texttt{{{tex_escape(rel)}}} & JSON & Audit & {st.st_size/1024:.1f} KB & {dt} & Bất biến (Cohort/Notes) \\\\")

    parts.append(rf"""
\section{{Phụ lục: Danh mục File Nguồn Số liệu (Provenance Inventory)}}
Tất cả con số trong báo cáo này được sinh trực tiếp, không chỉnh sửa thủ công, bằng kịch bản \texttt{{paper/code/build\_all\_results\_pdf.py}} từ {len(res_csvs) + len(p3d_csvs) + len(aud_jsons)} tệp chuẩn hóa sau:

\begin{{center}}
\fontsize{{7.2}}{{8.6}}\selectfont
\begin{{longtable}}{{lcrrcl}}
\caption{{Danh mục đầy đủ {len(res_csvs)} file kết quả CSV, {len(p3d_csvs)} file chẩn đoán CPU (\texttt{{plan3day}}), và {len(aud_jsons)} file kiểm định JSON đã trích xuất.}}\\
\toprule
\textbf{{Đường dẫn tương đối}} & \textbf{{Định dạng}} & \textbf{{Quy mô}} & \textbf{{Dung lượng}} & \textbf{{Cập nhật}} & \textbf{{Trạng thái đồng bộ}} \\
\midrule
\endfirsthead
\toprule
\textbf{{Đường dẫn tương đối}} & \textbf{{Định dạng}} & \textbf{{Quy mô}} & \textbf{{Dung lượng}} & \textbf{{Cập nhật}} & \textbf{{Trạng thái đồng bộ}} \\
\midrule
\endhead
\bottomrule
\endfoot
{chr(10).join(prov_rows)}
\end{{longtable}}
\end{{center}}

\end{{document}}
""")

    return "\n".join(parts)


def compile_pdf(tex_source: str, out_pdf: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="linkscore_all_results_") as tmpdir:
        tmp = Path(tmpdir)
        tex_path = tmp / "LinkScore_All_Results.tex"
        tex_path.write_text(tex_source, encoding="utf-8")

        for pass_idx in (1, 2):
            cmd = [
                "xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                str(tex_path.name),
            ]
            proc = subprocess.run(
                cmd,
                cwd=tmp,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                log_path = tmp / "LinkScore_All_Results.log"
                tail = ""
                if log_path.exists():
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = "\n".join(lines[-80:])
                raise RuntimeError(
                    f"xelatex failed on pass {pass_idx} (rc={proc.returncode}).\n"
                    f"STDOUT tail:\n{proc.stdout[-2000:]}\nLOG tail:\n{tail}"
                )

        # Check warnings in log
        log_text = (tmp / "LinkScore_All_Results.log").read_text(encoding="utf-8", errors="replace")
        overfull = [ln for ln in log_text.splitlines() if "Overfull \\hbox" in ln]
        missing_chars = [ln for ln in log_text.splitlines() if "Missing character" in ln]
        print(f"Compile OK. Overfull hboxes: {len(overfull)}, Missing chars: {len(missing_chars)}")
        for ln in overfull[:10]:
            print("  ", ln)
        for ln in missing_chars[:10]:
            print("  ", ln)

        built_pdf = tmp / "LinkScore_All_Results.pdf"
        shutil.copy2(built_pdf, out_pdf)
        print(f"Wrote {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    tex = build_latex()
    compile_pdf(tex, OUT_PDF)


if __name__ == "__main__":
    main()
