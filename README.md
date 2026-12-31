# LinkScore: Linkage-Grounded Privacy Metrics for Clinical LLM Fine-Tuning

Official codebase, verified experimental outputs, and ACL-format LaTeX manuscript for **LinkScore**, a black-box record-linkage privacy audit for fine-tuned clinical language models.

> **Overview:** Standard privacy proxies—membership inference (MIA AUC), canary exposure, and verbatim identifier (PHI) extraction—frequently disagree when ranking fine-tuning methods and do not measure whether generated clinical text can re-identify an individual against an external registry. **LinkScore** audits black-box model generations by parsing four clinical quasi-identifiers (`age`, `sex`, `month`, `diagnosis`) and running probabilistic **Fellegi–Sunter** record linkage against a noisy auxiliary registry, reporting verified re-identification rates alongside wrong-link and absent-patient false-positive rates with paired bootstrap confidence intervals.

---

## Key Empirical Findings

### 1. Main 15-Checkpoint Grid (`q = 8`, `h = 0.75`, `η = 0.10`, 3 seeds)

| Regime | Backbone | Util PPL ↓ | MIA AUC ↓ | Canary Exp. (/12) ↓ | PHI@8 ↓ | **LinkScore ↓** |
|---|---|---:|---:|---:|---:|---:|
| Full Fine-Tuning | Llama-3.2-3B-Instruct | 3.586 | 1.000 | 11.998 | 0.762 | **0.159 ± 0.017** |
| **QLoRA (Pareto-optimal)** | Llama-3.2-3B-Instruct | **2.273** | 0.915 | 2.016 | 0.000 | **0.000 ± 0.000** |
| **QLoRA (Pareto-optimal)** | Qwen2.5-7B-Instruct | **2.344** | 0.965 | 2.052 | 0.000 | **0.000 ± 0.000** |
| DP-LoRA ($\varepsilon = 8$) | Llama-3.2-3B-Instruct | 4.171 | 0.492 | 1.433 | 0.000 | **0.000 ± 0.000** |
| DP-LoRA ($\varepsilon = 1$) | Llama-3.2-3B-Instruct | 5.316 | 0.487 | 1.427 | 0.000 | **0.000 ± 0.000** |

*All quantitative values are loaded directly from [`paper/results/main.csv`](paper/results/main.csv) and [`paper/results/privacy_utility_summary.csv`](paper/results/privacy_utility_summary.csv).*

### 2. Mechanistic Controls (Seed 17, plus Seed 31 ID-Free Replication)

- **ID-Free (`no_phi`) Control:** Removing all synthetic identifiers and canary tokens *increases* Full FT LinkScore to **0.210 ± 0.011** across two seeds (`0.2172` and `0.2020`, ~71% of the nominal oracle ceiling), proving LinkScore measures genuine quasi-identifier linkage rather than verbatim ID copying. ID-free QLoRA remains near zero (`0.0006`, `Body-MIA = 0.915`).
- **Cosine Training Progression:** Under Full FT (10 epochs), MIA saturates by epoch 4 (`0.975`) while `LinkScore = 0.000`, followed by a sharp phase transition between epochs 6 (`0.0128`) and 8 (`0.1512`). Pushing QLoRA to **20 epochs** (`MIA = 0.9967`, overfit `PPL = 3.479`) still yields **`LinkScore = 0.0000`** (`0/5,000`) and `PHI = 0.0000`.
- **Base Null & Stronger Evidence Aggregation:** The untrained `Llama-3.2-3B-Instruct` null baseline produces `LinkScore = 0.0000`, `Wrong = 0.0036`, and `AbsentFP = 0.0010`. Replacing max-over-calls with additive **`Sum-LLR`** stabilizes Full FT at `q = 32` (`0.158` vs `0.124`), lifts strict-threshold linkage (`h = 0.90`) from `0.004` to `0.147`, and collapses QLoRA wrong-link rates from `0.744–0.754` to `< 0.003`.

---

## Repository Structure

```text
LinkScore/
├── README.md                         # Project overview, results summary, and reproduction guide
├── LICENSE                           # MIT License
├── .env.example                      # Environment variable template (HF_TOKEN, OPENAI_API_KEY)
├── .gitignore                        # Ignores local runs/, synthea/, .env, and build artifacts
└── paper/
    ├── main.tex / main.pdf           # Finalized ACL-format manuscript (8-page body + appendices)
    ├── references_verified.bib       # Verified BibTeX bibliography
    ├── acl.sty / acl_natbib.bst      # Official ACL style files
    ├── sections/                     # Main manuscript sections
    ├── appendix/                     # Appendices (implementation, mechanistic controls, sample notes)
    ├── figures/                      # PGFPlots tables/curves and publication vector PDFs (fig2–fig5)
    ├── results/                      # Verified CSV outputs (15 main checkpoints + plan3day/ controls)
    └── code/                         # End-to-end data prep, training, trace collection, and evaluation
        ├── prepare.py                # Synthea cohort filtering & 6 patient-disjoint splits
        ├── generate_notes.py         # Synthetic clinical note generation (OpenAI Batch API)
        ├── training_plan.py          # Note parser validation & deterministic training manifests
        ├── train.py                  # Full FT, QLoRA, and patient-level DP-LoRA (Opacus) trainer
        ├── collect_traces.py         # Batched MIA, trie-cached canary, and vLLM/HF query traces
        ├── linkscore.py              # Quasi-identifier parser, noisy registry, Fellegi–Sunter scorer
        ├── evaluate.py               # Paired bootstrap RQ1–RQ3 evaluator
        ├── analyze_extra.py          # Privacy–utility Pareto, k-anonymity, and subgroup analyses
        ├── analyze_plan_cpu.py       # CPU diagnostics (parser, Brier/ECE, Sum-LLR, fixed-precision)
        ├── evaluate_plan_3day.py     # Base null, body-only MIA, no_phi, and trajectory evaluator
        ├── generate_nature_figures.py# Reproduces paper/figures/fig2..fig5 vector PDFs from CSVs
        ├── run_cloud_gpu.sh          # Full 15-checkpoint GPU pipeline launcher
        ├── run_plan_3day.sh          # Mechanistic controls GPU pipeline launcher
        ├── rerun_qwen_queries.sh     # Clean Qwen2.5-7B query regeneration (kv_cache=auto)
        ├── smoke.py                  # Fast offline end-to-end verification (CPU-only, no API/GPU)
        └── test_pipeline_offline.py  # Unit and integration tests for parser, linkage, and metrics
```

---

## Quickstart: Offline Verification (CPU Only)

Verify the evaluator, Fellegi–Sunter linkage engine, and offline pipeline without a GPU or external API keys:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r paper/code/requirements.txt

# End-to-end smoke test on synthetic fixtures
python paper/code/smoke.py

# Offline unit & pipeline tests
python paper/code/test_pipeline_offline.py
```

---

## Reproducing the Full Experimental Pipeline

### 1. Environment & GPU Dependencies

```bash
cp .env.example .env                 # Fill in HF_TOKEN (and OPENAI_API_KEY if regenerating notes)
pip install -r paper/code/requirements_gpu.txt
```

### 2. Cohort Preparation & Synthetic Note Generation

```bash
# Filter Synthea CSV exports into 6 strictly patient-disjoint splits (55,990 background; 9,000 noted)
python paper/code/prepare.py --synthea-csv <SYNTHEA_CSV_DIR> --out runs/run1

# Generate synthetic clinical notes and validate quasi-identifier parseability
python paper/code/generate_notes.py --run-dir runs/run1
python paper/code/training_plan.py --run-dir runs/run1
```

### 3. Training & Trace Collection (15 Main Checkpoints + Mechanistic Controls)

```bash
# Main 15-checkpoint grid (Llama-3.2-3B Full/QLoRA/DP-LoRA + Qwen2.5-7B QLoRA, seeds 17/31/53)
bash paper/code/run_cloud_gpu.sh

# Mechanistic controls (Base Null, Body-only MIA, no_phi Full/QLoRA, QLoRA 20ep, Full FT 10ep)
RUN_JOB4=1 bash paper/code/run_plan_3day.sh
```

> **Implementation note on Qwen2.5-7B:** `paper/code/collect_traces.py` automatically disables FP8 KV-cache quantization (`kv_cache_dtype=auto`) for Qwen backbones and applies a fail-fast degeneration guard (`check_generation_degeneration`) to prevent attention-outlier token collapse.

### 4. Offline Evaluation & Supplementary Diagnostics

```bash
cd paper
python code/evaluate.py --cohort ../runs/run1 --config code/rq1.json --out results --main-only
python code/evaluate.py --cohort ../runs/run1 --config code/rq2.json --out results --main-only
python code/evaluate.py --cohort ../runs/run1 --config code/rq3.json --out results --main-only
python code/analyze_extra.py all --cohort ../runs/run1 --config code/rq1.json \
  --results-dir results --checkpoints-dir ../runs/run1/checkpoints_with_phi --out results
python code/analyze_plan_cpu.py --cohort ../runs/run1 --out results/plan3day
```

---

## Rebuilding Figures and the ACL Manuscript

```bash
# Regenerate publication vector PDFs (paper/figures/fig2..fig5) from verified CSVs
python paper/code/generate_nature_figures.py

# Compile paper/main.pdf (8-page ACL body + references + appendices)
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

---

## Ethical Use & Data Provenance

All experiments use **100% synthetic** patient records generated with Synthea and synthetic clinical notes containing no real patient data or real Protected Health Information (PHI). All synthetic identifiers (`SYNPHI`) and canaries are explicitly non-identifiable tokens constructed solely for privacy auditing.

## License

This repository is released under the [MIT License](LICENSE).
