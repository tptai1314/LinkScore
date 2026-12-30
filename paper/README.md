# LinkScore Manuscript

Anonymized ACL-format empirical manuscript built from `main.tex`.

- `sections/` and `appendix/` contain the main manuscript and supplementary appendices.
- `figures/` contains the shared TikZ/PGFPlots styles, architecture diagrams, sensitivity curves, and Table 1 (`pgfplots_results.tex`).
- `code/` contains the synthetic cohort generator, note validation harness, training scripts (Full FT, QLoRA, patient-level DP-LoRA), vLLM trace collector, RQ1--RQ3 evaluation scripts, CPU calibration/aggregation diagnostics, and offline fixture verification (`smoke.py`).
- `results/` stores the verified CSV outputs from the 12 official Llama-3.2-3B-Instruct checkpoints (`main.csv`, `rq1_decisions.csv`, `rq2_decisions.csv`, `rq3_decisions.csv`, $k$-anonymity and clinical subgroup tables, and `plan3day/cpu_*.csv`).

Build from this directory with `pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex` (or `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`).
