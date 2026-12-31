# LinkScore Manuscript

Anonymized ACL-format empirical manuscript built from `main.tex`.

- `sections/` and `appendix/` contain the main manuscript and supplementary appendices.
- `figures/` contains the shared TikZ/PGFPlots styles, vector architecture/curve PDFs (`fig2`--`fig5`), cosine training progression (`fig_overview.tex`), and Table 1 (`pgfplots_results.tex`).
- `code/` contains the synthetic cohort generator, note validation harness, training scripts (Full FT, QLoRA, patient-level DP-LoRA), vLLM trace collector, RQ1--RQ3 evaluation scripts, CPU/GPU diagnostic scripts, figure/report builders, and offline fixture verification (`smoke.py`).
- `results/` stores the verified CSV outputs from all 15 official checkpoints (12 Llama-3.2-3B-Instruct + 3 Qwen2.5-7B-Instruct) and the 3-day mechanistic controls (`plan3day/`).

Build from this directory with `pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex` (or `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`).
