# A9 manuscript build report

1. **Locked topic.** The draft matches the A9 idea plan. Five settings form the main grid. Qwen DP-LoRA at epsilon 1 and 8 adds two supplementary replications to retain the complete plan.
2. **Title.** LinkScore: Linkage-Grounded Privacy Metrics for Clinical LLM Fine-Tuning.
3. **Contributions.** A patient-level linkage metric using four cues and oracle verification. A five-setting test of whether rankings differ from MIA AUC, canary exposure, and synthetic PHI extraction. An offline synthetic scoring harness for all three RQs. Ranking evidence is pending.
4. **Novelty.** No reviewed source combined generated-output linkage against a noisy auxiliary registry with the planned comparison across fine-tuning regimes. The closest work is Morris et al. on redacted inputs, Pollet et al. on direct-name extraction, and Ronaghi et al. on disclosures about selected patients. MedPriv-Bench and clinical k-anonymity decay also constrain the claim.
5. **Project.** main.tex and main.pdf, unmodified ACL style files, modular sections and appendices, shared TikZ/PGFPlots style, verified bibliography, six figures, a main table, a pseudocode algorithm, code, reference renders, final previews and audits. Created in a new paper directory. Source plan and reference PDFs were preserved.
6. **Pagination.** Seven body pages against an eight-page limit. Eleven pages total.
7. **Venue.** Format checks passed. Latest eligible ARR deadline is January 4, 2027 AoE. Check the later commitment notice and the author declarations before uploading. The empirical completion requirement remains pending.
8. **References.** 42 retained and cited, including two anonymous local ICLR 2027 submissions. Eight exclusions or exclusion groups logged. Recheck anchor IDs gLbaA3jrFe and 6YSRWeZUVW before submission.
9. **Figures.** Six figures, including three PGFPlots panels. Final figure-bearing pages rendered at 150 dpi and inspected. Cited reference figures visually inspected on 39 pages. Layout checks passed and the result-dependent panels remain labeled.
10. **Compilation.** latexmk -pdf succeeded for the clean protocol draft and a separate populated fixture build. No overfull boxes, undefined references, undefined citations or duplicate labels. The local MiKTeX updater reminder and harmless narrow-column underfill diagnostics can appear.
11. **Formal material.** Linkage weights, model posterior and its algebraic normalization, LinkScore, Kendall tau-b, the metric estimands, and procedural complexity. No new theorem or unproved formal guarantee.
12. **Experiment placeholders.** RQ1–RQ3 require registered responses and likelihood traces. code/evaluate.py writes main.csv, primary_contrasts.csv and three curve CSVs. All three configurations passed CPU fixture checks. Training integration and actual outcomes remain pending.
13. **Missing citations.** No unresolved citation key or unidentified source in current prose. Final model and software revisions and possible newly named versions are follow-ups.
14. **Claims revised.** Reversal and metric disagreement are hypotheses. The 0.9 score does not establish false-link error control. Epsilon targets do not establish achieved DP. Simulated linkage addresses one conditional identity-attribution outcome.
15. **Remaining TODOs.** Dataset generation and quality review, training and full-size calibration, measured empirical results and analyses, author verification and disclosures, release/governance checks, and later ACL commitment details. See TODO_before_submission.md.

