# Before submission

## Empirical work

- Generate the locked Synthea set and held-out cohorts. Archive the Synthea release, generation settings, eligibility counts, diagnosis taxonomy, GPT-4o snapshot, quality checks and content hashes.
- Integrate the GPU trainer and controlled-generation trace exporter. Pin both checkpoint revisions and run the memory pilot. Complete the five-setting main grid plus both Qwen DP-LoRA replications over three seeds. Record step counts, peak memory, runtime, per-patient clipping and achieved DP accounting at delta 10^-6.
- Complete the held-out calibration and prespecified MIA, canary and synthetic PHI likelihood/extraction traces. Validate the scoring model at the full registry size, including no-link, rare and group-specific precision and ordinary output quality.
- Import RQ1 results, compare all four metric rankings, report paired interval signs and derive the written answer from evidence. Figure 1 illustrates a hypothesis. Replace or revise it if measured rankings support another picture.
- Import RQ2 nested query-budget results, simultaneous stability bands, error rates and costs.
- Import RQ3 corruption and threshold sweeps, each cue ablation, parser diagnostics, coverage-aware calibration sensitivity, partial-registry adaptive traces, and seed robustness. Finish supplementary diversity, utility and per-category error reporting.
- Regenerate the table, numerical gap panel and all three curves from measured CSVs. Replace pending answers and placeholders in prose only after verifying provenance, uncertainty and consistency.
- Keep fixture outputs outside results. The development machine had no detected CUDA GPU. CPU smoke tests and a temporary populated LaTeX build establish software wiring only.

## Source and governance checks

- Recheck anonymous submissions 48943 and 58413 for named versions and updated titles. Refresh the novelty search through submission day. No claim currently relies on an unidentified source.
- Complete author data release and ethics decisions, dataset documentation and artifact licenses. Record actual approved terms and version identifiers. No real patient data or registry linkage is planned here.
- For an optional external validity study, review the exact data-use agreement and study approval requirements, including any required consent and access controls. MIMIC-IV-Note forbids respondent identification. Define a license-compatible text or surrogate study. Do not move approved restricted data into external APIs.
- Disclose generative AI scope in ARR's Responsible NLP form and, as applicable, the author-approved final acknowledgement. Final authors must develop, verify and approve the submitted methods, analysis and wording.

## Venue and final review

- The ACL 2027 main-paper call names January 4, 2027 AoE as the latest eligible ARR submission. The proposed summer or autumn 2027 cycle would need another venue or conference year. Confirm the commitment deadline, link and procedural updates when posted.
- Recheck eligibility, current disclosure and sustainable-reviewing rules, OpenReview profiles, author list and registration obligations. Keep the review PDF and supplementary package anonymous. Add authors, affiliations and acknowledgements only at the appropriate camera-ready stage.
- Rebuild and render all changed pages after results. Recheck body length, all citations/anchors, scope, code release, metadata and figure readability. Review checklist answers in the live submission form.
