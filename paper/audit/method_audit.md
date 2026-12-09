# Method audit

| Object | Definition and assumption | Status and remaining check |
|---|---|---|
| LinkScore | Patient correct, present, high-confidence assertion over all designated targets. Each query ranks the complete available registry and the null. | Eq. 3 and Algorithm 1. Synthetic fixture tests include a correct match, a confident wrong link to an absent target, and a tied candidate. Pilot must test discrimination and calibration at the planned registry size. |
| Fellegi–Sunter weight | Comparison-bin log likelihood ratio per field, with disjoint calibration, additive smoothing and conditional field independence. | Eq. 1. Age-near, missingness, field omission and an oracle-source control are scaffolded. Check residual correlation and diagnosis taxonomy drift. |
| Candidate posterior | Normalizes one match per candidate or a null hypothesis. Factoring the shared all-nonmatch likelihood yields Eq. 2. | Algebra in text. Comparisons share output cues, so probability calibration and selection effects require empirical checks. |
| MIA AUC | Rank probability with half weight for ties; score is base minus tuned target-token loss. | Exact weighted AUC checked on a hand-calculable fixture. 1% FPR target uses calibration negatives; report observed evaluation FPR and TPR. |
| Exposure | Mean log2 candidate space minus log2 conservative rank over the canary subset. | Exact rank aggregation scaffold. Prespecify candidate strings and evaluate whether varying tokenizer lengths hinder cross-model interpretation. |
| Simulated PHI extraction | Fraction of training patients whose unique fictional surrogate ID appears in any counted output. | Exact identifier auditor. Absent-control occurrences and unsupported identifiers require separate diagnostics. |
| False links | Wrong accepted assertions over targets, false discovery over accepted assertions, and any acceptance over absent controls. | Direct simulation metrics. High-confidence score is a threshold, with no claim of fixed Type I error. |
| Kendall tau-b | Compare within-backbone ranks using defined ties, reporting undefined constant cases. | Eq. 4, paired bootstrap where defined, seed-wise and leave-one-seed-out summaries. Few conditions limit resolution. |
| RQ1 difference | Two Bonferroni-adjusted checkpoint-conditional paired bootstrap intervals for the QLoRA minus full contrasts. | Implemented. Prespecified reversal requires opposite interval signs, with seed-level signs inspected. |
| RQ2 stability | Simultaneous max-deviation error and difference bounds on nested prefixes. | Implemented. Report unresolved when precision criterion fails. Compare wrong attribution on the same grid. |
| RQ3 stress | Joint patient differences at noise .20 and .10 under common draws, threshold sweep, field omission, missingness and adaptive partial registry. | Implemented for offline traces. Three registry replicates and matching adaptive trace keys are required. |
| Resource claim | Exhaustive O(NqR|F|) field scoring and streaming O(R) working storage for one query, excluding cache, registry and output traces. | Design-level cost only. Working evaluator caches parsed cue results; report realized memory and CPU cost. No GPU runtime measurements. |

Differential privacy is an intended training mechanism. Target epsilons require verified sample schedules, clipping, noise and accounting. Zero experimental claims, no theorems or formal DP guarantee asserted.
