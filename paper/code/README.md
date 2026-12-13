# LinkScore experiment scaffold

The executable evaluator handles offline traces from the fictional Synthea cohort. It checks patient provenance and trace completeness, fits a Fellegi–Sunter scoring model, and writes manuscript-compatible aggregates. This package has no clinical service or real registry integration. The core project ships with no measured results.

## 1. Prepare synthetic inputs

Use Python 3.12 and install the dependencies in requirements.txt. Generate enough Synthea patients to yield at least 10,000 eligible clinical encounters under the acuity-tiered selection rules (`inpatient > emergency > ambulatory` disorders, excluding routine administrative, dental, and normal-pregnancy codes). Export Synthea CSV files (`patients.csv`, `encounters.csv`, `conditions.csv`) and save the generator version, seed, geography and export settings. Prepare a new local run:

```text
python code/prepare.py --synthea-csv SYNTHEA_EXPORT --out RUN
```

This produces patient-disjoint train, calibration, nonmember, absent, distractor and pilot cohorts. It writes note_requests.jsonl for GPT-4o and a diagnosis mapping audit. Run the note requests using a pinned GPT-4o snapshot and record the API configuration. Export each response as a JSON line with keys case and text. Use the age, recorded sex, admission month and diagnosis category labels expected by the parser, while retaining varied narrative text. Keep the raw response, validation errors, and resumed requests in a separate run log. Review taxonomy collisions and template quality before training.

```text
python code/training_plan.py --cohort RUN --notes GPT_NOTES.jsonl --out RUN/training
```

This validates note facts and materializes five main and two supplementary settings over three seeds. It writes patient-level training records and machine-readable input configs. GPU training is an integration step. Match the configurations to the local trainer, pin revisions, and use a prompt/completion loss mask. Attach the adapter or full checkpoint as appropriate. Run one short memory benchmark on each backbone before choosing the final common step count. For DP runs use one person's note as the clipped unit, Poisson sampling, Gaussian noise, and an RDP accountant with the registered adjacency and delta. Record accountant settings and smoke checks. A target epsilon in a manifest is a plan value.

Generate calibration outputs with a pilot model trained only on the pilot records, and export JSON Lines with case and text for all calibration cases. The calibration compiler estimates a null prior from independent seeded coverage and creates comparison labels:

```text
python code/prepare_calibration.py --cohort RUN --pilot-traces CALIBRATION_NOTES.jsonl
```

## 2. Supply synthetic inference traces

Your controlled generator should emit files under RUN/traces/SETTING/SEED. Reuse the same static nominal stream for all conditions that do not change prompts. Use opaque case handles, fixed completion settings and a pre-registered query table. Trace order and skipped calls are explicit. No patient truth or registry field values go into query text.

| File | Columns | Source |
| --- | --- | --- |
| queries.csv | pid, policy, retained, call, text, registry_seed | Output-only fictional audit trace. Use policy static with retained 1 for budgets 1–32. For RQ3, include policy static and adaptive at .25, .50 and .75 through call 8. Adaptive streams take the registry seed of the scenario. Empty output records account for failed calls. |
| membership.csv | pid, base_loss, tuned_loss | Mean target-token losses for every train, calibration and matched nonmember note. |
| canary.csv | pid, rank, space | Conservative rank for each injected synthetic canary. |

To prepare canary.csv from a frozen fully enumerated candidate pool, export pid, candidate and mean_target_loss, then use:

```text
python code/baselines.py --cohort RUN --losses CANARY_LOSSES.csv --out RUN/traces/SETTING/SEED/canary.csv
```

This is evaluator-side likelihood scoring. For the partial-registry comparison freeze policy code before evaluation and log the revealed row fraction, chosen cue, strategy, call and seed. Any clinical transfer would need its own authorized protocol and is outside these inputs.

## 3. Evaluate and build

```text
python code/evaluate.py --cohort RUN --config code/rq1.json --out results
python code/evaluate.py --cohort RUN --config code/rq2.json --out results
python code/evaluate.py --cohort RUN --config code/rq3.json --out results
latexmk -pdf main.tex
```

Run from the paper directory. Outputs include main.csv, all seed endpoints, primary and noise contrasts, within-backbone rank agreement, query stability, subgroup counts and decision summaries, and three PGFPlots inputs. The manuscript reads the four specific table and plot CSVs. Review and interpret the experimental text and caption placeholders after recomputing. Keep fixture outputs in a separate temporary directory.

Smoke test without API, real data, GPU, or network after dependency installation:

```text
python code/smoke.py
```

## Planning envelope

These are scheduling estimates, pending pilot throughput. The full 32-call nominal evaluation requires 192,000 attempted calls per checkpoint including 1,000 absent controls. Reuse those traces for RQ1, RQ2 and the fixed RQ3 sweeps. At 1–5 completed calls per second, that is roughly 11–53 GPU hours per checkpoint for nominal generation. Partial-registry trace collection is additional. Budget from measured tokens/sec, effective batch size, and completion length.

| Work | Initial time allocation for one workstation |
| --- | --- |
| Synthea profile and note preparation | 2–12 hours for simulator and review, plus API queue time |
| 3B full, 3B adapters, 7B adapters | 2–12 GPU hours per nonprivate seed. Validate peak memory at 512 tokens. |
| DP-LoRA clipping and accounting | 4–24 GPU hours per seed, with per-patient gradient implementation affecting rate |
| RQ1 offline scoring | 1–6 hours with local cached likelihoods, excluding the GPU time to score 4,096 candidates per canary |
| RQ2 trajectory scoring | 1–8 CPU hours after nominal generation, depending on distinct parsed profiles and registry size |
| RQ3 noise, ablation and adaptation scoring | 4–24 CPU hours after traces, depending on registry replicates. Budget extra GPU time for each adaptive trace policy. |

The author workstation target is one RTX 5000 Ada GPU with 32 GB memory and 41 GB system RAM. Run one checkpoint at a time. Stream inference batches and keep only adapter or BF16 full checkpoints as needed. The development host exposed Intel graphics only. These memory and runtime estimates have not been benchmarked there.

Generative AI assisted with preparing the manuscript draft and code scaffold, reference discovery, and figure construction. Author verification and disclosure are required before submission.
