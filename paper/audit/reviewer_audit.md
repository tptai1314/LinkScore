# Reviewer-style audit

## Scope and contributions

The draft targets A9's clinical fine-tuning metric, defines the synthetic probabilistic linkage endpoint, and leaves all three locked RQs, the ablations and adaptation intact. Its contribution list is a four-cue oracle-checked metric, a five-setting comparison with three common proxy metrics, and a reusable synthetic trace evaluator. The second contribution is currently a protocol. Analytic definitions, numerical fixture correctness and compiled figures are available.

## Likely reviewer objections

- Novelty is narrow. Morris et al. already use correct patient recovery to evaluate anonymization. Pollet et al. quantify training-name extraction by query budget. Ronaghi et al. test contextual disclosure in a clinical LM and MedPriv-Bench covers contextual PHI leakage. The manuscript's new comparison must be supported by independent output-to-registry attribution and ranking evidence across matched tuning regimes.
- The 0.9 threshold may be overly strict given four fields and thousands of candidates. A zero or near-zero rate may be informative about this setup, yet can be caused by calibration or cohort design. Show candidate density, coverage-normalized risk, false links, budget effects and threshold sensitivity before inferring that a regime is protective.
- The working posterior assumes near independence where dependence is likely, and a budget maximum magnifies miscalibration. Use disjoint calibration and end-to-end calibration checks at the locked registry size, including selected outcomes and absent cases.
- A synthetic handle, discharge template, diagnostic labels and a public-style registry with a diagnosis field all constrain external validity. English category errors, demographic-only conditions, opaque handles and validity/utility checks are prespecified. Document how the synthetic service relates to a plausible deployment.
- Full tuning is measured only at 3B. Report paired Llama contrasts and treat Qwen as replication. Verify that DP accountant, optimization budget and attainable utility are comparable enough to interpret scores.
- Synthetic evaluation throughput and completion date are material. Pilot estimates are planning ranges.

## Current disposition

Premature for empirical submission until the registered results and validity checks exist. No new equivalence or privacy theorem is claimed. A decision-rule derivation and computational bounds are included. The draft and paper-facing fixtures were separately compiled, with fixtures excluded from the deliverable. The bibliography and scope checks are documented in the adjacent audits. Training/interface integration, actual privacy accounting, final results, licensing and author verification are pending.
