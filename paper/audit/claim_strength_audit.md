# Claim strength audit

| Draft claim or expectation | Disposition |
|---|---|
| QLoRA looks safer with MIA and riskier with linkage | Recast as a hypothetical illustration and a prespecified two-contrast test. |
| Evidence that metrics disagree on LinkScore | Recast as a pending empirical contribution. Prior work supports disagreement among its own metrics only. |
| LinkScore exactly estimates real patient harm | Weakened to an oracle-verified synthetic linkage endpoint conditional on access, registry and policy. |
| A posterior above 0.9 ensures low false-link probability | Replaced with model-based scoring and independent calibration and false-link diagnostics. |
| DP-LoRA achieves ε of 1 or 8 and fits the hardware | Target ε and planned configuration only. Require accounting and peak memory before claiming achieved privacy or feasibility. |
| QLoRA would always be safer or a negative result would disprove linkage risk | Removed. Scores are conditional on task, auxiliary information and evaluated policy. |
| Human data, consent, licensing or release cleared | No such claim. Synthetic data only at present. MIMIC-IV-Note forbids identification and credentialing alone does not permit linkage to individuals. |
| Novel by priority or exhaustive coverage | Removed. Related work documents overlap and the narrow remaining comparison. |
