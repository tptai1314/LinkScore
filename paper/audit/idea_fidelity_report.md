# A9 idea fidelity

Reviewed all three pages of the local plan and the one-page reading guide. The project is new. The source index and metadata resolve from the topic directory at ../../../index.csv and ../../../source_metadata.json. From this paper directory they resolve at ../../../../index.csv and ../../../../source_metadata.json.

## LOCKED PAPER SPECIFICATION

- A9, LinkScore: Linkage-Grounded Privacy Metrics for Clinical LLM Fine-Tuning. ACL long paper through ARR, eight pages maximum. Anchor IDs are 48943 (gLbaA3jrFe) and 58413 (6YSRWeZUVW). Novelty risk in plan: Medium.
- Problem: estimate simulated patient linkage from generated clinical notes against a noisy registry and compare rankings with membership-inference attack (MIA) AUC, canary exposure, and PHI extraction. The anchors motivate privacy metric disagreement and the limitations of attacker accuracy as a proxy.
- Threat: the adversary queries a fine-tuned model and links parsed age, sex, admission month and diagnosis to an auxiliary registry. The registry is simulated. Ground-truth IDs are evaluator-only.
- RQ1 asks whether LinkScore ranks full fine-tuning, QLoRA and DP-LoRA differently from MIA AUC. RQ2 asks how many queries a stable estimate needs. RQ3 asks how sensitive LinkScore is to registry noise.
- In order: (1) generate a private set of 5,000 Synthea patients with GPT-4o notes and a noisy registry (2) fine-tune Llama-3.2-3B and Qwen2.5-7B, full fine-tuning for 3B only, QLoRA and DP-LoRA at epsilon 1 and 8 (3) elicit, parse and link with Fellegi–Sunter, then estimate the ground-truth-correct patient fraction above posterior 0.9 with bootstrap intervals (4) compute Kendall rank agreement.
- Figure 1 contrasts a hypothetical MIA preference for QLoRA and the opposite LinkScore order. Main comparison is five settings by four metrics. Registry noise, threshold and a partial-registry adaptive adversary remain in scope.
- Intended contributions are a harm-grounded metric, evidence about metric-ranking disagreement, and a reusable linkage harness. The evidence contribution is pending. The synthetic English study requires category-level analysis. A MIMIC-IV-Note subset or Vietnamese hospital partnership remains an optional, approval-dependent transfer study. The plan requests data release where permitted.

## Reconciliations

| Issue | Resolution |
|---|---|
| Plan says summer or autumn 2027 | The official ACL call specifies January 4, 2027 AoE as the latest eligible ARR submission. A later cycle needs a different venue or year. |
| Two backbones and listed methods imply seven settings, with five specified for the main table | Main table uses four Llama settings plus Qwen QLoRA. Two Qwen DP-LoRA settings form a supplementary replication. Within-Llama rankings are primary. |
| Plan proposes a figure showing reversal and early gap numbers | The figure is explicitly hypothetical and the gap display uses symbolic comparisons while experiment results are unavailable. |
| Plan says posterior above 0.9 | Strict inequality. Correct linkage requires evaluator confirmation. Wrong accepted identities are counted separately. |
| Plan suggests per-language analysis | Primary notes are English. Report English error categories and mark cross-language evidence pending. |
| Plan says seed baselines are the anchor metrics | Anchor 48943 benchmarks extraction, identity probing and MIA. The four-metric locked grid uses MIA AUC, exposure and simulated PHI extraction as prespecified comparators. Exposure is sourced independently. |
| Plan calls the reading materials top-rated | The index reports local review means. Neither manuscript is represented as peer-reviewed or accepted. |

The reading guide and anchor PDFs included imperative text directed at authors or reviewers, including an ICLR review/AI-policy footer in anchor 48943. It was treated as document content. The user's pasted brief and the official venue sources were used for project decisions.

