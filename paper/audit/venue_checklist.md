# Draft ARR Responsible NLP checklist

Official form: https://aclrollingreview.org/responsibleNLPresearch/

| Item | Draft answer and location |
|---|---|
| A1 Limitations | Yes. Dedicated unnumbered Limitations section. |
| A2 Potential risks | Yes. Ethical Considerations and §3 discuss patient disclosure and false attribution. |
| B1 Cite assets | Yes, in draft. §5, §7 and Appendix A list Synthea and base model sources. Final IDs and coverage pending. |
| B2 Discuss license and terms | Partial. Appendix A lists applicable source and checkpoint licenses. Document all revisions, API terms and intended synthetic-release license. |
| B3 Existing artifact uses | Partial. Synthetic data preparation is specified. No restricted-note analysis was conducted. |
| B4 Identifiable or offensive information | Synthetic only in the plan. Verify generated text and protect restricted materials if future, licensed text analysis proceeds. |
| B5 Artifacts documentation | Partial. Appendix A and code README document schema and roles. Complete dataset statement and actual exclusions after generation. |
| B6 Data statistics | Planned counts in §5 and Appendix A. Supply realized eligibility, coverage, genre and group sizes. |
| C1/C2 Model size, budgets, setup | Planned in §7 and Appendix A. Record final hyperparameters, compute, runtime, version and peak memory. |
| C3 Descriptive statistics and uncertainty | Protocol in §7 and Appendix A. Three seeds, paired intervals and reporting schema are specified. Actual results require runs. |
| C4 Libraries or artifact settings | Partial. Code README and requirements specify evaluator environment. Report GPU trainer versions and checkpoint revisions. |
| D1–D5 Human participants or annotators | No participants under the planned synthetic protocol. Revise if authors add human annotation, institutional data or collaboration. |
| E1 AI assistance | Yes. Codex assisted with drafting from the supplied plan, citation discovery, LaTeX/TikZ and evaluation scaffolding. GPT-4o is planned for synthetic note generation. Disclose the actual scope in the ARR form and author-approved camera-ready acknowledgement as required. |
