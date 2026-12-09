# Figure quality audit

Final preview DPI: 150. Reference figures were rendered at 110 dpi and inspected. Shared typography at figure scale is at least footnote size. All labels are integrated as TikZ or PGFPlots text. Pending visualizations contain no invented measurements.

| File and label | Page | Width | Icons | Arrow routes clean | Arrow over text | Text overlap | Print labels | Palette / grayscale | Bold first caption sentence | PNG inspected and reference compared | Fix applied | Layout |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| fig_overview.tex / fig:overview | 2 | Full | None | Yes | No | No | Yes | Yes / panel labels and line types | Yes | Yes / 58413 Figs. 1–2 | Shared panel geometry, explicit hypothesis | Pass |
| fig_threat_model.tex / fig:threat | 3 | Single | None | Yes | No | No | Yes | Yes / dotted observation | Yes | Yes / 48943 Figs. 7–10 | Split stacked nodes and separated the connector | Pass |
| fig_gap_evidence.tex / fig:gap | 3 | Single | None | N/A | No | No | Yes | Yes / distinct signs and labels | Yes | Yes / 58413 Figs. 1, 6 | Symbolic signs and placeholder label, with CSV-backed contrasts | Pass |
| fig_pipeline.tex / fig:pipeline | 5 | Full | None | Yes | No | No | Yes | Yes / solid and dashed lines | Yes | Yes / 58413 Fig. 2 and 48943 Figs. 5–8 | Moved trust boundary label and registry route into separate lanes | Pass |
| fig_experimental_setup.tex / fig:setup | 11 | Full | None | Yes | No | No | Yes | Yes / control line and textual stages | Yes | Yes / 58413 Fig. 2 | Vertically separated the stress-test box | Pass |
| fig_curves.tex / fig:curves | 11 | Full, three PGFPlots panels | None | N/A | No | No | Yes | Yes / circle and dashed square encoding when populated | Yes | Yes / 58413 Figs. 7, 11 and 48943 Fig. 3 | Empty axes with visible pending status and shared ranges | Pass |

Table 1 and Algorithm 1 were rendered and inspected also. The populated fixture build exercises the two dynamic tables/panels and all three curves. The figure pass denotes layout and caption checks. The numeric gap and empirical curves remain incomplete.
