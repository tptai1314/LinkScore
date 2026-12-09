# LinkScore manuscript

The anonymized ACL-format protocol draft builds from main.tex. The evidence needed for an empirical submission remains pending. The current PDF labels the hypothetical reversal, placeholder table, and planned curve axes.

- sections and appendix contain the manuscript source.
- figures contains the shared TikZ and PGFPlots style, six figure files, and the manuscript table.
- code contains the synthetic evaluation scaffold, three RQ configurations, a fixture check, and the input contract.
- results is the import location for completed synthetic evaluation outputs. Fixture CSVs stay outside this directory.
- audit contains the plan fidelity, novelty search, citation, figure, venue, method, reviewer and submission records.
- figure_previews contains 150-dpi previews from the compiled manuscript. reference_figures contains 110-dpi reference page renders for local comparison. Reference renders and internal audits are working materials and do not belong in a public or submission package.

Build from this directory using `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`. On MiKTeX, put Perl on PATH. This build used the local Git for Windows Perl.
