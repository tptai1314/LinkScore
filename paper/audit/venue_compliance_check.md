# ACL 2027 and ARR format audit

Checked November 24, 2026 using the [ACL 2027 main conference call](https://2027.aclweb.org/calls/main/), [ARR call](https://aclrollingreview.org/cfp), [ACLPUB formatting instructions](https://acl-org.github.io/ACLPUB/formatting.html), and [official style repository](https://github.com/acl-org/acl-style-files).

| Requirement | Status | Evidence |
|---|---|---|
| Official template | Pass | Unmodified acl.sty and acl_natbib.bst at official repository HEAD d5adc823ff0f80f98c80405ca0ab66c68e684409. |
| Class and mode | Pass | 11pt article and acl review mode. Review ruler and page numbers visible. |
| A4, two columns, Times and unchanged geometry | Pass | PDF is 595.276 by 841.89 pt. No custom geometry, font changes, or global spacing compression. Required wide figures and table use span floats. |
| Long paper body at most eight pages | Pass | Body ends on p. 7. Total PDF length is 11 pages. |
| Unnumbered Limitations after conclusion and before references | Pass | Conclusion and Limitations begin on p. 7 in order. No new experiments in Limitations. |
| Unnumbered ethics section | Pass | Ethical Considerations begins p. 7 as ARR recommends. It discusses disclosure and misattribution. |
| Responsible NLP checklist | Draft | audit/venue_checklist.md. Author must confirm completed-study answers and enter disclosure. |
| Natbib citation commands and ACL bibliography style | Pass | Style selects acl_natbib, and IEEE / ACL / DOI links resolve as recorded. References begin p. 8. |
| Appendices after references, same PDF and two columns | Pass | Appendix A begins p. 10 and Appendix B p. 11. |
| Anonymous paper, figure source and PDF metadata | Pass | Blank PDF author metadata. No identifying author, sponsor, acknowledgement or artifact link in paper-facing files. Internal reference renders and audits remain local. |
| Full-width and single-column figures | Pass | Figure 1 top of p. 2, width designed for textwidth. Figures 2 and 3 column width. Other diagrams and plotted panels use full width. |
| Compiler and reference checks | Pass | The draft and populated fixture builds succeeded. The final compact version also recompiles with latexmk using the generated bibliography. The isolated replay matches the delivered PDF text. No LaTeX errors, overfull boxes, undefined references/citations or duplicate labels. MiKTeX emitted its routine update reminder. |
| Completed research standard | Pending | Draft has marked placeholders. It needs real experimental results and author approval before submission. |
| Eligible cycle | Verified | Latest ARR submission is January 4, 2027 at 11:59 p.m. anywhere on Earth. Summer and autumn 2027 fall outside this call. |
| Commitment, final policy and author obligations | Confirm | Commitment link and deadline had not been announced in the checked call. Confirm later updates, profile/reviewing obligations, authorization and AI disclosures before submission. |

Kit fingerprints: acl.sty SHA-256 19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE. acl_natbib.bst SHA-256 6FBB306202290F4B68E74AC1460A8B27398500CB6DFEB4492E74C457EAE7CD1E.


