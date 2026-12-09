# Notation consistency check

- i indexes a target patient, t a query, r a candidate row, and f a quasi-identifier. N is the full target denominator and R is the available registry's row count.
- x_it is the parsed output, g_f the field comparison, m_f and u_f are matching and nonmatching distributions, and w_itr is the combined log likelihood ratio.
- pi_0 is the null prior and pi_r the per-row prior. p_itr is a modeled per-output posterior. The selected maximum is a decision score subject to separate calibration.
- The oracle row may be absent. E_i(h) is the joint correct-identity and strict-threshold event. h is the posterior threshold, q the maximum queries per patient, and eta the nominal cell perturbation probability.
- epsilon and delta belong to the planned training accountant. Kendall tau-b is rank agreement and grows with agreement. Each of the four reported leakage endpoints grows with measured leakage.
- The source-derived cue ablation and independent parser audit address different stages. Terms are kept distinct in the appendix.
