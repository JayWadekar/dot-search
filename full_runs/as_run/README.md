# Original scripts of the larger runs

These are the scripts that produced the eccentric, NSBH and two-detector results, the libraries of BBH-0, and the plotted
data of Figs. 1 and 6. Only the paths were changed. They are research code: dense, and controlled by environment variables
that each script describes in its first lines. To understand the method, read the `dotsearch` package instead; to redo the
precessing BBH results, use `../run_bbh_precessing.py`, which does not need anything from this folder.

**Requirements.** The IAS search pipeline and its O4 template bank (not public), a machine with ~40 cores and ~200 GB of
memory, and for eccentric signals `pyseobnr` (SEOBNRv5EHM) or `teobresums` (TEOBResumS-Dalí). Run `bash setup.sh IAS_REPO
IAS_BANKS` first. We have not rerun these scripts from this folder.

| Result | Scripts, in order |
|---|---|
| Template prior and baselines, all BBH regions | `precessing/scripts/p4_prior.py`, `pareto/scripts/q1_prod.py`, `phi_merge.py`; effectualness: `q2_bankeff.py`, `q3_libeff.py` |
| Signal-consistency test, precessing BBH | `pareto/scripts/q14_chi2.py`, `q17_chi2_subfull.py` |
| Eccentric BBH (Fig. 2c, Table I) | `ecc/scripts/e2_basis.py`, `e3_pool.py`, `e4_place.py`, then `e7_harness.py` (dot-search) and `pareto/scripts/q1_prod.py` (banks), `q15_chi2_ecc.py` (test), `q7_ecc_libeff.py` |
| Eccentric and precessing BBH (Fig. 2a) | `ecc/scripts/t3_basis.py`, `t20_selfpool.py`, `t6_place.py`, `t23_cleanlibc.py`, `t13_harness.py`, `t13_bank.py`, `t15_chi2_tp.py`, `t4_base.py`; full statistic: `t18_full.py`, `t24_gatefull_vt.py` |
| Precessing NSBH (Fig. 3a) | `nsbh/scripts/n1_basis.py`, `n2_pool.py`, `n2_merge.py`, `n3_place.py`, extra points: `n22_pool_target.py`, `n23_place_more.py`; bank: `n4_bank.py`, `n4b_bank.py`, `n7_lloid.py`; search: `n5_harness.py`, `n27_hier.py`, `n28_harness_hier.py`, `n17_chisq_trig.py`; effectualness: `n12_ff22.py`, `n24_ff_lib.py`, `n30_physopt.py` |
| Eccentric NSBH (Fig. 3b) | `nsbh/scripts/ne2_ecc.py`, `ne3_place_ecc.py`, `ne6_harness_ecc.py`, `ne8_bank_ff.py` |
| Two detectors (Fig. 9) | `precessing/scripts/p3_harness.py`, `t1_twodet.py`; then, for each energy cut, `report/twodet_cut/inj_gate.py`, `noise_sub.py`, `coh_new.py`, `vt3.py` (these need the BBH-2 library of `../run_bbh_precessing.py`) |
| BBH template banks with only the templates of the region itself | `ownbank/sig.py`, `run.py` (through `noise.sh`, `inj.sh`), `two.py`, `eff_aligned.py`, `lowq.py` |
| Library over BBH-0 (App. H 2) | `fastbank/scripts/f1_grid.py`, `f2_pool.py`, `f5_tile.py`, `f6_add.py` (124 core-hours in total) |
| Plotted data of Figs. 1 and 6 | `report/fig_summary_modes.py`, `fig_summary_data.py`, `fig_method_data.py` |

When the runs are done, `../make_vt_events.py`, `../make_effectualness.py` and `../make_results.py` collect the files in `data/`. For the BBH searches they
write the banks that include neighbouring regions; `ownbank/collect.py` and `collect_small.py` then rename these to `b22_ext` and
`iashm_ext` and add the searches with the region's own templates as `b22` and `iashm`.
