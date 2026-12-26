"""Collect the remaining stored results (data/results) from the full runs.

Usage: DOTSEARCH_RUNS=<directory of the full runs> python make_results.py
"""
import json, os
from pathlib import Path
import numpy as np

RUNS = Path(os.environ['DOTSEARCH_RUNS']); OUT = Path(__file__).resolve().parents[1] / 'data' / 'results'; OUT.mkdir(parents=True, exist_ok=True)
load = lambda f: json.load(open(RUNS / f))

# settings of the energy cut: Table I (aligned spins, BBH-7) and Fig. 6(c) (precessing, BBH-2); VT relative to the full
# statistic at false-alarm rates 1e-2, 3e-3 and 1e-3 per second, without the signal-consistency test
names = {'table_1': ('p3_A_pop', {'E5, 1e-2, full': 'E k=5 p=0.01 -> FULL', 'theta_star search, 1e-3, full': 'DIR p=0.001 -> FULL',
                                  'E5, 3e-3, local': 'E k=5 p=0.003 -> DIR -> LOCAL m=64', 'E5, 1e-3, local': 'E k=5 p=0.001 -> DIR -> LOCAL m=64',
                                  'E5, 1e-4, local': 'E k=5 p=0.0001 -> DIR -> LOCAL m=64', 'E10, 1e-3, local': 'E k=10 p=0.001 -> DIR -> LOCAL m=64'}),
         'figure_6c': ('p3_BBH2_P_pop', {'full': 'FULL MLR (no gate)', **{f'{p}, {b}': f'SUB16x5 p={p} -> ' + ('FULL' if b == 'global' else 'DIR -> LOCAL m=64')
                                                                           for p in ('0.01', '0.003', '0.001', '0.0001') for b in ('global', 'local')}})}
out = {}
for key, (run, rows) in names.items():
    s = load(f'precessing/results/{run}/analysis.json')['schemes']; full = np.array(s['FULL MLR (no gate)']['vt'])
    out[key] = {k: dict(cost_us=round(s[v]['cost_us'], 4), vt=[round(x, 4) for x in np.array(s[v]['vt']) / full]) for k, v in rows.items()}
json.dump(out, open(OUT / 'energy_cut_settings.json', 'w'), indent=1)

# single numbers quoted in the text, from runs whose events are not included here: VT ratio and bootstrap error at 1e-3 per second
low_q = load('pareto/results/vt_lowq_BBH7_L41.json')['ratio']['iashm/b22_prior|all']
small = load('nsbh/results/ne6_f20_mc2.400_w0.0200_e0.2_s21-22-23-24-25-26/vt.json')['splits']['all']['lib+chi2 / bank+chi2']
aligned = np.load(RUNS / 'nsbh/results/n12_ff22_f20_mc4.000_w0.0200_Z.npz')['ff22']
json.dump({'IAS-HM / (2,2), aligned-spin BBH-7 injections with q < 0.2': [low_q['point'][2], low_q['std'][2]],
           'dot-search / (2,2), eccentric NSBH, library of 22707 points': [small['point'][2], small['std'][2]],
           'median effectualness of the (2,2) bank, NSBH at Mc = 4.0 with in-plane spins set to zero': float(np.median(aligned))},
          open(OUT / 'single_numbers.json', 'w'), indent=1)

# Fig. 6: (a) normalized squared singular values lam_<region>_<P: precessing, E: eccentric>; (b) resid_<P, Z: aligned>: residual
# power of 1000 BBH-2 library points against the rank; (d) dl: 2 ln(sum over the library) - 2 ln(sum over the ms nearest points)
with np.load(RUNS / 'report/fig_method_data.npz') as z:
    np.savez_compressed(OUT / 'method_figure.npz', ms=z['ms'], **{k: z[k].astype(np.float32) for k in z.files if k.startswith(('lam_', 'resid_')) or k in ('dl', 'inj_w')})
