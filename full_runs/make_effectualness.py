"""Collect the effectualness of every test signal into data/effectualness/*.npz (used by the figures).

The effectualness of a signal is its largest match with any template of a search, maximized over time and phase; for
dot-search over the library points and over physical orientations, for IAS-HM also over the harmonic amplitudes.
Each file has weight (rho_opt^3, times the importance weight of the injected SNR for NSBH) and eff_<search>.

For the BBH banks, as_run/ownbank/collect.py adds the searches with only the templates of the region (see make_vt_events.py).

Usage: DOTSEARCH_RUNS=<directory of the full runs> python make_effectualness.py
"""
import glob, os
from pathlib import Path
import numpy as np

RUNS = Path(os.environ['DOTSEARCH_RUNS'])
OUT = Path(__file__).resolve().parents[1] / 'data' / 'effectualness'
OUT.mkdir(parents=True, exist_ok=True)


def save(name, weight, **cols):
    np.savez_compressed(OUT / f'{name}.npz', weight=(weight / weight.mean()).astype(np.float32),
                        **{k: np.asarray(v, np.float32) for k, v in cols.items()})
    print(name, len(weight))


def bank(ib, kind):
    fs = [np.load(f) for f in glob.glob(str(RUNS / f'pareto/results/bankeff_BBH{ib}/{kind}_*.npz'))]
    d = {k: np.concatenate([f[k] for f in fs]) for k in ('idx', 'eff_hm', 'eff_22', 'sigma')}; o = np.argsort(d['idx'])
    return {k: v[o] for k, v in d.items()}


for ib, f in [(2, 'BBH2_P_n24000_K100_no48_K100_r8_KT100'), (4, 'BBH4_P_n24000_K100_no48_K60_r8_KT60'), (7, 'BBH7_P_n6000_K100_no48_K60_r5_KT60')]:
    z = np.load(RUNS / f'pareto/results/libeff/{f}_n2000.npz'); b = bank(ib, 'P')
    assert np.allclose(z['sigma'], b['sigma'], rtol=1e-3)
    save(f'bbh{ib}_precessing', z['sigma'].astype(float) ** 3, eff_dotsearch=z['phys'], eff_b22=b['eff_22'], eff_iashm=b['eff_hm'])
for ib, f in [(2, 'ecc_BBH2_E_K150_r8_KT150'), (4, 'ecc_BBH4_E_K80_r10_KT80')]:
    z = np.load(RUNS / f'pareto/results/libeff/{f}_n2000.npz'); b = bank(ib, 'E')
    assert np.allclose(z['sigma'], b['sigma'], rtol=1e-3)
    save(f'bbh{ib}_eccentric', z['sigma'].astype(float) ** 3, eff_dotsearch=z['phys'], eff_b22=b['eff_22'], eff_iashm=b['eff_hm'], e10=z['e'])

# eccentric and precessing: match the rows of the two sets of files by the source parameters
ref = [np.load(RUNS / f'ecc/cache/sig_BBH_2_test_TP_pop_e0.4_f10_g0.1_n2000_s{s}.npz') for s in (23, 24)]
rows = np.concatenate([z['rows'] for z in ref]); w = np.concatenate([z['sigma'] for z in ref]).astype(float) ** 3
w[2556] = 0                                 # waveform with an artifact in its subdominant harmonics (App. E)


def mapped(kind, key):
    out = []
    for s, z in zip((23, 24), ref):
        a = np.load(RUNS / f'ecc/results/t4_base_s{s}_{kind}.npz'); at = {tuple(np.round(x, 12)): i for i, x in enumerate(a['rows'])}
        out.append(a[key][[at[tuple(np.round(x, 12))] for x in z['rows']]])
    return np.concatenate(out)


tp = np.load(RUNS / 'ecc/results/t6_place_BBH_2_TP_pop_e0.4_f10_g0.1_K200_r8_th0.97_z8_s121-122-123_q0.4_emin0.25_nc53377_base25454_sig.npz')
save('bbh2_eccentric_precessing', w, eff_dotsearch=tp['phys'], eff_b22=mapped('bank', 'e22'), eff_iashm=mapped('bank', 'phys'),
     eff_circular_library=mapped('lib', 'phys'), e10=rows[:, 8])

# NSBH, precessing: the physical fit of the worst-fitted signals was refined with a local optimization over the orientation
N = RUNS / 'nsbh/results'
for mc, lib, opt in [(2.4, 'all4000', 'all4000'), (4.0, 'tgt2', 'tgt2_keep')]:
    tag = f'f20_mc{mc:.3f}_w0.0200'; z = np.load(N / f'n24_ff_{tag}_{lib}.npz'); o = np.load(N / f'n30_physopt_{tag}_{opt}.npz')
    eff = z['ff2'].astype(float).copy(); eff[o['idx']] = np.maximum(eff[o['idx']], o['physopt'])
    r = np.concatenate([np.load(RUNS / f'nsbh/cache/sig_{tag}_P_test_n2000_s{s}.npz')['rows'] for s in (22, 23)])
    save(f'nsbh_mc{mc}_precessing', z['w'].astype(float), eff_dotsearch=eff, eff_b22=z['ff22'], chi1_perp=np.hypot(r[:, 2], r[:, 3]))
z = np.load(N / 'ne3_f20_mc2.400_w0.0200_e0.2_r8_th0.95_s21-22-23-24-25-26-31e-32e-33c-34c-41q-42q-43q-44q_sig.npz')
b = np.load(N / 'ne8_bankff_f20_mc2.400_w0.0200_e0.2_sig.npz'); assert np.allclose(z['rows'], b['rows'])
save('nsbh_mc2.4_eccentric', z['sigma'].astype(float) ** 3, eff_dotsearch=z['phys'], eff_b22=b['ff'], e20=z['rows'][:, 4])
