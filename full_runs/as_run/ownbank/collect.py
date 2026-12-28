"""Collect the own-bank runs (out/) into the event files and effectualness files of the public repo.
In every BBH file: b22, iashm = only the region's own templates; b22_ext, iashm_ext = with the neighbouring sub-banks (the previous b22, iashm)."""
import numpy as np, glob, os, shutil
D = '@RUNS@/'; R = D + '../../data/'; O = D + 'ownbank/out/'; B = D + 'ownbank/data_ext/'   # B: untouched copies
if not os.path.exists(B): shutil.copytree(R + 'vt_events', B + 'vt_events'); shutil.copytree(R + 'effectualness', B + 'effectualness')
F32 = np.float32
def trim(noise, chi, nseg):
    """Keep the loudest bins, as in make_vt_events.Events.add; noise: (segments, loudest bins)."""
    rank = int(0.03 * nseg * 128); fl = min(np.sort(x.ravel())[::-1][rank] for x in (noise, chi)); k = np.maximum(noise, chi) >= fl
    return noise[k], chi[k], np.nonzero(k)[0].astype(np.int16), fl
def load(p): return {k: v for k, v in np.load(p).items()}
def inj(ib, sets): z = [np.load(O + f'inj{ib}_{s}_0.npz') for s in sets]; i = np.concatenate([x['idx'] for x in z]); assert (np.diff(i) > 0).all(); return i, {s: np.concatenate([x[s] for x in z]) for s in ('b22', 'iashm')}
def noise(ib, n):
    if ib == 7:
        a = load(B + 'vt_events/bbh7_aligned.npz'); out = {}
        for s in ('b22', 'iashm'):
            o = '_own' if 'noise_b22_own' in a else ''; q = [a[f'noise_{s}{o}{x}'] for x in ('', '_chi2', '_seg')]; k = q[2] < n; out[s] = (q[0][k], q[1][k], q[2][k])
        return out
    Z = [np.load(O + f'noise{ib}_{i:03d}.npz') for i in range(n)]; out = {}
    for s in ('b22', 'iashm'):
        a, c = (np.stack([z[f'{s}_{t}'] for z in Z]) for t in (0, 1)); x = trim(a, c, n); worst = a.min(1).max(); print(f'   BBH-{ib} {s} {n} segments: floor {x[3]:.2f}, highest 8th-loudest bin {worst:.2f}'); out[s] = x[:3]
    return out
def ids(ib, x): return np.sort(np.load(D + f'pareto/results/chi2_ecc_BBH{ib}_{x}/trig.npz')['idx'])
T15 = np.load(D + 'ecc/results/t15_chi2_emin51k_ac/trig.npz')['idx']; w = lambda n: ['H3%d' % i for i in range(n)]
JOBS = {'bbh2_precessing': (2, ['P'], None), 'bbh4_precessing': (4, ['P'], None), 'bbh7_precessing': (7, ['P'], None), 'bbh2_eccentric': (2, ['E23', 'E24', 'E25', 'E26'], ids(2, 'E')), 'bbh4_eccentric': (4, ['E23', 'E24', 'E25', 'E26'], ids(4, 'E')),
        'bbh2_eccentric_e0.3-0.5': (2, w(4), ids(2, 'H')), 'bbh4_eccentric_e0.3-0.5': (4, w(6), ids(4, 'H')), 'bbh2_eccentric_precessing': (2, ['T23', 'T24'], T15)}
for name, (ib, sets, want) in JOBS.items():
    e = load(B + f'vt_events/{name}.npz'); n = int(e['nseg']); N = noise(ib, n); i, I = inj(ib, sets); 
    if want is not None: assert np.isin(want, i).all(), (name, len(want), len(i)); k = np.searchsorted(i, want)
    else: k = np.arange(4000); assert len(i) == 4000
    assert len(k) == len(e['weight']), (name, len(k), len(e['weight'])); out = {}
    for q, v in e.items():
        p = q.split('_'); out['_'.join([p[0], p[1] + '_ext', *p[2:]]) if p[0] in ('noise', 'inj') and p[1] in ('b22', 'iashm') else q] = v
    for s in ('b22', 'iashm'):
        a, c, g = N[s]; out[f'noise_{s}'], out[f'noise_{s}_chi2'], out[f'noise_{s}_seg'] = a.astype(F32), c.astype(F32), g.astype(np.int16); out[f'inj_{s}'], out[f'inj_{s}_chi2'] = I[s][k].T.astype(F32)
        if f'inj_{s}_ext' in out: x = out[f'inj_{s}'] - out[f'inj_{s}_ext']; hi = out[f'inj_{s}_ext'] > 40; print(f'{name:28s} {s:6s} own - ext statistic, median {np.median(x[hi]):.2f}, max {x[hi].max():.2f}, corr {np.corrcoef(out[f"inj_{s}"][hi], out[f"inj_{s}_ext"][hi])[0, 1]:.4f}')
    np.savez_compressed(R + f'vt_events/{name}.npz', **out)
# aligned BBH-7: rename only
for d, pre in (('vt_events', ('noise', 'inj')), ('effectualness', ('eff',))):
    e = load(B + f'{d}/bbh7_aligned.npz'); out = {}
    if not any('_own' in q for q in e): continue          # already with the present names
    for q, v in e.items():
        for s in ('b22', 'iashm'):
            for p in pre:
                if q.startswith(f'{p}_{s}'): q = q.replace(f'{s}_own', s) if f'{s}_own' in q else q.replace(s, s + '_ext')
        out[q] = v
    if d == 'effectualness': out['eff_b22'] = np.load(O + 'eff7_A.npz')['eff_b22'].astype(F32)
    np.savez_compressed(R + f'{d}/bbh7_aligned.npz', **out); print(d, list(out))
for name, f in {'bbh2_precessing': ['2_P'], 'bbh4_precessing': ['4_P'], 'bbh7_precessing': ['7_P'], 'bbh2_eccentric': ['2_E'], 'bbh4_eccentric': ['4_E'], 'bbh2_eccentric_precessing': ['2_T23', '2_T24']}.items():
    e = load(B + f'effectualness/{name}.npz'); z = [np.load(O + f'eff{x}.npz') for x in f]
    for s in ('b22', 'iashm'):
        a = e[f'eff_{s}']; e[f'eff_{s}_ext'] = a; b = np.concatenate([x[f'eff_{s}'] for x in z]).astype(F32); assert len(b) == len(a), (len(b), len(a)); print(f'{name:28s} {s:6s} own - ext effectualness: max {(b - a).max():.4f}, median {np.median(b - a):.4f}, corr {np.corrcoef(a, b)[0, 1]:.3f}'); e[f'eff_{s}'] = b
    np.savez_compressed(R + f'effectualness/{name}.npz', **e)
