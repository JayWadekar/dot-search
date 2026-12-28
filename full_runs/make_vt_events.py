"""Reduce the raw outputs of the full runs (~100 GB) to the event files data/vt_events/*.npz (~MB).

You only need this script if you redo the full runs; the files it writes are in the repository.
For every search we keep (i) the loudest background bins, down to a false-alarm rate of 0.03 /s, well below the thresholds
of the paper (1e-2 to 1e-3 /s), without and with the signal-consistency test, and (ii) the statistic of every injection.

The BBH template banks written here include the neighbouring regions (App. G).  as_run/ownbank/collect.py and collect_small.py then
rename them to b22_ext and iashm_ext, and add b22 and iashm with only the templates of the region itself.

Usage: DOTSEARCH_RUNS=<directory of the full runs> python make_vt_events.py
"""
import glob, json, os
from pathlib import Path
import numpy as np

RUNS = Path(os.environ['DOTSEARCH_RUNS'])
OUT = Path(__file__).resolve().parents[1] / 'data' / 'vt_events'
T_SEG = 262144 / 2048                       # each noise segment is 128 s at 2048 Hz
NSBH = RUNS / 'nsbh' / 'results'


def cat(pattern, keys, order='idx'):
    """Concatenate the chunks of a run, sorted by injection index."""
    files = [np.load(f) for f in glob.glob(str(pattern))]
    d = {k: np.concatenate([q[k] for q in files]) for k in keys}
    o = np.argsort(d[order], kind='stable')
    return {k: v[o] for k, v in d.items()}


def penalty(z2, chi2r):
    """Decrease of the squared SNR of the best-fitting template under the chi^2 reweighting (App. E)."""
    g = np.where(chi2r <= 1, 1.0, ((1 + chi2r ** 3) / 2) ** (-1 / 6))
    return np.nan_to_num(np.nanmax(z2, 1) - np.nanmax(z2 * g ** 2, 1))


class Events(dict):
    def add(self, name, noise, noise_chi2, inj, inj_chi2):
        """noise arrays: (segments, bins)."""
        nseg = len(noise); rank = int(0.03 * nseg * T_SEG)
        floor = min(np.sort(x.ravel())[::-1][rank] for x in (noise, noise_chi2))
        keep = np.maximum(noise, noise_chi2) >= max(floor, -1e30)
        self[f'noise_{name}'] = noise[keep].astype(np.float32); self[f'noise_{name}_chi2'] = noise_chi2[keep].astype(np.float32)
        self[f'noise_{name}_seg'] = np.nonzero(keep)[0].astype(np.int16)
        self[f'inj_{name}'] = inj.astype(np.float32); self[f'inj_{name}_chi2'] = inj_chi2.astype(np.float32)

    def save(self, path, nseg, weight, **pars):
        np.savez_compressed(OUT / path, nseg=nseg, T_seg=T_SEG, weight=(weight / weight.mean()).astype(np.float32),
                            **{k: v.astype(np.float32) for k, v in pars.items()}, **self)
        print(path, len(weight), 'injections', nseg, 'segments', os.path.getsize(OUT / path) // 1024, 'kB')


def chi2_scheme(T, d, key, prefix=''):
    """Statistic of one scheme of the BBH chi^2 runs (pareto/ and ecc/), without and with the test."""
    V = T[f'{key}_V']; Vc = V.copy()
    for i in range(len(V)):
        q = np.load(f'{d}/{prefix}noise{i}.npz'); j = q[f'{key}_id']
        if len(j):
            Vc[i, j] = V[i, j] - penalty(q[f'{key}_z2'], q[f'{key}_cr'])
    v = T[f'{key}_iv'].copy(); v[v < -1e30] = -np.inf
    Q = [np.load(f) for f in glob.glob(f'{d}/{prefix}inj[0-9]*.npz')]
    for q in Q:                             # the loudest IAS-HM injections were scored in the chi^2 run
        j = q[f'{key}_id']; m = np.isnan(v[j]); v[j[m]] = q[f'{key}_stat'][m]
    vc = v.copy()
    for q in Q:
        j = q[f'{key}_id']
        if len(j):
            vc[j] = v[j] - penalty(q[f'{key}_z2'], q[f'{key}_cr'])
    assert not np.isnan(v).any()
    return V, Vc, v, vc


NAMES = {'lib_gated': 'dotsearch', 'lib_full': 'full', 'b22p': 'b22', 'iashm': 'iashm'}


def bbh_precessing(ib):
    d = RUNS / f'pareto/results/chi2_BBH{ib}'; run = {2: 'p3_BBH2_P_pop', 4: 'p3_BBH4_P_pop', 7: 'p3_P_pop'}[ib]
    T = np.load(d / 'trig.npz'); I = cat(RUNS / f'precessing/results/{run}/inj_*.npz', ['idx', 'sigma', 'wimp'])
    assert np.array_equal(I['idx'], T['idx'])
    E = Events()
    for k, name in NAMES.items():
        E.add(name, *chi2_scheme(T, d, k))
    if ib == 2:                             # energy cut, then marginalization over the whole library
        s = RUNS / 'pareto/results/chi2_BBH2_subfull'; S = np.load(s / 'trig.npz'); V = S['V']; Vc = V.copy()
        for i in range(len(V)):
            q = np.load(d / f'noise{i}.npz'); j = q['lib_full_id']; same = T['lib_full_A'][i][j] == S['A'][i][j]
            Vc[i, j[same]] = V[i, j[same]] - penalty(q['lib_full_z2'], q['lib_full_cr'])[same]
            q = np.load(s / f'noise{i}.npz')
            if len(q['id']):
                Vc[i, q['id']] = V[i, q['id']] - penalty(q['z2'], q['cr'])
        v = S['iv'].copy(); vc = v.copy()
        for f in glob.glob(f'{d}/inj[0-9]*.npz'):
            q = np.load(f); j = q['lib_full_id']; m = S['reuse_i'][j]
            vc[j[m]] = v[j[m]] - penalty(q['lib_full_z2'], q['lib_full_cr'])[m]
        for f in glob.glob(f'{s}/inj[0-9]*.npz'):
            q = np.load(f)
            if len(q['id']):
                vc[q['id']] = v[q['id']] - penalty(q['z2'], q['cr'])
        E.add('cut_global', V, Vc, v, vc)
    E.save(f'bbh{ib}_precessing.npz', int(T['nseg']), I['sigma'] ** 3 * I['wimp'])


def bbh_eccentric(ib, sample):
    d = RUNS / f'pareto/results/chi2_ecc_BBH{ib}_{sample}'; T = np.load(d / 'trig.npz'); E = Events()
    for k, name in NAMES.items():
        if f'{k}_V' in T.files:
            E.add(name, *chi2_scheme(T, d, k))
    E.save(f'bbh{ib}_eccentric' + {'E': '', 'H': '_e0.3-0.5'}[sample] + '.npz', int(T['nseg']), T['sigma'] ** 3 * T['wimp'])


def bbh_eccentric_precessing():
    d = RUNS / 'ecc/results/t15_chi2_emin51k_ac'; T = np.load(d / 'trig.npz'); E = Events()
    for k in ('lib_gated', 'b22p', 'iashm'):
        E.add(NAMES[k], *chi2_scheme(T, d, k))
    w = T['sigma'] ** 3 * T['wimp'] * (T['idx'] != 2562)       # one injection with a waveform artifact (App. E)
    E.save('bbh2_eccentric_precessing.npz', int(T['nseg']), w, e10=T['e'])


def bbh_eccentric_precessing_small_library(with_full):
    """12841-point library, no signal-consistency test.  with_full: only the 100 noise segments on which we also evaluated the
    full statistic, to measure the effect of the cut and of the local marginalization; otherwise all 400 segments."""
    L = RUNS / 'ecc/results/t13_r8base_ac'; B = RUNS / 'ecc/results/t13_bank'
    Li = cat(L / 'inj_T*_*.npz', ['idx', 'gate', 'local']); Fi = cat(L / 'full_inj_T*_*.npz', ['idx', 'full'])
    Bi = cat(B / 'inj_bank_T*/inj_*.npz', ['idx', 'sigma', 'wimp', 's22p'])
    c = np.intersect1d(np.intersect1d(Li['idx'], Bi['idx']), Fi['idx']); c = c[c != 2562]
    Li, Fi, Bi = [{k: v[np.isin(D['idx'], c)] for k, v in D.items()} for D in (Li, Fi, Bi)]
    seg = [i for i in range(400) if (L / f'noise_seg{i}.npz').exists() and (not with_full or (L / f'full_noise{i}.npz').exists())]
    S = [np.load(L / f'noise_seg{i}.npz') for i in seg]; full = [np.load(L / f'full_noise{i}.npz')['full'] for i in seg] if with_full else []
    e5 = [s['gate'].astype(np.float32) for s in S]; th = float(np.quantile(np.concatenate(e5), 1 - 1e-3))
    mx = lambda rows: np.stack([r.reshape(-1, 256).max(1) for r in rows])
    X = {'dotsearch': (mx([np.where(g >= th, s['local'], -np.inf) for s, g in zip(S, e5)]), np.where(Li['gate'] >= th, Li['local'], -np.inf).max(1)),
         'b22': (mx([np.load(RUNS / f'pareto/results/BBH2/noise_bank/seg{i}.npz')['s22p'] for i in seg]), Bi['s22p'].max(1))}
    if with_full:
        X.update(cut_global=(mx([np.where(g >= th, f, -np.inf) for f, g in zip(full, e5)]), np.where(Li['gate'] >= th, Fi['full'], -np.inf).max(1)),
                 full=(mx(full), Fi['full'].max(1)))
    E = Events()
    for k, (n, i) in X.items():
        E.add(k, n, n, i, i)
        for q in ('noise', 'inj'):
            del E[f'{q}_{k}_chi2']
    E.save('bbh2_eccentric_precessing_12841pts' + ('' if with_full else '_all_noise') + '.npz', len(seg), Bi['sigma'] ** 3 * Bi['wimp'])


def nsbh_noise(files, V, chi):
    Vc = V.copy()
    for i, f in enumerate(files):
        c = np.load(f)[chi]; j = c[:, 0].astype(int)
        Vc[i, j] = V[i, j] - np.maximum(0, c[:, 1] - c[:, 2])
    return Vc


def by_segment(pattern):
    return sorted(glob.glob(str(pattern)), key=lambda f: int(f.split('noise')[-1][:-4]))


def nsbh_bank(d, T, n):
    V = T['bank_V'][:n]; Vc = V.copy()
    for i in range(n):
        r = np.load(d / f'bank_noise{i}.npz')['bank']
        Vc[i, r[:, 0].astype(int)] = r[:, 2]
    return V, Vc


def by_row(files, key):
    r = np.concatenate([np.load(f)[key] for f in files]); return r[np.argsort(r[:, 0])]


def nsbh_precessing(mc):
    tag = f'f20_mc{mc:.3f}_w0.0200'
    H = NSBH / {2.4: f'n5_{tag}_P_n48000_K250_no48_r8_th0.95c', 4.0: f'n5_{tag}_P_n48000_K400_no48_r8_th0.95'}[mc]
    C = H / 'chi2'; T = np.load(C / 'trig.npz'); nseg = len(T['bank_V']); E = Events()
    I = cat(H / 'inj_[0-9]*.npz', ['idx', 'sigma', 'wimp']); n = len(I['idx'])
    a = cat(NSBH / f'n10_{tag}_a22/inj_*.npz', ['idx', 'mx']); r = by_row(glob.glob(f'{C}/bank_inj*.npz'), 'bank')
    E.add('b22', *nsbh_bank(C, T, nseg), a['mx'].max(1), r[:, 2])
    # library, two-stage statistic ('b8') and the upper bound without the cut ('full': injections only, thresholds from
    # the cut statistic with the global marginalization)
    J = cat(H / 'inj_[0-9]*.npz', ['idx', 'mlr', 'local'])
    for k, name in (('b8', 'dotsearch'), ('full', 'upper_bound')):
        V = T[f'lib_{k}_V']; Vc = nsbh_noise([C / f'lib_noise{i}.npz' for i in range(nseg)], V, k)
        c = by_row(glob.glob(f'{C}/lib_inj*.npz'), k); v = nsbh_inj_stat(H, C, J, k)
        if mc == 2.4 or k == 'full':
            E.add(name, V, Vc, v, np.where(np.isfinite(v), v - np.maximum(0, c[:, 1] - c[:, 2]), v))
    if mc == 4.0:                           # final library (59845 points) with the two-level search for theta_star
        D = NSBH / f'n28_{tag}_P_n48000_K400_no48_r8_th0.95'; f = by_segment(D / 'noise[0-9]*.npz')
        th = threshold_b8(C); Q = cat(D / 'inj[0-9]*.npz', ['idx', 'gb8', 'v_old', 'chi_old', 'v_newh32', 'chi_newh32'])
        for s, name in (('old', 'dotsearch_36650pts'), ('newh32', 'dotsearch')):
            V = np.stack([np.load(x)[f'V_{s}'] for x in f]); c = Q[f'chi_{s}']
            v = np.where(Q['gb8'] >= th, Q[f'v_{s}'], -np.inf).max(1)
            E.add(name, V, nsbh_noise(f, V, f'chi_{s}'), v, np.where(np.isfinite(v), v - np.maximum(0, c[:, 0] - c[:, 1]), v))
        assert len(f) == nseg and np.array_equal(Q['idx'], I['idx'])
    rows = np.concatenate([np.load(RUNS / f'nsbh/cache/sig_{tag}_P_test_n2000_s{s}.npz')['rows'] for s in (22, 23)])[I['idx']]
    ff = np.load(NSBH / f'n12_ff22_{tag}.npz'); ff = ff['ff22'][np.searchsorted(ff['idx'], I['idx'])]
    E.save(f'nsbh_mc{mc}_precessing.npz', nseg, I['sigma'] ** 3 * I['wimp'], chi1_perp=np.hypot(rows[:, 2], rows[:, 3]), eff_b22=ff)


def threshold_b8(C):
    return json.loads(str(np.load(C / 'trig.npz')['thg']))['b8']['0.003']


def nsbh_inj_stat(H, C, J, k):
    """Statistic of the injections: with the cut on the largest subspace energy (threshold: pass fraction 3e-3 of the noise)
    and local marginalization, or the full statistic without a cut."""
    if k == 'full':
        return J['mlr'].max(1)
    g = np.load(H / 'inj_gb8.npz'); g = g['g_b8'][np.argsort(g['idx'])]
    return np.where(g >= threshold_b8(C), J['local'][:, :, 0], -np.inf).max(1)


def nsbh_eccentric():
    tag = 'f20_mc2.400_w0.0200'; seeds = '21-22-23-24-25-26-31e-32e-33c-34c-41q-42q-43q-44q'
    D = NSBH / f'ne6_{tag}_e0.2_s{seeds}/h32'; f = by_segment(D / 'noise[0-9]*.npz')
    C = NSBH / f'n5_{tag}_P_n48000_K250_no48_r8_th0.95c/chi2'; E = Events(); n = len(f)
    assert [int(x.split('noise')[-1][:-4]) for x in f] == list(range(n))
    V = np.stack([np.load(x)['V'] for x in f]); I = cat(D / 'inj[0-9]*.npz', ['idx', 'chi']); c = I['chi']; v = c[:, 0]
    r = by_row(glob.glob(str(NSBH / f'ne6_{tag}_e0.2_bank/bank_inj*.npz')), 'bank'); assert np.array_equal(r[:, 0].astype(int), I['idx'])
    E.add('b22', *nsbh_bank(C, np.load(C / 'trig.npz'), n), r[:, 1], r[:, 2])
    E.add('dotsearch', V, nsbh_noise(f, V, 'chi'), v, np.where(np.isfinite(v), v - np.maximum(0, c[:, 1] - c[:, 2]), v))
    S = [np.load(RUNS / f'nsbh/cache/ecc_sig_{tag}_e0.2_n2000_s{s}.npz') for s in (81, 82)]
    sg = np.concatenate([z['sigma'] for z in S]); e = np.concatenate([z['rows'] for z in S])[:, 4]; rng = np.random.default_rng(7)
    rho = 1 / (1 / 4.0 - rng.uniform(size=len(sg)) * (1 / 4.0 - 1 / 40.0))
    E.save('nsbh_mc2.4_eccentric.npz', n, (sg ** 3 * rho ** -2)[I['idx']], e20=e[I['idx']])   # eccentricity at 20 Hz


def two_detectors():
    """Network triggers with an energy cut that passes a fraction p of the samples in each detector; only sums above 8."""
    R = RUNS / 'precessing/results/t1_twodet_BBH2'; b = np.load(R / 'b22all.npz')['V']; kb = b >= np.sort(b.ravel())[::-1][8000]; P = (0.03, 0.01, 0.003)
    files = [np.load(p) for p in sorted(glob.glob(str(R / 'inj_*.npz')))]; I = {q: np.concatenate([f[q] for f in files]) for q in ('idx', 'signet', 'wimp', 'b22n', 'coh4096')}
    I = {q: v[np.argsort(I['idx'])] for q, v in I.items()}; out = dict(p=np.array(P), nseg=b.shape[1], T_noise=float(np.load(R / 'bins.npz')['Tn']), weight=I['signet'] ** 3 * I['wimp'], inj_b22=I['b22n'],
                                                                       inj_coherent=I['coh4096'], noise_b22=b[kb], noise_b22_seg=np.nonzero(kb)[1].astype(np.int16))
    for p in P:                                                  # written by as_run/report/twodet_cut/vt3.py
        with np.load(RUNS / f'report/twodet_cut/ev_{p}.npz') as z:
            out.update({f'noise_sum_{p}': z['noise_sum'].astype(np.float32), f'noise_coherent_{p}': z['noise_coherent'].astype(np.float32), f'noise_seg_{p}': z['noise_seg'].astype(np.int16), f'inj_sum_{p}': z['inj_sum']})
    f = OUT / 'bbh2_two_detectors.npz'; np.savez_compressed(f, **out); print(f.name, len(I['idx']), 'injections', os.path.getsize(f) // 1024, 'kB')


if __name__ == '__main__':
    for ib in (2, 4, 7):
        bbh_precessing(ib)
    for ib in (2, 4):
        for sample in 'EH':
            bbh_eccentric(ib, sample)
    bbh_eccentric_precessing(); bbh_eccentric_precessing_small_library(True); bbh_eccentric_precessing_small_library(False)
    nsbh_precessing(2.4); nsbh_precessing(4.0); nsbh_eccentric(); two_detectors()
