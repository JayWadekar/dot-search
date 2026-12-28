"""dot-search against IAS-HM on aligned-spin signals with higher harmonics in BBH-7, for all mass ratios of the IAS-HM bank, q > 1/18 (Fig. 7b).

  python run_bbh7_aligned.py library                     basis, library, test signals and threshold of the energy cut
  python run_bbh7_aligned.py effectualness
  python run_bbh7_aligned.py noise START COUNT           noise segments (the paper uses 0-383)
  python run_bbh7_aligned.py injections START COUNT      (the paper uses 0-3999)
  python run_bbh7_aligned.py collect                     event file and VT ratios

Outputs go to full_runs/output/bbh7_aligned/.  Set N_CORES as for run_bbh_precessing.py.
"""
import os, sys, time
from pathlib import Path
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, os.environ.get('N_CORES', '8'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dotsearch import library as lb, search, simulate as sim, statistic as st, vt, waveforms as wf
from dotsearch.region import Region
from dotsearch.template_bank import OWN_SUB_BANKS, TemplateBank

OUT = Path(__file__).resolve().parent / 'output' / 'bbh7_aligned'; OUT.mkdir(parents=True, exist_ok=True); N_CORES = int(os.environ.get('N_CORES', 8))
T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:6.0f} s]', *a, flush=True)
with np.load(wf.INPUTS / 'bbh7_aligned_masses.npz') as z:        # rows [m1, m2, s1z, s2z]
    COVER, TRAIN, TEST = z['cover'], z['population_train'], z['population_test']
region = Region(7); N_SVD, R = 60, 5


def draw(p, n, rng):
    """theta of n binaries drawn from the rows of p, with their aligned spins."""
    p = p[rng.choice(len(p), n, replace=n > len(p))]; o = np.zeros((n, 2)); return np.c_[p[:, :2], o, p[:, 2], o, p[:, 3]]


def half_and_half(n, rng):
    return np.concatenate([draw(COVER, n // 2, rng), draw(TRAIN, n - n // 2, rng)])


class Aligned(search.Comparison):
    """Also runs the template-bank searches with the neighbouring sub-banks (names ending in _ext)."""
    SEARCHES = ('dotsearch', 'b22_ext', 'iashm_ext', 'b22', 'iashm')

    def __init__(self, library):
        super().__init__(region, library); self.own = self.bank; self.bank = TemplateBank(region, neighbours=True); self.mask = np.isin(self.bank.sub_bank, OWN_SUB_BANKS[7])

    def _all(self, correlate, Z, n):
        """Statistics of all searches.  We filter once; `statistics` asks for the filters in order, in blocks of templates."""
        X = correlate(self.bank.filters.reshape(-1, len(wf.FREQS))).reshape(-1, 3, n)
        def replay(x):
            at = [0]
            def block(h):
                a = at[0]; at[0] += len(h) // 3; return x[a:at[0]]
            return block
        return (self.search(Z, self.threshold), *self.bank.statistics(replay(X), n), *self.own.statistics(replay(X[self.mask]), n))

    def _penalty(self, name, x):
        if name == 'dotsearch':
            return super()._penalty(name, x)
        b = self.bank if name.endswith('_ext') else self.own
        return sim.chi2_penalty(x, b.best_templates_22(x) if name.startswith('b22') else b.best_templates_hm(x))

    def noise_segment(self, seed):
        d = sim.noise(seed); out = {}
        for name, x in zip(self.SEARCHES, self._all(lambda f: sim.matched_filter(d, f), self._filter(d), wf.N_SAMPLES)):
            top, at = sim.loudest_per_bin(x); k = np.argsort(top)[::-1][:self.n_top]; k = k[np.isfinite(top[k])]
            out[name] = top[k], np.array([top[i] - self._penalty(name, sim.shift(d, at[i] * wf.DT)) for i in k])
        return out

    def injection(self, d, test_above=8.0):
        near = lambda f: sim.matched_filter_near(d, f).T; out = {}
        for name, x in zip(self.SEARCHES, self._all(near, near(self.B).T, len(sim.WINDOW))):
            i = x.argmax(); s = x[i]; out[name] = s, s - self._penalty(name, sim.shift(d, sim.WINDOW[i])) if s > test_above else s
        return out


def build():
    rng = np.random.default_rng(12); S, _ = lb.signals(half_and_half(6000, rng), wf.draw_extrinsic(6000, rng), region, N_CORES); B, lam = lb.svd_basis(S, N_SVD); del S; log('basis')
    theta = half_and_half(4000, np.random.default_rng(5)); M = lb.mode_coefficients(theta, B, region, 24, N_CORES); Q, W = lb.compress(M, R); k = lb.place(M, Q, W, B); log(f'library: {len(k)} points')
    rng = np.random.default_rng(33); S, _ = lb.signals(draw(TRAIN, 6000, rng), wf.draw_extrinsic(6000, rng), region, N_CORES); lib = dict(B=B, theta=theta[k], Q=Q[k], W=W[k], weights=lb.population_weights(Q[k], B, S))
    rng = np.random.default_rng(22); theta = draw(TEST, 4000, rng); S, sigma = lb.signals(theta, wf.draw_extrinsic(4000, rng), region, N_CORES); np.savez(OUT / 'test_signals.npz', theta=theta, S=S, sigma=sigma)
    ds = st.DotSearch(lib['Q'], lib['W'], lib['weights']); E = np.concatenate([ds.energy(sim.matched_filter(sim.noise(5000 + i), B, N_CORES).T) for i in range(48)])
    np.savez(OUT / 'library.npz', threshold=np.quantile(E, 1 - 1e-3), **lib); log('threshold of the energy cut', np.quantile(E, 1 - 1e-3))


def bank_effectualness(S, filters):
    """Match with the best template over +-40 ms: (2,2) only, and free amplitudes of the three (orthonormal) harmonics."""
    F = filters.reshape(-1, filters.shape[2]).astype(np.complex64); lam, U = np.linalg.eigh((F @ F.conj().T).astype(np.complex128)); k = lam > 1e-6 * lam[-1]
    V = (U[:, k] / np.sqrt(lam[k])).conj().T.astype(np.complex64) @ F; C = (F @ V.conj().T).conj().T; E = np.exp(2j * np.pi * np.outer(np.arange(-40e-3, 40.1e-3, 2.5e-4), wf.FREQS)).astype(np.complex64)
    P = ((np.abs(((E * s) @ V.conj().T) @ C) ** 2).reshape(len(E), -1, 3) for s in S)
    return np.sqrt([(p[:, :, 0].max(), p.sum(2).max()) for p in P]).T


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'library':
        build(); sys.exit()
    lib = dict(np.load(OUT / 'library.npz')); t = np.load(OUT / 'test_signals.npz')
    if stage == 'effectualness':
        S = t['S'][:2000]; c = Aligned(lib); (e22, ehm), (x22, xhm) = (bank_effectualness(S, b.filters) for b in (c.own, c.bank))
        np.savez(OUT / 'effectualness.npz', weight=t['sigma'][:2000] ** 3, q=t['theta'][:2000, 1] / t['theta'][:2000, 0], eff_dotsearch=lb.effectualness(S, lib['B'], lib['Q'], lib['W']),
                 eff_b22=e22, eff_iashm=ehm, eff_b22_ext=x22, eff_iashm_ext=xhm)
    elif stage in ('noise', 'injections'):
        a, n = int(sys.argv[2]), int(sys.argv[3]); c = Aligned(lib); c.threshold = float(lib['threshold'])
        if stage == 'noise':
            for i in range(a, a + n):
                np.savez(OUT / f'noise_{i:03d}.npz', **{f'{k}_{j}': v[j] for k, v in c.noise_segment(5000 + i).items() for j in (0, 1)}); log('segment', i)
        else:
            inj = sim.Injections(t['S'], t['sigma']); r = [c.injection(inj.data(i)) for i in range(a, a + n)]
            np.savez(OUT / f'injections_{a:04d}.npz', **{k: np.array([x[k] for x in r]) for k in c.SEARCHES}); log(n, 'injections')
    elif stage == 'collect':
        K = search.Comparison.SEARCHES = Aligned.SEARCHES; N = [dict(np.load(f)) for f in sorted(OUT.glob('noise_*.npz'))]; I = [dict(np.load(f)) for f in sorted(OUT.glob('injections_*.npz'))]
        inj = [{k: p[k][i] for k in K} for p in I for i in range(len(p[K[0]]))]; n = len(inj)
        ev = search.collect_events([{k: (z[k + '_0'], z[k + '_1']) for k in K} for z in N], inj, sim.Injections(t['S'], t['sigma']).weight[:n]); ev['q'] = (t['theta'][:, 1] / t['theta'][:, 0])[:n]
        np.savez_compressed(OUT / 'events.npz', **ev)
        for a, b in (('dotsearch', 'iashm'), ('dotsearch', 'b22'), ('iashm', 'b22'), ('dotsearch', 'b22_ext')):
            print(f'VT {a} / {b}: %.3f +- %.3f' % vt.vt_ratio(ev, a, reference=b))
