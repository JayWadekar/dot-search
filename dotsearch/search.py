"""The complete comparison for one BBH region: build the library, then run dot-search and the two template-bank searches on
simulated noise and injections.  Used by notebooks/02 (small version) and full_runs/run_bbh_precessing.py (as in the paper).
"""
import numpy as np
from . import library as lb, simulate as sim, statistic as st, waveforms as wf
from .template_bank import TemplateBank


def build_library(region, n_training=8000, n_candidates=None, n_orientations=48, n_population=8000, n_cores=8, log=print):
    """SVD basis, library points and prior weights of a region (Sec. II B).  Returns a dict of arrays."""
    s = region.settings; n_candidates = n_candidates or s['n_candidates']
    rng = np.random.default_rng(12); theta = wf.draw_intrinsic(region.masses_cover, n_training, rng)
    S, _ = lb.signals(theta, wf.draw_extrinsic(n_training, rng), region, n_cores); log(f'{n_training} training signals')
    B, lam = lb.svd_basis(S, s['n_svd'])
    out = dict(B=B, singular_values2=lam / lam.sum())
    if s['n_subspaces'] > 1:
        out['subspaces'] = st.cut_subspaces(S, B, s['n_subspaces'])
    del S; log(f'basis: the {s["n_svd"]} vectors hold {lam[:s["n_svd"]].sum() / lam.sum():.4f} of the power of the training signals')
    theta = wf.draw_intrinsic(region.masses_cover, n_candidates, np.random.default_rng(5))
    M = lb.mode_coefficients(theta, B, region, n_orientations, n_cores); Q, W = lb.compress(M, s['r']); log(f'mode vectors of {n_candidates} candidates')
    points = lb.place(M, Q, W, B); log(f'library: {len(points)} points')
    rng = np.random.default_rng(33); population = wf.draw_intrinsic(region.masses_population_train, n_population, rng)
    S, _ = lb.signals(population, wf.draw_extrinsic(n_population, rng), region, n_cores)
    out.update(theta=theta[points], Q=Q[points], W=W[points], weights=lb.population_weights(Q[points], B, S)); log('prior weights')
    return out


def test_signals(region, n, n_draw=4000, n_cores=8):
    """The first n of the n_draw astrophysical test signals of the paper: theta, signals, optimal SNRs at 1 Mpc."""
    rng = np.random.default_rng(22); theta = wf.draw_intrinsic(region.masses_population_test, n_draw, rng); epsilon = wf.draw_extrinsic(n_draw, rng)
    return theta[:n], *lb.signals(theta[:n], epsilon[:n], region, n_cores)


class Comparison:
    """Runs all searches on the same data.  SEARCHES: names in the event files; `full` is slow and off by default."""
    SEARCHES = ('dotsearch', 'b22', 'iashm')

    def __init__(self, region, library, n_top=8):
        self.B = library['B']; self.search = st.DotSearch(library['Q'], library['W'], library['weights'], subspaces=library.get('subspaces'))
        self.bank = TemplateBank(region); self.n_top = n_top; self.threshold = None

    def set_energy_threshold(self, seeds, p=1e-3):
        """Threshold of the SVD energy cut that a fraction p of noise samples pass (Sec. III A)."""
        self.threshold = float(np.quantile(np.concatenate([self.search.energy(self._filter(sim.noise(s))) for s in seeds]), 1 - p))

    def _filter(self, d):
        return np.ascontiguousarray(sim.matched_filter(d, self.B).T)

    def _penalty(self, name, x):
        T = {'dotsearch': lambda: sim.best_library_templates(x, self.search, self.B), 'b22': lambda: self.bank.best_templates_22(x),
             'iashm': lambda: self.bank.best_templates_hm(x)}[name]()
        return sim.chi2_penalty(x, T)

    def noise_segment(self, seed):
        """Loudest background bins of one 128 s noise segment: {search: (statistic, statistic with the consistency test)}."""
        d = sim.noise(seed); b22, hm = self.bank.statistics(lambda f: sim.matched_filter(d, f), wf.N_SAMPLES); out = {}
        for name, x in zip(self.SEARCHES, (self.search(self._filter(d), self.threshold), b22, hm)):
            top, at = sim.loudest_per_bin(x); k = np.argsort(top)[::-1][:self.n_top]; k = k[np.isfinite(top[k])]
            out[name] = top[k], np.array([top[i] - self._penalty(name, sim.shift(d, at[i] * wf.DT)) for i in k])
        return out

    def injection(self, d, test_above=8.0):
        """{search: (statistic, statistic with the test)} of one injection.  The test is skipped for very weak triggers."""
        near = lambda f: sim.matched_filter_near(d, f).T; b22, hm = self.bank.statistics(near, len(sim.WINDOW)); out = {}
        for name, x in zip(self.SEARCHES, (self.search(near(self.B).T, self.threshold), b22, hm)):
            i = x.argmax(); s = x[i]
            out[name] = s, s - self._penalty(name, sim.shift(d, sim.WINDOW[i])) if s > test_above else s
        return out


def collect_events(noise, injections, weight):
    """Event file (see vt.py) from the outputs of noise_segment and injection."""
    ev = dict(nseg=len(noise), T_seg=wf.N_SAMPLES * wf.DT, weight=weight)
    for name in Comparison.SEARCHES:
        ev[f'noise_{name}'], ev[f'noise_{name}_chi2'] = (np.concatenate([n[name][k] for n in noise]) for k in (0, 1))
        ev[f'noise_{name}_seg'] = np.repeat(np.arange(len(noise)), [len(n[name][0]) for n in noise])
        ev[f'inj_{name}'], ev[f'inj_{name}_chi2'] = np.array([i[name] for i in injections]).T
    return ev
