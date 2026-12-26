"""Fast checks of the method and of the template banks (BBH-7).  Run `python tests/test_quick.py`, or pytest.

They catch wrong conventions (conjugation, normalization, time shifts, order of draws).  They do not test sensitivity: for that,
see notebooks/02_small_search.ipynb and full_runs/.
"""
import functools
import os
import sys
import time
from pathlib import Path
for v in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):       # before importing numpy
    os.environ.setdefault(v, str(min(8, os.cpu_count())))
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from dotsearch import library as lb, search, simulate as sim, statistic as st, vt, waveforms as wf
from dotsearch.region import Region
from dotsearch.template_bank import TemplateBank

CORES = min(8, os.cpu_count()); N = 20


@functools.cache
def setup():
    """Small library, the first N injections of the paper, and the statistics stored for them."""
    region = Region(7); lib = search.build_library(region, 400, 150, 24, 400, n_cores=CORES, log=lambda *a: None)
    _, S, sigma = search.test_signals(region, N, n_cores=CORES)
    return region, lib, S, sim.Injections(S, sigma), vt.load_events(ROOT / 'data' / 'vt_events' / 'bbh7_precessing.npz')


def test_mode_decomposition():
    """Eq. (2): kappa(epsilon) M_theta is the signal, for any orientation."""
    region, lib, *_ = setup(); rng = np.random.default_rng(1); B = lib['B']
    theta = wf.draw_intrinsic(region.masses_cover, 3, rng); epsilon = wf.draw_extrinsic(3, rng)
    M = lb.mode_coefficients(theta, B, region, 24, CORES); S, _ = lb.signals(theta, epsilon, region, CORES)
    for k, m, s in zip(wf.kappa(epsilon), M, S):
        a, b = k @ m, s @ B.conj().T
        assert abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b) > 0.9999


def test_library_arrays():
    """Shapes, orthonormal rows of B and Q_theta, normalized prior."""
    region, lib, *_ = setup(); B, Q, W, w = (lib[k] for k in ('B', 'Q', 'W', 'weights')); J, r, K = Q.shape
    assert B.shape == (region.settings['n_svd'], len(wf.FREQS)) and W.shape == (J, 42, r) and lib['theta'].shape == (J, 8)
    # with only 400 training signals the last basis vectors carry 1e-7 of the power, near single precision: deviations of 1e-2
    # are expected here (2e-4 or less in the full runs)
    assert np.allclose(B @ B.conj().T, np.eye(K), atol=3e-2)
    assert np.allclose(Q @ Q.conj().transpose(0, 2, 1), np.eye(r), atol=1e-3)
    assert np.isclose(w.sum(), 1)


def test_conjugation():
    """Both matched filters agree, and a noiseless signal equal to a library template is recovered with its full SNR."""
    _, lib, _, inj, _ = setup(); B, Q, W = lib['B'], lib['Q'], lib['W']; ds = st.DotSearch(Q, W, lib['weights'])
    near = sim.matched_filter_near(inj.data(0), B); fft = sim.matched_filter(inj.data(0), B, CORES).T
    assert np.allclose(fft[np.arange(-40, 41)], near, atol=1e-2)
    snr = 20.; c = np.einsum('jr,jrk->jk', ds.templates[:, :, 0].conj(), Q)          # basis coefficients: one template per point
    Z = np.concatenate([sim.matched_filter_near(snr * (x @ B).astype(np.complex64), B)[40:41] for x in c])     # at arrival
    assert np.allclose(np.abs((Z * c.conj()).sum(1)), snr, rtol=0.02)
    local, full = ds.local(Z), ds.full(Z)
    assert local.min() > snr ** 2 - 80 and np.all(local <= full + 1e-2) and full.max() < snr ** 2 + 5


def test_statistic():
    """Noise has <|z_k|^2> = 2; the local statistic follows the full one; the energy cut returns -inf below threshold."""
    _, lib, S, inj, _ = setup(); B = lib['B']; ds = st.DotSearch(lib['Q'], lib['W'], lib['weights'])
    Z = sim.matched_filter(sim.noise(1), B, CORES).T
    assert abs((np.abs(Z) ** 2).mean() - 2) < 0.1
    near = np.concatenate([sim.matched_filter_near(inj.data(i), B) for i in range(N)]); full, local = ds.full(near), ds.local(near)
    assert np.all(local <= full + 1e-2)                       # a sum over part of the library
    loud = full > 40
    assert loud.sum() > 10 and np.median((full - local)[loud]) < 1
    x = ds(near, 30.); cut = ds.energy(near) < 30
    assert np.all(np.isneginf(x[cut])) and np.array_equal(x[~cut], ds.local(near[~cut]))


def test_banks_match_the_paper():
    """The two template banks do not depend on the library: they must reproduce the stored statistics of the same injections."""
    region, _, _, inj, stored = setup(); bank = TemplateBank(region)
    for i in range(N):
        for name, x in zip(('b22', 'iashm'), bank.statistics(lambda f: sim.matched_filter_near(inj.data(i), f).T, len(sim.WINDOW))):
            assert np.isclose(x.max(), stored[f'inj_{name}'][i], rtol=2e-3, atol=2e-2), (i, name, x.max(), stored[f'inj_{name}'][i])


def test_vt_ratio():
    """Table I, precessing BBH-7."""
    assert np.isclose(vt.vt_ratio(setup()[4], 'dotsearch')[0], 1.04, atol=0.006)


if __name__ == '__main__':
    t0 = time.time()
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print(f'[{time.time() - t0:4.0f} s] ok  {name}')
