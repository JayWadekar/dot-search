"""Coincident (2,2)-only search in two detectors with the BBH-2 templates only.  Same noise, slides and injections as precessing/scripts/t1_twodet.py.  two.py noise | inj [all: check with all sub-banks]"""
import sys, time, os; D = '@RUNS@/'; sys.path.insert(0, D + '../..')
import numpy as np, numba, lal, glob
from scipy.ndimage import maximum_filter1d
from multiprocessing import Pool
from dotsearch import search, simulate as sim, waveforms as wf
from dotsearch.region import Region
T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:5.0f}]', *a, flush=True); O = D + 'ownbank/out/'; reg = Region(2); b = search.TemplateBank(reg, neighbours=True); m = b.sub_bank <= (9 if 'all' in sys.argv else 2); F = b.filters[m, 0]; LP = 2 * b.log_prior[m].astype(np.float32); NT = len(F); del b; WIN, NSL = 22, 16; N = wf.N_SAMPLES; log(NT)
@numba.njit(parallel=True, cache=True)
def comb(Hs, MLs, lp, best):
    nH, c, n = Hs.shape
    for p in numba.prange(best.shape[0] * nH):
        k = p // nH; i = p % nH; l = (i + k) % nH
        for j in range(c):
            for t in range(n):
                v = Hs[i, j, t] + lp[j] + MLs[l, j, t]
                if v > best[k, i, t]: best[k, i, t] = v
if sys.argv[1] == 'noise':
    X = [sim.noise(5000 + i) for i in range(96)]; best = np.full((NSL, 48, N), -np.inf, np.float32); W = int(os.environ['OMP_NUM_THREADS'])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(W) as ex:
        for c0 in range(0, NT, 32):
            f = F[c0:c0 + 32]; s = np.empty((96, len(f), N), np.float32)
            def g(i): s[i] = np.abs(sim.matched_filter(X[i], f, 1)) ** 2; return None if i < 48 else s.__setitem__(i, maximum_filter1d(s[i], 45, axis=1, mode='wrap'))
            list(ex.map(g, range(96))); comb(s[:48], s[48:], LP[c0:c0 + len(f)], best)
            if c0 % 256 == 0: log(c0)
    np.savez(O + 'two_noise.npz', V=best.reshape(NSL, 48, -1, 256).max(3)); log('done')
else:
    th, rng = None, np.random.default_rng(22); th = wf.draw_intrinsic(reg.masses_population_test, 4000, rng); ep = wf.draw_extrinsic(4000, rng); r = np.random.default_rng(7); u = r.uniform(size=4000); RHO = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); TAU = r.uniform(0, wf.DT, 4000)
    lam, U = np.linalg.eigh((F @ F.conj().T).astype(np.complex128)); k = lam > 1e-7 * lam[-1]; V = ((U[:, k] / np.sqrt(lam[k])).conj().T).astype(np.complex64) @ F; C = (F @ V.conj().T).astype(np.complex64); log('basis', k.sum())
    DH, DL = lal.cached_detector_by_prefix['H1'], lal.cached_detector_by_prefix['L1']; GPS = 1e9; G = lal.GreenwichMeanSiderealTime(GPS) % (2 * np.pi); f = wf.FREQS; tL = np.arange(-62, 63) * wf.DT; E = np.exp(2j * np.pi * np.outer(tL, f)).astype(np.complex64)
    def noise(s): q = np.random.default_rng(s); return q.standard_normal(len(f)) + 1j * q.standard_normal(len(f))
    def one(i):
        r = np.random.default_rng(3 * 10 ** 6 + i); ra = r.uniform(0, 2 * np.pi, 1)[0]; dec = np.arcsin(r.uniform(-1, 1, 1))[0]; psi = r.uniform(0, np.pi, 1)[0]
        FH, FL = (lal.ComputeDetAMResponse(x.response, ra, dec, psi, G) for x in (DH, DL)); dt = lal.TimeDelayFromEarthCenter(DL.location, ra, dec, GPS) - lal.TimeDelayFromEarthCenter(DH.location, ra, dec, GPS)
        hp, hc = wf.polarizations(th[i], ep[i, 0], ep[i, 1], wf.arrival_time(th[i, 0], th[i, 1], th[i, 4], th[i, 7], reg)); hH = FH[0] * hp + FH[1] * hc; hL = (FL[0] * hp + FL[1] * hc) * np.exp(-2j * np.pi * f * dt); a = RHO[i] / np.sqrt((np.abs(hH) ** 2).sum() + (np.abs(hL) ** 2).sum()) * np.exp(-2j * np.pi * f * TAU[i])
        R = [np.abs(((e * (a * h + noise(s)).astype(np.complex64)) @ V.conj().T) @ C.conj().T) ** 2 for h, s, e in ((hH, 10 ** 6 + i, E[WIN:-WIN]), (hL, 2 * 10 ** 6 + i, E))]
        return (R[0] + LP + maximum_filter1d(R[1], 45, axis=0)[WIN:-WIN]).max()
    n = 40 if 'all' in sys.argv else 4000
    with Pool(int(os.environ['NP'])) as p: v = np.array(p.map(one, range(n), chunksize=8))
    if 'all' in sys.argv:
        q = [np.load(x) for x in glob.glob(D + 'precessing/results/t1_twodet_BBH2/inj_[0-9]*.npz')]; ix = np.concatenate([x['idx'] for x in q]); s = np.concatenate([x['b22n'] for x in q])[np.argsort(ix)][:n]; log('max diff to stored', np.abs(s - v).max())
    else: np.save(O + 'two_inj.npy', v); log('done')
