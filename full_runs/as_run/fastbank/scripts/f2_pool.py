"""F2: precessing candidate pool (same draws, orientations and file format as precessing/scripts/p2_build_pool.py), with XPHM evaluated only at
interpolation nodes. python f2_pool.py IB NP K NB NN  (env NCORES)"""
import os, sys, time
for v in ('OMP', 'OPENBLAS', 'MKL'): os.environ[f'{v}_NUM_THREADS'] = '1'
P = '@RUNS@'; sys.path.insert(0, f'{P}/precessing/scripts')
import numpy as np, scipy.linalg as sl, multiprocessing as mp, pfw
ib, NP, K, NB, NN = map(int, sys.argv[1:6]); NO = 48; k = np.arange(NO) + .5
IOTA = np.arccos(1 - 2 * k / NO); PHI = (np.pi * (1 + 5 ** .5) * k) % (2 * np.pi); fw = pfw.fw
def one(r):
    lal, ls, G = pfw._G['lal'], pfw._G['ls'], pfw._G; d = dict(pfw.tbb.DEFAULT_PAR_DIC); d.update(m1=r[0], m2=r[1], s1z=r[4], s2z=r[7], iota=1.0)
    fs = lal.CreateREAL8Sequence(len(FN)); fs.data = FN; w = WN * np.exp(-1j * fw.linear_free_slope(G['bank'], d) * FN); H = np.zeros((2 * NO, len(FN)), complex)
    for o in range(NO):
        p = lal.CreateDict(); ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(p, pfw.PREC_VERSION)
        a, b = ls.SimInspiralChooseFDWaveformSequence(PHI[o], r[0] * lal.MSUN_SI, r[1] * lal.MSUN_SI, *map(float, r[2:8]), pfw.F_REF, 1e6 * lal.PC_SI, IOTA[o], p, G['apx'], fs)
        H[2 * o], H[2 * o + 1] = a.data.data * w, b.data.data * w
    return (H @ PI.T).astype(np.complex64)
if __name__ == '__main__':
    t0 = time.time(); B = np.load(f'{P}/precessing/cache/basis_BBH_{ib}_P_n8000_s12_k800.npz')['B'][:NB].astype(complex); pfw.init_worker(ib); f, wt = pfw._G['f'], pfw._G['wt']
    piv = sl.qr(B, mode='r', pivoting=True)[1][:NB]; nd = np.unique(np.r_[piv, np.interp(np.linspace(0, 1, NN - NB), np.linspace(0, 1, NB), np.sort(piv)).round().astype(int)])
    PI = np.linalg.pinv(B[:, nd].T)[:K]; FN, WN = f[nd].copy(), wt[nd].copy(); del B; rows, _ = pfw.draw_params(ib, 'train', NP, 5, True); t1 = time.time(); print('setup', round(t1 - t0), 's; nodes', len(nd), flush=True)
    nc = int(os.environ.get('NCORES', 34))
    with mp.get_context('fork').Pool(nc, initializer=pfw.init_worker, initargs=(ib,)) as p: C = np.stack(p.map(one, list(rows), chunksize=20))
    print('waveforms', round(time.time() - t1), 's wall on', nc, 'workers', flush=True)
    np.savez(f'{P}/fastbank/cache/pool_BBH_{ib}_P_n{NP}_K{K}_no48.npz', C=C, rows=rows, iota=IOTA, phi=PHI)
    ref = f'{P}/precessing/cache/pool_BBH_{ib}_P_n{NP}_K{K}_no48.npz'
    if os.path.exists(ref):
        z = np.load(ref); R = z['C']; print('rows equal', np.array_equal(z['rows'], rows)); nR = np.linalg.norm(R, axis=2); m = 1 - np.abs((R.conj() * C).sum(2)) / nR / np.linalg.norm(C, axis=2)
        e = (np.abs(R - C) ** 2).sum((1, 2)) / (np.abs(R) ** 2).sum((1, 2)); print('vs full-grid pool: rel. error^2 per candidate q50/99/99.9/max', np.quantile(e, [.5, .99, .999, 1]), 'mismatch max per orientation (norm > 5% of max)', np.quantile(m[nR > .05 * nR.max(1)[:, None]], [.5, .99, .9999, 1]), flush=True)
