"""N22 (targeted copy of n2_pool): candidate pool restricted to a region of the prior by rejection sampling
(env REGION: python expression in q, a1 (|chi1|), chip, c1z; default the hard corner q < 0.08 and |chi1| > 0.4),
from prior draws with seed PSEED (use seeds not used by other pools/test sets). Original doc:
N2: candidate pool for the NSBH mode-subspace library: per intrinsic draw, whitened h+, hx at NO fixed orientations
(golden-angle spiral), projected on the first K vectors of the kind's n1 basis.
Usage: FLOW=.. MCW=.. python n2_pool.py KIND NP K [NO]"""
import os, sys, time
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'   # forked workers must not each start a BLAS thread pool (per-user thread limit 4096 on the legacy hosts)
import numpy as np
import multiprocessing as mp
import nfw
KIND, NP, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); NO = int(sys.argv[4]) if len(sys.argv) > 4 else 48
BK = None
k = np.arange(NO) + 0.5
IOTA = np.arccos(1 - 2 * k / NO); PHI = (np.pi * (1 + 5 ** 0.5) * k) % (2 * np.pi)


def one(row):
    out = np.zeros((2 * NO, K), np.complex64)
    for o in range(NO):
        hp, hc = nfw.polarizations(row, IOTA[o], PHI[o], KIND)
        out[2 * o] = hp.astype(np.complex64) @ BKH
        out[2 * o + 1] = hc.astype(np.complex64) @ BKH
    return out


if __name__ == '__main__':
    t0 = time.time()
    BKH = np.ascontiguousarray(np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_{KIND}_n8000_k3000.npz')['B'][:K].conj().T)
    PSEED = int(os.environ.get('PSEED', 5))
    REGION = os.environ.get('REGION', '(q < 0.08) & (a1 > 0.4)')
    big, _ = nfw.draw_params(NP * 40, PSEED, KIND)
    q = big[:, 1] / big[:, 0]; a1 = np.linalg.norm(big[:, 2:5], axis=1); chip = np.hypot(big[:, 2], big[:, 3]); c1z = big[:, 4]
    keep = np.nonzero(eval(REGION))[0]; assert len(keep) >= NP, (len(keep), NP)
    rows = big[keep[:NP]]; print('region', REGION, 'acceptance', len(keep) / len(big), flush=True)
    with mp.get_context('fork').Pool(int(os.environ.get('NCORES', 48)), initializer=nfw.init_worker) as p:
        C = np.stack(p.map(one, list(rows), chunksize=2))
    np.savez(f'{nfw.NPROJ}/cache/pool_{nfw.tag()}_{KIND}_n{NP}_K{K}_no{NO}_tgt_s{PSEED}.npz', C=C, rows=rows, iota=IOTA, phi=PHI)
    print('done', C.shape, f'{time.time()-t0:.0f}s', flush=True)
