"""N2: candidate pool for the NSBH mode-subspace library: per intrinsic draw, whitened h+, hx at NO fixed orientations
(golden-angle spiral), projected on the first K vectors of the kind's n1 basis.
Usage: FLOW=.. MCW=.. python n2_pool.py KIND NP K [NO]"""
import os, sys, time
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
    rows, _ = nfw.draw_params(NP, PSEED, KIND)
    with mp.get_context('fork').Pool(int(os.environ.get('NCORES', 48)), initializer=nfw.init_worker) as p:
        C = np.stack(p.map(one, list(rows), chunksize=2))
    np.savez(f'{nfw.NPROJ}/cache/pool_{nfw.tag()}_{KIND}_n{NP}_K{K}_no{NO}{"" if PSEED == 5 else f"_s{PSEED}"}.npz', C=C, rows=rows, iota=IOTA, phi=PHI)
    print('done', C.shape, f'{time.time()-t0:.0f}s', flush=True)
