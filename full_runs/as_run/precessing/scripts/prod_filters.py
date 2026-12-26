"""Production search-grid filters (3 orthonormalized mode filters per calpha template, coarse search grid)
for any sub-bank, and brute-force production effectualness (max over templates and time) on arbitrary
whitened unit-norm signals.."""
import os, sys
import numpy as np
import pfw
fw = pfw.fw


def prod_filters(ib, isb):
    path = f"{pfw.PPROJ}/cache/prodfilt_BBH_{ib}_{isb}.npy"
    if os.path.exists(path):
        return np.load(path)
    bank = fw.load_bank(ib, isb)
    i0, i1 = fw.band(ib)
    old = f"{fw.PROJ}/cache/prodgrid_BBH_{ib}_{isb}.npy"
    grid = np.load(old) if os.path.exists(old) else bank.get_coeff_grid(
        delta_calpha=fw.TBP.delta_calpha[f"BBH_{ib}"], fudge=fw.TBP.fudge[f"BBH_{ib}"])
    P = np.zeros((len(grid), 3, i1 - i0), np.complex64)
    for s in range(0, len(grid), 64):
        wv = bank.gen_wfs_fd_from_calpha(calpha=grid[s:s + 64], fs_out=bank.fs_fft)
        wv = (wv[..., i0:i1] * bank.wt_filter_fd[i0:i1]).astype(np.complex128)
        for j in range(len(wv)):
            Gm = wv[j] @ wv[j].conj().T
            Lc = np.linalg.cholesky(np.linalg.inv(Gm[::-1, ::-1]))[::-1, ::-1]
            P[s + j] = (Lc.conj().T @ wv[j]).astype(np.complex64)
    np.save(path, P)
    return P


def prod_effectualness(W, P, f, half_width=40e-3, step=0.25e-3, nfine=9, chunk=500):
    """W (n, L) unit-norm; P (ntemp, 3, L). Returns (eff_HM, eff_22only, best template) with
    eff_HM = sqrt(max_{template, t} sum_3 |<W(t), P_k>|^2), eff_22 = max |<W(t), P_0>|."""
    nt = len(P); Pf = P.reshape(-1, P.shape[2]).conj().T          # L x 3nt
    grid = np.arange(-half_width, half_width + 1e-12, step)
    n = len(W)
    best = np.zeros(n); best22 = np.zeros(n); bt = np.zeros(n); bj = np.zeros(n, int)
    for s in range(0, n, chunk):
        Ws = W[s:s + chunk]
        for t in grid:
            Y = (Ws * np.exp(2j * np.pi * f * t).astype(np.complex64)) @ Pf
            x = np.abs(Y.reshape(len(Ws), nt, 3)) ** 2
            x6 = x.sum(axis=2); jm = x6.argmax(axis=1); xm = x6[np.arange(len(Ws)), jm]
            u = xm > best[s:s + chunk]
            best[s:s + chunk][u] = xm[u]; bt[s:s + chunk][u] = t; bj[s:s + chunk][u] = jm[u]
            best22[s:s + chunk] = np.maximum(best22[s:s + chunk], x[:, :, 0].max(axis=1))
    # fine time refinement around the best coarse time (all templates)
    for s in range(0, n, chunk):
        Ws = W[s:s + chunk]
        for d in np.linspace(-step, step, nfine):
            ph = np.exp(2j * np.pi * np.outer(bt[s:s + chunk] + d, f)).astype(np.complex64)
            Y = (Ws * ph) @ Pf
            x = np.abs(Y.reshape(len(Ws), nt, 3)) ** 2
            x6 = x.sum(axis=2); jm = x6.argmax(axis=1); xm = x6[np.arange(len(Ws)), jm]
            u = xm > best[s:s + chunk]
            best[s:s + chunk][u] = xm[u]; bj[s:s + chunk][u] = jm[u]
            best22[s:s + chunk] = np.maximum(best22[s:s + chunk], x[:, :, 0].max(axis=1))
    return np.sqrt(best), np.sqrt(best22), bj


if __name__ == '__main__':
    # build filters for the high-mass banks and validate against the aligned phase-1 numbers of BBH_7/0
    for ib, isb in [(6, 0), (6, 1), (6, 2), (7, 0), (7, 1), (8, 0), (8, 1)]:
        P = prod_filters(ib, isb); print(ib, isb, P.shape, flush=True)
    fw._init_worker(7, 0); f = fw._G['f']
    W, sig, rows, ext = fw.cached_signals(7, 0, 'test', 2000, seed=22)
    a = np.load(f'{fw.PROJ}/results/phase1_BBH_7_0.npz')
    ref = a['HM_prod_opt0'][:len(W)] if 'HM_prod_opt0' in a.files else None
    e, e22, _ = prod_effectualness(W[:500], prod_filters(7, 0), f)
    print('brute-force 7/0 on aligned XHM test signals: median', np.median(e), 'q01', np.quantile(e, 0.01))
    if ref is not None:
        print('phase1 HM_prod_opt0 (calc_effectualness): median', np.median(ref[:500]), 'q01', np.quantile(ref[:500], 0.01),
              'corr', np.corrcoef(e, ref[:500])[0, 1], 'mean diff', np.mean(e - ref[:500]))
