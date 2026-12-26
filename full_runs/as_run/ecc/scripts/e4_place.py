"""E4: greedy placement of the eccentric (or quasi-circular) mode-subspace library with physical coverage
  match(v, j) = max_t max_(e, ell_n) |<S_t v, s_j,e,n>| / ||s_j,e,n||,   s_j,e,n = c(e) M_j(ell_n)
(the mean anomaly is a per-point draw on the N_ELL grid, like orientation), and its effectualness on held-out test
signals (exact waveforms, continuous ell):
  phys : same with NE_EV draws of (orientation, ell_n)      free : max_t ||Q_j S_t c||  (upper bound)
Usage: POP=1 e4_place.py POOLFILE KIND_TEST K r theta[,theta2]   (POOLFILE relative to ecc/cache)"""
import os, sys, json, time
import numpy as np
import esw
fw = esw.fw; pmsl = esw.pmsl
PF, TK, K, r = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
THETAS = [float(x) for x in sys.argv[5].split(',')]
NREP, NE_PL, NE_EV = 8, 256, 2048
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)


def load_lib_pool(pf, K, r):
    z = np.load(f'{esw.EPROJ}/cache/{pf}')
    C = z['C'][..., :K].astype(np.complex128)                     # n x NELL x 42 x K
    n, nl = C.shape[:2]
    Q, W, resid = pmsl.compress(C.reshape(n, nl * 42, K), r)
    return C, Q, W.reshape(n, nl, 42, r), resid, z


def draws(n, rng, nl):
    return pmsl.ext_coeffs(fw.draw_extrinsic(n, rng)), rng.integers(0, nl, n)


if __name__ == '__main__':
    C, Q, W, resid, z = load_lib_pool(PF, K, r); n, NL = C.shape[:2]
    bkind = PF.split('_b')[1].split('_')[0]
    log('pool', PF, n, 'NELL', NL, 'per-point resid at r: median', np.median(resid), 'q99', np.quantile(resid, 0.99))
    B, _ = esw.cached_basis(esw.IB, 8000, 12, 400, bkind); BK = B[:K]
    esw.init_worker(esw.IB); f = esw._G['f']
    taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus)
    S = np.stack([(BK * np.exp(2j * np.pi * f * t)[None]) @ BK.conj().T for t in taus])
    rng = np.random.default_rng(17)
    cpl, npl = draws(NE_PL, rng, NL); cev, nev = draws(NE_EV, rng, NL)
    crep, nrep = draws(n * NREP, rng, NL)
    V = np.einsum('ma,mak->mk', crep, C[np.repeat(np.arange(n), NREP), nrep])
    V /= np.linalg.norm(V, axis=1, keepdims=True)

    def wnorm(j, c, nn):
        w = np.einsum('ea,ear->er', c, W[j][nn])
        return (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T

    def cover_update(i, cov, theta):
        unc = np.nonzero(cov < theta)[0]
        if len(unc) == 0:
            return
        A = np.einsum('tkl,ml->ktm', S, Q[i].conj()).reshape(K, -1)
        Wn = wnorm(i, cpl, npl)
        for s0 in range(0, len(unc), 4000):
            u = unc[s0:s0 + 4000]
            Y = (V[u] @ A).reshape(len(u), NT, r)
            fr = np.sqrt((np.abs(Y) ** 2).sum(axis=2).max(axis=1))
            need = fr > cov[u]
            if need.any():
                Yn = Y[need].reshape(-1, r)
                ph = np.abs(Yn @ Wn).reshape(need.sum(), NT, -1).max(axis=(1, 2))
                cov[u[need]] = np.maximum(cov[u[need]], ph)

    esw.pfw.POP = True
    H, sh, rh, eh = esw.cached_signals(esw.IB, 'test', 2000, 22, TK)
    TW = float(os.environ.get('TWIN', 5e-3)); taus_t = np.arange(-TW, TW + 1e-9, 2.5e-4)
    Cs = np.stack([c for _, c in fw.shifted_coeffs(H, BK, f, taus_t)]).astype(np.complex128)
    w3 = sh ** 3

    def effectualness(lib, chunk=100):
        free, phys = np.zeros(len(H)), np.zeros(len(H))
        Wn = np.stack([wnorm(j, cev, nev) for j in lib])
        for c0 in range(0, len(H), chunk):
            sl = slice(c0, min(c0 + chunk, len(H)))
            free[sl], phys[sl] = _eff_chunk(lib, Cs[:, sl], Wn)
        return free, phys

    def _eff_chunk(lib, Cs, Wn):
        nl = len(lib)
        Yall = np.einsum('tnk,jrk->ntjr', Cs, Q[lib].conj())
        free2 = (np.abs(Yall) ** 2).sum(axis=3)
        free = np.sqrt(free2.max(axis=(1, 2)))
        phys = np.zeros(Cs.shape[1])
        for i in range(Cs.shape[1]):
            fl = free2[i].ravel(); order = np.argsort(-fl)
            best = 0.
            for o in order:
                if fl[o] <= best ** 2:
                    break
                t, jj = divmod(o, nl)
                best = max(best, np.abs(Yall[i, t, jj] @ Wn[jj]).max())
            phys[i] = best
        return free, phys

    def summ(e, m=None):
        m = np.ones(len(e), bool) if m is None else m
        if m.sum() == 0:
            return dict(n=0, median=np.nan, q01=np.nan, mean3=np.nan)
        e, w = e[m], w3[m]
        return dict(n=int(m.sum()), median=float(np.median(e)), q01=float(np.quantile(e, 0.01)),
                    q01_w=float(fw.weighted_quantile(e, 0.01, w)), q10=float(np.quantile(e, 0.10)),
                    mean3=float(np.sum(w * e ** 3) / np.sum(w)), frac95=float(np.mean(e >= 0.95)))

    EB = [0, .1, .2, .3, .41]
    tag = os.path.basename(PF).replace('.npz', '')
    res = {'pool': PF, 'test': TK, 'K': K, 'r': r, 'n_pool': n}
    order = np.random.default_rng(23).permutation(n)
    for theta in THETAS:
        cov = np.zeros(len(V)); lib = []
        for i in order:
            if cov[i * NREP:(i + 1) * NREP].min() >= theta:
                continue
            lib.append(i); cover_update(i, cov, theta)
        lib = np.array(lib)
        log(f'theta={theta}: n_lib={len(lib)}; evaluating')
        fr, ph = effectualness(lib)
        R = dict(n_lib=int(len(lib)), free=summ(fr), phys=summ(ph),
                 phys_ebins={f'{EB[i]}-{EB[i+1]}': summ(ph, (rh[:, 4] >= EB[i]) & (rh[:, 4] < EB[i + 1])) for i in range(len(EB) - 1)})
        res[f'theta{theta}'] = R
        np.save(f'{esw.EPROJ}/results/e4_lib_{tag}_K{K}_r{r}_theta{theta}.npy', lib)
        np.savez(f'{esw.EPROJ}/results/e4_eff_{tag}_{TK}_K{K}_r{r}_theta{theta}.npz', free=fr, phys=ph, e=rh[:, 4])
        log(f'theta={theta}: n_lib={len(lib)}  phys med {R["phys"]["median"]:.3f} q01 {R["phys"]["q01"]:.3f} q01w {R["phys"]["q01_w"]:.3f} '
            f'<eff^3>w {R["phys"]["mean3"]:.3f} | free med {R["free"]["median"]:.3f} q01 {R["free"]["q01"]:.3f}')
        for kb, v in R['phys_ebins'].items():
            log(f'   e in {kb}: n {v["n"]} phys med {v["median"]:.3f} q01 {v["q01"]:.3f} <eff^3>w {v["mean3"]:.3f}')
        json.dump(res, open(f'{esw.EPROJ}/results/e4_place_{tag}_{TK}_K{K}_r{r}.json', 'w'), indent=1)
    log('done')
