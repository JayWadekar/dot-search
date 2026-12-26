"""N27: two-level (coarse-to-fine) locator prototype for the mode-subspace library. The J rank-r points are clustered
into G cells (subspace k-means: centres = rank-RC dominant subspace of the members' Q; a point goes to the cell that
captures most of its subspace energy). Coarse stage: per injection and time shift, energy of the whitened data in each
cell subspace (G RC dot products per sample instead of J r). Fine stage: the n24 free / physical fit restricted to the
points of the top-T cells. Compared with the full search (n24 npz of the same library) on the first NINJ injections.
Locating cost per sample ~ G RC + T (J/G) r dot products (vs J r).
Usage: FLOW=.. MC0=.. MCW=.. THETA=.. [ADD=..] GS=500,1000,2000 RCS=16,32 TS=4,16,64 python n27_hier.py NP K r NINJ TAG"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
NP, K, R, NINJ = (int(a) for a in sys.argv[1:5]); TAG = sys.argv[5]; THETA = os.environ.get('THETA', '0.95')
ADD = os.environ.get('ADD', ''); REF = os.environ.get('REF', TAG)
GS = [int(x) for x in os.environ.get('GS', '500,1000,2000').split(',')]
RCS = [int(x) for x in os.environ.get('RCS', '16,32').split(',')]
TS = [int(x) for x in os.environ.get('TS', '4,16,64').split(',')]
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
PSUF = f'{nfw.tag()}_P_n{NP}_K{K}_no48'; Mw = 40
H, sh, rows, _ = nfw.cached_signals('test', 2000, 22, 'P')
if NINJ > 2000:
    H2, sh2, _, _ = nfw.cached_signals('test', 2000, 23, 'P'); H = np.concatenate([H, H2]); sh = np.concatenate([sh, sh2]); del H2
rng = np.random.default_rng(7); n = 4000
u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, nfw.DT, n)   # as n24
sel = np.arange(NINJ); w = sh[sel] ** 3 * rho[sel] ** -2
tm = np.arange(-Mw, Mw + 1) * nfw.DT; E = np.exp(2j * np.pi * np.outer(tm, nfw.F)).astype(np.complex64); nt = len(tm)
BK = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_P_n8000_k3000.npz')['B'][:K]; BH = np.ascontiguousarray(BK.conj().T.astype(np.complex64))
Zall = np.zeros((NINJ, nt, K), np.complex64)
for a, i in enumerate(sel):
    Zall[a] = (E * (H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i])).astype(np.complex64)[None]) @ BH
del H

def qw(C, iota, phi, idx, ch=3000):
    """chunked pmsl.compress(modes_from_pool(C[idx])) (bounded memory on overcommit-2 hosts)"""
    qs, ws = [], []
    for c0 in range(0, len(idx), ch):
        q_, w_, _ = pmsl.compress(pmsl.modes_from_pool(C[idx[c0:c0 + ch]], iota, phi), R); qs.append(q_.astype(np.complex64)); ws.append(w_)
    return np.concatenate(qs), np.concatenate(ws)


z = np.load(f'{nfw.NPROJ}/cache/pool_{PSUF}.npz')
lib = np.load(f'{nfw.NPROJ}/results/n3_lib_{PSUF}_r{R}_theta{THETA}.npy')
Q, W = qw(z['C'], z['iota'], z['phi'], lib); del z
if ADD:
    A = np.load(ADD)
    for fi, pf in enumerate(A['files']):
        idx = A[f'pool{fi}']
        if len(idx):
            zz = np.load(str(pf)); Q_, W_ = qw(zz['C'], zz['iota'], zz['phi'], idx)
            Q = np.concatenate([Q, Q_]); W = np.concatenate([W, W_]); del zz
J = len(Q); log('library', J)
Q64 = Q.astype(np.complex64); QF = Q64.reshape(J * R, K)
QH = np.ascontiguousarray(QF.conj().T)
CE2 = pmsl.ext_coeffs(fw.draw_extrinsic(2048, np.random.default_rng(98)))
ref = np.load(f'{nfw.NPROJ}/results/n24_ff_{nfw.tag()}_{REF}.npz'); ff_full = ref['ff2'][:NINJ]; ffree_full = ref['ffree'][:NINJ]


def phys(Y, tt, jj, Wl):
    """jj index the columns of Y; Wl = W of those columns' library points"""
    uj = np.unique(jj); best = 0.; CH = int(max(128, min(4096, 2e6 / len(uj))))
    for c0 in range(0, len(CE2), CH):
        w2 = np.einsum('ei,jir->jre', CE2[c0:c0 + CH], Wl[uj]); w2 = w2.conj() / np.sqrt((np.abs(w2) ** 2).sum(1))[:, None]
        best = max(best, float(np.abs(np.einsum('nr,nre->ne', Y[tt, jj], w2[np.searchsorted(uj, jj)])).max()))
    return best


def cluster(G, RC, iters=3):
    rg = np.random.default_rng(G)
    lab = rg.integers(0, G, J)                       # random start, then subspace k-means
    cen = rg.choice(J, G, replace=False); lab[cen] = np.arange(G)
    for it in range(iters + 1):
        P = np.zeros((G, RC, K), np.complex64)
        for g in range(G):
            m = np.nonzero(lab == g)[0]
            if len(m) == 0:
                m = rg.integers(0, J, 1)
            X = QF.reshape(J, R, K)[m].reshape(-1, K)
            if len(X) > 4 * RC * 8:
                X = X[rg.choice(len(X), 4 * RC * 8, replace=False)]
            _, s, vh = np.linalg.svd(X, full_matrices=False); k = min(RC, len(vh)); P[g, :k] = vh[:k]
        if it == iters:
            break
        PH = np.ascontiguousarray(P.reshape(G * RC, K).conj().T)
        en = np.zeros((J, G), np.float32)
        for j0 in range(0, J, 256):
            Xb = QF[j0 * R:(j0 + 256) * R] @ PH
            en[j0:j0 + 256] = (np.abs(Xb.reshape(-1, R, G, RC)) ** 2).sum(axis=(1, 3))
        lab = en.argmax(1); capt = float(np.median(en.max(1) / R))
        log(f'  G {G} RC {RC} iter {it}: median captured energy {capt:.3f}, cells empty {G - len(np.unique(lab))}')
    return lab, P, capt


def wq(x, ww, q=0.01):
    o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(c, q)])


out = dict(tag=nfw.tag(), TAG=TAG, J=J, r=R, ninj=NINJ, full=dict(q01=wq(ff_full, w), ff3=float((w * ff_full ** 3).sum() / w.sum())),
           runs=[])
log('full: q01', out['full']['q01'], 'ff3', out['full']['ff3'])
for a in range(5):                                   # sanity: the fine stage on all points reproduces n24
    Y = (Zall[a] @ QH).reshape(nt, J, R); fr = np.sqrt((np.abs(Y) ** 2).sum(2)); tt, jj = np.nonzero(fr > 0.9 * fr.max())
    log('check', a, round(phys(Y, tt, jj, W), 4), round(float(ff_full[a]), 4))
for G in GS:
    for RC in RCS:
        lab, P, capt = cluster(G, RC)
        PH = np.ascontiguousarray(P.reshape(G * RC, K).conj().T)
        mem = [np.nonzero(lab == g)[0] for g in range(G)]
        res = {T: np.zeros(NINJ) for T in TS}; nfine = {T: np.zeros(NINJ) for T in TS}
        for a in range(NINJ):
            Ec = (np.abs((Zall[a] @ PH).reshape(nt, G, RC)) ** 2).sum(2).max(0)    # coarse energy per cell
            order = np.argsort(-Ec)
            for T in TS:
                jsel = np.concatenate([mem[g] for g in order[:T]]); nfine[T][a] = len(jsel)
                cols = (jsel[:, None] * R + np.arange(R)[None]).ravel()
                Y = (Zall[a] @ QH[:, cols]).reshape(nt, len(jsel), R); fr = np.sqrt((np.abs(Y) ** 2).sum(2))
                tt, jj = np.nonzero(fr > 0.9 * fr.max())
                res[T][a] = phys(Y, tt, jj, W[jsel])
        for T in TS:
            f = np.minimum(res[T], ff_full)
            cost = (G * RC + nfine[T].mean() * R) / (J * R)
            o = dict(G=G, RC=RC, T=T, capt=capt, q01=wq(f, w), ff3=float((w * f ** 3).sum() / w.sum()),
                     frac_loss_gt_0p01=float(np.mean(f < ff_full - 0.01)), mean_fine_points=float(nfine[T].mean()),
                     locate_cost_rel=float(cost))
            out['runs'].append(o)
            log(f'G {G} RC {RC} T {T}: q01 {o["q01"]:.3f} (full {out["full"]["q01"]:.3f}) ff3 {o["ff3"]:.4f} '
                f'loss>0.01 {o["frac_loss_gt_0p01"]:.3f} fine pts {o["mean_fine_points"]:.0f} locate cost x{cost:.3f}')
        json.dump(out, open(f'{nfw.NPROJ}/results/n27_hier_{nfw.tag()}_{TAG}.json', 'w'), indent=1)
