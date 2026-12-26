"""N23: incremental stochastic placement. Keeps the placed n3 library (pool PSUF, theta) and adds candidates from extra
(targeted) pools (n22) with exactly the n3 coverage rule: a candidate (NREP random-orientation representatives) is placed
if some representative has match < theta to every library point, match = max over shifts (+-3 ms, 0.25 ms) and over
the NE_PL = 256 placement extrinsic draws of the point's rank-r physical directions (pre-selection: zero-shift free
projection > PRE, which can only over-place).
Step 1: coverage of the new representatives by the existing library (blocked GEMM pre-selection, then the n3 test).
Step 2: sequential placement over the new candidates in random order.
Output: results/n23_add_<PSUF>_r<r>_theta<theta>_<TAGX>.npz with, per extra pool file, the indices of placed points.
Usage: FLOW=.. MC0=.. MCW=.. [PREV=n23_out1.npz,..] python n23_place_more.py NP K r theta TAGX pool_file [pool_file ...]"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
fw = nfw.fw
NP, K, r = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); theta = float(sys.argv[4]); TAGX = sys.argv[5]; PFILES = sys.argv[6:]
PRE = float(os.environ.get('PRE', 0.5)); NREP, NE_PL = 8, 256
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
PSUF = f'{nfw.tag()}_P_n{NP}_K{K}_no48'
B = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_P_n8000_k3000.npz')['B'][:K]
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4); NT = len(taus)
S = np.stack([(B * np.exp(2j * np.pi * nfw.F * t)[None]) @ B.conj().T for t in taus]); del B
rng = np.random.default_rng(171)
cpl = pmsl.ext_coeffs(fw.draw_extrinsic(NE_PL, rng))
# existing library
z = np.load(f'{nfw.NPROJ}/cache/pool_{PSUF}.npz')
lib = np.load(f'{nfw.NPROJ}/results/n3_lib_{PSUF}_r{r}_theta{theta}.npy')
Qo, Wo, _ = pmsl.compress(pmsl.modes_from_pool(z['C'][lib], z['iota'], z['phi']), r); del z
for pv in [x for x in os.environ.get('PREV', '').split(',') if x]:     # optional: earlier n23 additions are part of the old library
    A_ = np.load(pv)
    for fi, pf in enumerate(A_['files']):
        zz = np.load(str(pf)); idx = A_[f'pool{fi}']
        for c0 in range(0, len(idx), 3000):
            q_, w_, _ = pmsl.compress(pmsl.modes_from_pool(zz['C'][idx[c0:c0 + 3000]], zz['iota'], zz['phi']), r)
            Qo = np.concatenate([Qo, q_]); Wo = np.concatenate([Wo, w_])
        del zz
log('old library', len(Qo), '(n3', len(lib), ')')
# new candidates
Qn, Wn_, src = [], [], []
for fi, pf in enumerate(PFILES):
    zz = np.load(pf); Q_, W_, _ = pmsl.compress(pmsl.modes_from_pool(zz['C'], zz['iota'], zz['phi']), r)
    Qn.append(Q_); Wn_.append(W_); src += [(fi, k) for k in range(len(Q_))]; del zz
Qn = np.concatenate(Qn); Wn_ = np.concatenate(Wn_); n = len(Qn); src = np.array(src)
log('new candidates', n)
# representatives of the new candidates: NREP random orientations of the full mode content ~ rank-r reconstruction
crep = pmsl.ext_coeffs(fw.draw_extrinsic(n * NREP, rng)).reshape(n, NREP, 42)
V = np.einsum('nei,nir,nrk->nek', crep, Wn_, Qn).reshape(n * NREP, K)
V /= np.linalg.norm(V, axis=1, keepdims=True); V = V.astype(np.complex64)
cov = np.zeros(len(V))

def cover(Qi, Wi, idx):
    """update cov[idx] with the match to the point (Qi, Wi) (n3 cover_update on a given rep subset)."""
    if len(idx) == 0:
        return
    A = np.einsum('tkl,ml->ktm', S, Qi.conj()).reshape(K, -1).astype(np.complex64)
    w = cpl @ Wi; Wn = (w / np.linalg.norm(w, axis=1, keepdims=True)).conj().T.astype(np.complex64)
    for s0 in range(0, len(idx), 4000):
        uu = idx[s0:s0 + 4000]
        Y = (V[uu] @ A).reshape(len(uu), NT, r)
        fr = np.sqrt((np.abs(Y) ** 2).sum(axis=2).max(axis=1))
        need = fr > cov[uu]
        if need.any():
            ph = np.abs(Y[need].reshape(-1, r) @ Wn).reshape(need.sum(), NT, -1).max(axis=(1, 2))
            cov[uu[need]] = np.maximum(cov[uu[need]], ph)

# step 1: existing library
Qo64 = Qo.astype(np.complex64); BL = 128
for b0 in range(0, len(Qo), BL):
    jj = np.arange(b0, min(b0 + BL, len(Qo)))
    F0 = np.sqrt((np.abs((V @ Qo64[jj].reshape(-1, K).conj().T).reshape(len(V), len(jj), r)) ** 2).sum(2))
    for c, j in enumerate(jj):
        cand = np.nonzero((F0[:, c] > PRE) & (cov < theta) & (F0[:, c] > cov))[0]
        cover(Qo[j], Wo[j], cand)
    if b0 % (BL * 10) == 0:
        log(f'step 1: {b0 + len(jj)}/{len(Qo)} points; reps covered {np.mean(cov >= theta):.3f}')
log(f'step 1 done: rep coverage {np.mean(cov >= theta):.3f}; candidates fully covered {np.mean(cov.reshape(n, NREP).min(1) >= theta):.3f}')
# step 2: sequential placement over the new candidates
order = np.random.default_rng(29).permutation(n); new = []; Qn64 = Qn.astype(np.complex64)
for k_, i in enumerate(order):
    if cov[i * NREP:(i + 1) * NREP].min() >= theta:
        continue
    new.append(i)
    unc = np.nonzero(cov < theta)[0]
    f0 = np.sqrt((np.abs(V[unc] @ Qn64[i].conj().T) ** 2).sum(axis=1))
    cover(Qn[i], Wn_[i], unc[f0 > PRE])
    if len(new) % 500 == 0:
        log(f'placed {len(new)} after {k_ + 1} candidates')
new = np.array(new)
out = {f'pool{fi}': np.sort(src[new][src[new][:, 0] == fi, 1]) for fi in range(len(PFILES))}
np.savez(f'{nfw.NPROJ}/results/n23_add_{PSUF}_r{r}_theta{theta}_{TAGX}.npz', files=np.array(PFILES), **out)
log(f'done: added {len(new)} of {n} candidates (acceptance {len(new) / n:.3f}); J = {len(Qo) + len(new)}')
