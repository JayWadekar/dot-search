"""N4: baseline template count N: stochastic aligned (2,2) bank at minimal match MM (default 0.97) in the patch,
match = max over time (+-3 ms, 0.25 ms) and phase, computed in the Z22 SVD basis (K = KB). Candidates: NPOOL Z22
signals (unit norm; for pure aligned (2,2) the orientation only sets an overall complex factor). Prefilter: only
candidates with |<a,b>| > PRE at zero shift are checked at all shifts (conservative: can only over-place).
Effectualness of the bank on the n1 Z22 test set (2000). Usage: FLOW=.. MCW=.. python n4_bank.py KB [MM] [NPOOL]"""
import os, sys, json, time
import numpy as np
import nfw
fw = nfw.fw
KB = int(sys.argv[1]); MM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.97
NPOOL = int(sys.argv[3]) if len(sys.argv) > 3 else 20000; PRE = float(os.environ.get('PRE', 0.5))
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
B = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_Z22_n8000_k3000.npz')['B'][:KB]
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4)
S = np.stack([(B * np.exp(2j * np.pi * nfw.F * t)[None]) @ B.conj().T for t in taus])     # NT x K x K
Wp, _, _, _ = nfw.cached_signals('pool', NPOOL, 44, 'Z22')
C = Wp @ B.conj().T; del Wp
C /= np.linalg.norm(C, axis=1, keepdims=True)
log('pool coeffs', C.shape)
order = np.random.default_rng(3).permutation(len(C)); cov = np.zeros(len(C)); bank = []
for i in order:
    if cov[i] >= MM:
        continue
    bank.append(i)
    unc = np.nonzero(cov < MM)[0]
    ov0 = np.abs(C[unc] @ C[i].conj())
    u = unc[ov0 > PRE]
    if len(u):
        A = (S @ C[i].conj()).T                                   # K x NT : S_t applied to template i
        m = np.abs(C[u] @ A).max(axis=1)
        cov[u] = np.maximum(cov[u], m)
    if len(bank) % 500 == 0:
        log('placed', len(bank), 'uncovered', int((cov < MM).sum()))
bank = np.array(bank)
H, sh, _, _ = nfw.cached_signals('test', 2000, 22, 'Z22')
Ct = H @ B.conj().T; Ct /= np.linalg.norm(Ct, axis=1, keepdims=True); del H
Ab = C[bank]; best = np.zeros(len(Ct))
for t in range(len(taus)):
    X = np.abs((Ct @ S[t]) @ Ab.conj().T)
    best = np.maximum(best, X.max(axis=1))
w = sh ** 3
res = dict(KB=KB, MM=MM, NPOOL=NPOOL, PRE=PRE, N=int(len(bank)), eff_median=float(np.median(best)),
           eff_q01=float(np.quantile(best, 0.01)), eff_q01w=float(fw.weighted_quantile(best, 0.01, w)),
           frac_below_MM=float(np.mean(best < MM)))
log(res)
np.save(f'{nfw.NPROJ}/results/n4_bank_{nfw.tag()}_MM{MM}.npy', bank)
json.dump(res, open(f'{nfw.NPROJ}/results/n4_bank_{nfw.tag()}_MM{MM}.json', 'w'), indent=1)
