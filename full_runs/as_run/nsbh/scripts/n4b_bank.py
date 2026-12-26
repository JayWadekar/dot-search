"""N4b: aligned (2,2) stochastic bank with a large candidate pool, keeping only Z22-basis coefficients in memory
(same placement rule as n4_bank.py: match = max over time +-3 ms (0.25 ms) and phase in the Z22 basis K = KB,
prefilter |<a,b>| > PRE at zero shift, MM 0.97). Needed where the 60k-signal n4 pool does not converge (high mass).
 gen SEED N   : N Z22 pool draws (draw_params(N, SEED)), unit-norm whitened waveforms projected on the basis in chunks;
                saves cache/n4b_coef_<tag>_KB<KB>_s<SEED>_n<N>.npz (C, rows, ext). Nothing else is stored.
 place SEEDS  : greedy placement over all chunks (comma list of SEED:N); effectualness on the n1 Z22 test set;
                then regenerates the bank waveforms -> cache/sig_<tag>_Z22_bank_MM<MM>.npz (W, sigma, rows, ext) and
                results/n4_bank_<tag>_MM<MM>.npy = arange(N_bank) (rows of that file) + .json. nfw.a22_bank() reads it.
Usage: FLOW=.. MC0=.. python n4b_bank.py KB gen SEED N | KB place S1:N1,S2:N2,..."""
import os, sys, json, time
import numpy as np
import multiprocessing as mp
import nfw
fw = nfw.fw
KB, MODE = int(sys.argv[1]), sys.argv[2]; MM = float(os.environ.get('MM', 0.97)); PRE = float(os.environ.get('PRE', 0.5))
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
B = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_Z22_n8000_k3000.npz')['B'][:KB]
def draw(n, seed):
    rows, rng = nfw.draw_params(n, seed, 'Z22'); ext = fw.draw_extrinsic(n, rng); return rows, ext
def waves(rows, ext, ncores):
    with mp.get_context('fork').Pool(ncores, initializer=nfw.init_worker) as pl:
        out = pl.map(nfw._sig_one, [(r, e, 'Z22') for r, e in zip(rows, ext)], chunksize=4)
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])
NC = int(os.environ.get('NCORES', 48))
if MODE == 'gen':
    SEED, N = int(sys.argv[3]), int(sys.argv[4])
    rows, ext = draw(N, SEED); BH = np.ascontiguousarray(B.conj().T); C = np.empty((N, KB), np.complex64)
    for c0 in range(0, N, 5000):
        W, _ = waves(rows[c0:c0 + 5000], ext[c0:c0 + 5000], NC); C[c0:c0 + 5000] = W @ BH; del W
        log('gen', c0 + 5000)
    np.savez(f'{nfw.NPROJ}/cache/n4b_coef_{nfw.tag()}_KB{KB}_s{SEED}_n{N}.npz', C=C, rows=rows, ext=ext)
    sys.exit(0)
# ---- place
spec = [tuple(int(x) for x in s.split(':')) for s in sys.argv[3].split(',')]
Cs, src = [], []
for SEED, N in spec:
    z = np.load(f'{nfw.NPROJ}/cache/n4b_coef_{nfw.tag()}_KB{KB}_s{SEED}_n{N}.npz'); Cs.append(z['C'])
    src += [(SEED, N, i) for i in range(N)]
C = np.concatenate(Cs); del Cs; C /= np.linalg.norm(C, axis=1, keepdims=True); log('pool coeffs', C.shape)
taus = np.arange(-3e-3, 3e-3 + 1e-9, 2.5e-4)
S = np.stack([(B * np.exp(2j * np.pi * nfw.F * t)[None]) @ B.conj().T for t in taus]).astype(np.complex64)
order = np.random.default_rng(3).permutation(len(C)); cov = np.zeros(len(C), np.float32); bank = []
for i in order:
    if cov[i] >= MM:
        continue
    bank.append(i)
    unc = np.nonzero(cov < MM)[0]
    u = unc[np.abs(C[unc] @ C[i].conj()) > PRE]
    if len(u):
        A = (S @ C[i].conj()).T
        cov[u] = np.maximum(cov[u], np.abs(C[u] @ A).max(axis=1))
    if len(bank) % 1000 == 0:
        log('placed', len(bank), 'uncovered', int((cov < MM).sum()))
bank = np.array(bank)
H, sh, _, _ = nfw.cached_signals('test', 2000, 22, 'Z22')
Ct = H @ B.conj().T; Ct /= np.linalg.norm(Ct, axis=1, keepdims=True); del H
Ab = C[bank]; best = np.zeros(len(Ct))
for t in range(len(taus)):
    best = np.maximum(best, np.abs((Ct @ S[t]) @ Ab.conj().T).max(axis=1))
res = dict(KB=KB, MM=MM, pool=spec, PRE=PRE, N=int(len(bank)), eff_median=float(np.median(best)),
           eff_q01=float(np.quantile(best, 0.01)), eff_q01w=float(fw.weighted_quantile(best, 0.01, sh ** 3)),
           frac_below_MM=float(np.mean(best < MM)), uncovered_pool=int((cov < MM).sum()))
log(res)
# regenerate bank waveforms (rows/ext of the selected draws)
R_, E_ = [], []
for SEED, N in spec:
    z = np.load(f'{nfw.NPROJ}/cache/n4b_coef_{nfw.tag()}_KB{KB}_s{SEED}_n{N}.npz'); R_.append(z['rows']); E_.append(z['ext'])
R_, E_ = np.concatenate(R_)[bank], np.concatenate(E_)[bank]
W, sig = waves(R_, E_, NC)
np.savez(f'{nfw.NPROJ}/cache/sig_{nfw.tag()}_Z22_bank_MM{MM}.npz', W=W, sigma=sig, rows=R_, ext=E_)
np.save(f'{nfw.NPROJ}/results/n4_bank_{nfw.tag()}_MM{MM}.npy', np.arange(len(bank)))
json.dump(res, open(f'{nfw.NPROJ}/results/n4_bank_{nfw.tag()}_MM{MM}.json', 'w'), indent=1)
log('saved bank waveforms', W.shape)
