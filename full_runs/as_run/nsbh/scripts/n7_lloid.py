"""N7: LLOID (GstLAL) time-slice cost model with measured per-slice SVD ranks.
Templates (whitened, unit norm, on nfw.F) -> analytic time series (common absolute time, as a filter bank sees them),
cut into time slices before the (median) peak; slice s is resampled to rate r_s (FFT truncation, leakage measured)
and the real/imag parts of all templates in that slice are SVD'd (Gram accumulation); L_s = rank at tolerance tol
(fraction of sum sigma^2 retained, GstLAL svd_tolerance convention).
Sets: 'bank' = aligned (2,2) stochastic bank from n4 (2N real filters; one SVD over the whole patch, the most
favourable split for LLOID), 'basis' = our K-vector basis of KIND (2K real filters).
Slice rule: rate r covers tau >= tau22(0.4 r / MFAC) + 0.06 s (MFAC = 1 for 22 only, 2 for HM up to m = 4).
Usage: FLOW=.. python n7_lloid.py bank|basis [KIND K]"""
import os, sys, json, time
import numpy as np
import scipy.fft as sfft
import nfw
from npzmm import npz_memmap
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
SET = sys.argv[1]; N = nfw.FFTSIZE; DT = nfw.DT
if SET == 'bank':
    KIND = 'Z22'; MFAC = 1.0
    Wsrc, bank = nfw.a22_bank()   # n4b bank file if present, else the n4 60k pool
    get = lambda i0, i1: np.asarray(Wsrc[bank[i0:i1]])
    M = len(bank)
elif SET == 'train':   # merger-aligned training signals of KIND (first K of the 8000): time-sliced basis for KIND
    KIND, K = sys.argv[2], int(sys.argv[3]); MFAC = 1.0 if KIND.endswith('22') else 2.0
    Wsrc = npz_memmap(f'{nfw.NPROJ}/cache/sig_{nfw.tag()}_{KIND}_train_n8000_s11.npz', 'W')
    get = lambda i0, i1: np.asarray(Wsrc[i0:i1]); M = K
else:
    KIND, K = sys.argv[2], int(sys.argv[3]); MFAC = 1.0 if KIND.endswith('22') else 2.0
    B = np.load(f'{nfw.NPROJ}/cache/basis_{nfw.tag()}_{KIND}_n8000_k3000.npz')['B'][:K]
    get = lambda i0, i1: B[i0:i1]; M = K
CH = 200
ALIGN = int(os.environ.get('ALIGN', 1 if SET in ('bank', 'train') else 0)); MARG = 0.005 if ALIGN else 0.06
def td(Wc):
    X = np.zeros((len(Wc), N), np.complex64); X[:, nfw.I0:nfw.I1] = Wc
    return sfft.ifft(X, axis=1, workers=16) * np.sqrt(N)

# f22(tau) from the first template's phase (Z22 reference shape for the patch), peak reference = median peak
ref = td(get(0, min(M, 64)) if SET == 'bank' else
         np.asarray(nfw.a22_bank()[0][:64]))
pk = np.abs(ref).argmax(1); pk = (pk + N // 2) % N - N // 2; tpk = int(np.median(pk))
if ALIGN:      # GstLAL convention: every template ends at merger -> shift each to the common (median) peak
    _get = get
    def get(i0, i1):
        Wc = _get(i0, i1); p_ = np.abs(td(Wc)).argmax(1); p_ = (p_ + N // 2) % N - N // 2
        return (Wc * np.exp(2j * np.pi * nfw.F[None] * ((p_ - tpk) * DT)[:, None])).astype(np.complex64)
    ref = td(get(0, 64)) if SET == 'bank' else ref
pk = np.abs(ref).argmax(1); pk = (pk + N // 2) % N - N // 2
c = N // 2; zz = np.roll(ref[0], c - (pk[0] % N)); ph = np.unwrap(np.angle(zz))
emax = np.abs(zz) ** 2; emax /= emax.sum(); tb = c - np.arange(N)
before = tb > 0; tt = tb[before] * DT; ee = emax[before]; o = np.argsort(-tt); cum = np.cumsum(ee[o])
tstart = float(tt[o][np.searchsorted(cum, 1e-6)])            # energy earlier than tstart < 1e-6
taus = np.geomspace(2e-3, tstart, 200); f22 = []
for t in taus:
    k = int(t / DT); f22.append(abs(ph[c - k + 4] - ph[c - k - 4]) / (2 * np.pi * 8 * DT))
f22 = np.minimum.accumulate(np.array(f22))                    # monotone decreasing in tau
def tau_of(f):
    return float(np.interp(-f, -f22, taus))
rates = [2048, 1024, 512, 256, 128, 64, 32]
edges = [0.0]
for r in rates[1:]:
    edges.append(min(max(edges[-1], tau_of(0.4 * r / MFAC) + MARG), tstart + 0.1))
edges.append(tstart + 0.1)
slices = []
for s, r in enumerate(rates):
    a, b = edges[s], edges[s + 1]
    if b > a:
        slices.append((r, a, b))
POST = 0.06   # include 60 ms after the median peak in the top slice
log(SET, KIND, 'M', M, 'median peak (s)', tpk * DT, 'start tau', round(tstart, 2), 'slices', [(r, round(a, 3), round(b, 3)) for r, a, b in slices])

def idx_range(a, b, first):
    lo = tpk - int(round(b / DT)); hi = tpk - int(round(a / DT)) + (int(POST / DT) if first else 0)
    return np.arange(lo, hi) % N
G = []; leak = []; etot = np.zeros(len(slices))
for s, (r, a, b) in enumerate(slices):
    n = len(idx_range(a, b, s == 0)); nr = int(round(n * r / 2048)); G.append(np.zeros((nr, nr))); leak.append(0.)
for c0 in range(0, M, CH):
    z = td(get(c0, min(M, c0 + CH)))
    for s, (r, a, b) in enumerate(slices):
        seg = z[:, idx_range(a, b, s == 0)]; n = seg.shape[1]; nr = G[s].shape[0]
        S = np.fft.fft(seg, axis=1); fr = np.fft.fftfreq(n, DT); keep = np.abs(fr) < r / 2
        e_all = (np.abs(S) ** 2).sum(); e_keep = (np.abs(S[:, keep]) ** 2).sum()
        leak[s] += e_all - e_keep; etot[s] += e_all
        Sk = np.zeros((len(seg), nr), np.complex128); fk = np.fft.fftfreq(nr, 1 / r)
        # map kept bins to the low-rate grid
        ib = np.round(fr[keep] * nr / r).astype(int) % nr; Sk[:, ib] = S[:, keep]
        x = np.fft.ifft(Sk, axis=1) * np.sqrt(nr / n)
        R = np.concatenate([x.real, x.imag]); G[s] += R.T @ R
    log('chunk', c0)
out = dict(SET=SET, KIND=KIND, M=M, nfilters_real=2 * M, tag=nfw.tag(), slices=[])
for s, (r, a, b) in enumerate(slices):
    ev = np.sort(np.linalg.eigvalsh(G[s]))[::-1]; ev = np.maximum(ev, 0); cs = np.cumsum(ev) / ev.sum()
    L = {str(tol): int(np.searchsorted(cs, tol) + 1) for tol in (0.999, 0.9995, 0.9999)}
    out['slices'].append(dict(rate=r, tau_lo=a, tau_hi=b, nsamp=G[s].shape[0], energy_frac=float(etot[s] / etot.sum()),
                              leak_frac=float(leak[s] / etot[s]), L=L))
    log(f'rate {r:5d} tau [{a:7.3f},{b:7.3f}] n {G[s].shape[0]:5d} E {etot[s]/etot.sum():.4f} leak {leak[s]/etot[s]:.1e} L', L)
nm = f'{nfw.NPROJ}/results/n7_{nfw.tag()}_{SET}{"" if SET == "bank" else "_" + KIND + ("_K" if SET == "basis" else "_n") + str(M)}{"_al" if ALIGN else ""}.json'
json.dump(out, open(nm, 'w'), indent=1); log('wrote', nm)
