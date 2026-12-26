"""NE8: (2,2)-only bank effectualness (max over the n15 Mc 2.4 bank and the shift grid +-5 ms in 0.25 ms steps, as the ne3
library evaluation) of normalized whitened eccentric strains, by batched GEMM. SET = test (400; check against the stored
full-FFT ff22) or sig (ecc_sig s81, s82: 4000 injection signals) -> results/ne8_bankff_<TAG>_<SET>.npz (ff, sigma, rows).
Usage: FLOW=20 MC0=2.4 MCW=0.02 python ne8_bank_ff.py SET"""
import sys, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import nfw  # noqa: E402
SET = sys.argv[1]; TAG = f'{nfw.tag()}_e0.2'; T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)


src, b = nfw.a22_bank(); WC = np.asarray(src[b]).astype(np.complex64, copy=False)
for c0 in range(0, len(WC), 1000):
    blk = WC[c0:c0 + 1000]; blk /= np.sqrt((blk.real ** 2 + blk.imag ** 2).sum(1))[:, None]; np.conjugate(blk, out=blk)
WT = WC.T; log('bank', WC.shape)
if SET == 'test':
    z = np.load(f'{nfw.NPROJ}/cache/ecc_test_{TAG}_n400.npz'); X, sg, rows, ref = z['X'], z['sigma'], z['rows'], z['ff22']
else:
    zs = [np.load(f'{nfw.NPROJ}/cache/ecc_sig_{TAG}_n2000_s{s}.npz') for s in (81, 82)]
    X = np.concatenate([q['X'] for q in zs]); sg = np.concatenate([q['sigma'] for q in zs]); rows = np.concatenate([q['rows'] for q in zs]); ref = None
taus = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4); F = nfw.F
ff = np.zeros(len(X))
for c0 in range(0, len(X), 250):
    Xc = X[c0:c0 + 250].astype(np.complex64)
    for t in taus:
        ff[c0:c0 + len(Xc)] = np.maximum(ff[c0:c0 + len(Xc)], np.abs((Xc * np.exp(2j * np.pi * F * t).astype(np.complex64)[None]) @ WT).max(1))
    log(SET, c0 + len(Xc), 'median ff', round(float(np.median(ff[:c0 + len(Xc)])), 3))
if ref is not None:
    d = ff - ref; log('vs full-FFT ff22: median diff', float(np.median(d)), 'min', float(d.min()), 'max', float(d.max()))
np.savez(f'{nfw.NPROJ}/results/ne8_bankff_{TAG}_{SET}.npz', ff=ff, sigma=sg, rows=rows)
log('done')
