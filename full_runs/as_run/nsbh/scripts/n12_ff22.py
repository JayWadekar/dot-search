"""N12: FF22 (best aligned-(2,2) bank overlap, noiseless, harness frame) for all 4000 n5 injections.
Same construction as n11 (bank part only). Output results/n12_ff22_<tag>.npz (idx, ff22). Usage: FLOW=.. python n12_ff22.py"""
import os
import numpy as np
import nfw
from npzmm import npz_memmap
KIND = os.environ.get('KIND', 'P'); NSEED = 2 if KIND == 'P' else 1   # KIND=Z: aligned-spin HM test set (HM vs precession)
H, sh, _, _ = nfw.cached_signals('test', 2000, 22, KIND)
H2 = nfw.cached_signals('test', 2000, 23, KIND)[0] if NSEED == 2 else H[:0]
H = np.concatenate([H, H2]); del H2
rng = np.random.default_rng(7); n = len(H)
u = rng.uniform(size=n); tau0 = rng.uniform(0, nfw.DT, n)
Mw = 40; tm = np.arange(-Mw, Mw + 1) * nfw.DT; E = np.exp(2j * np.pi * np.outer(tm, nfw.F)).astype(np.complex64)
src, b = nfw.a22_bank()
Wb = np.asarray(src[b]).astype(np.complex64)
Wb /= np.linalg.norm(Wb, axis=1, keepdims=True); WH = np.ascontiguousarray(Wb.conj().T); del Wb
ff22 = np.zeros(n); BT = 8
for b0 in range(0, n, BT):
    ii = range(b0, min(n, b0 + BT))
    X = np.concatenate([E * (H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i]))[None].astype(np.complex64) for i in ii])
    Z = X @ WH; ff22[b0:b0 + len(ii)] = np.sqrt((np.abs(Z) ** 2).reshape(len(ii), -1).max(1))
np.savez(f'{nfw.NPROJ}/results/n12_ff22_{nfw.tag()}' + ('' if KIND == 'P' else f'_{KIND}') + '.npz', idx=np.arange(n), ff22=ff22)
print(nfw.tag(), 'FF22 median', np.median(ff22), 'frac < 0.9', np.mean(ff22 < 0.9), 'frac < 0.8', np.mean(ff22 < 0.8))
