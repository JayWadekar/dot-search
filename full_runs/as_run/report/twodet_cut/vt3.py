"""Fig. 8 with the subspace cut (one definition for noise and injections): VT and compute at the same p."""
import sys, json, glob, numpy as np; sys.path.insert(0, '@RUNS@/../..')
from scipy.ndimage import maximum_filter1d as mf
from dotsearch import cost, vt as V
O = '@RUNS@/precessing/results/t1_twodet_BBH2/'; F = json.load(open(O + 'gateq.json'))['floor']; Bn = np.load(O + 'bins.npz'); sh = Bn['incV'].shape
S = [np.load(f'n_{i}.npz') for i in range(96)]; n = 262144; c = np.sort(np.concatenate([s['cut'] for s in S]))[::-1]; ev0 = V.load_events('../../../../data/vt_events/bbh2_two_detectors.npz'); T = float(ev0['T_noise'])
def cat(p):
    I = [np.load(q) for q in p]; r = {k: np.concatenate([q[k] for q in I]) for k in I[0].files}; o = np.argsort(r['idx']); return {k: v[o] for k, v in r.items()}
g = cat(glob.glob('g_*.npz')); o = cat(glob.glob(O + 'inj_*.npz')); coh = np.full(np.prod(sh), np.nan, np.float32)
for p in glob.glob(O + 'cand_coh_NE4096*.npz'): z = np.load(p); coh[z['flat']] = z['val']
coh = coh.reshape(sh)
for p in glob.glob('c_*.npz'): z = np.load(p); coh[tuple(z['pos'].T)] = z['val']
base = {k: ev0[k] for k in ('weight', 'nseg', 'noise_b22', 'noise_b22_seg', 'inj_b22')}; base['T_seg'] = T / int(ev0['nseg']); q = cost.SEARCHES['bbh2_precessing']; seg = np.broadcast_to(np.arange(48)[None, :, None], sh); assert np.allclose(np.sort(o['b22n']), np.sort(ev0['inj_b22']), atol=1e-3); base['inj_b22'] = o['b22n']; w = o['signet'] ** 3 * o['wimp']; base['weight'] = w / w.mean()
for p in (0.03, 0.01, 0.003):
    t = c[int(p * n * 96)]; L = []
    for s in S:
        a = np.full(n, F, np.float32); m = s['cut'] >= t; a[s['k'][m]] = s['loc'][m]; L.append(a)
    M = [mf(x, 45) for x in L[48:]]; inc = np.stack([[(L[i] + M[(i + k) % 48]).reshape(-1, 256).max(1) for i in range(48)] for k in range(16)])
    H, Lo = (np.where(g['cut' + d] >= t, g['loc' + d], F) for d in 'HL'); ii = (H + mf(Lo, 45, axis=1)[:, 22:-22]).max(1); one = cost.dot_search(**{**q, 'p': p})['total']
    for c0 in (8., 10., 12., 14.):
        k = inc >= c0; miss = np.isnan(coh[k]).sum(); e = dict(base, noise_x=np.where(np.isnan(coh[k]), -np.inf, coh[k]), noise_x_seg=seg[k], inj_x=np.where(ii >= c0, o['coh4096'], -np.inf)); sec = k.sum() / T * 17 * 128 * 4096 * cost.ORIENTATION / 2048
        r = [V.vt_ratio(e, 'x', far=f, test=False) for f in (1e-3, 1e-4)]; print(f'p {p:<6g} thr {t:.2f} cand>{c0:g} n {k.sum()} no coh {miss} | VT {r[0][0]:.3f}+-{r[0][1]:.3f} ; 1e-4 {r[1][0]:.3f}+-{r[1][1]:.3f} | cost {2 * one:.2f}+{sec:.2f}={2 * one + sec:.1f}')
        if c0 == 8: np.savez(f'ev_{p}.npz', noise_sum=inc[k], noise_coherent=e['noise_x'], noise_seg=seg[k], inj_sum=ii, inj_coherent=o['coh4096'])
    k = inc >= 0; e = dict(base, noise_x=inc[k], noise_x_seg=seg[k], inj_x=ii); print('   sum of singles', V.vt_ratio(e, 'x', far=1e-3, test=False))
