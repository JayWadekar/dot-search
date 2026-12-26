"""T24: no-chi^2 VT of 'energy cut + global marg.' (E5 gate 1e-3, then the t18 full-library statistic on the passing samples) vs the
gated (LOCAL64) and ungated full statistics, from existing t13/t18 outputs of one TAGH (no new harness run). Same noise segments for all
(those with full_noise*), injections as t13_vt (EXCL env), sigma^3 weights, ratios to b22_prior, 300 joint bootstraps.
Usage: EXCL=2562 python t24_gatefull_vt.py TAGH  -> ecc/results/t24_gatefull_<TAGH>.json"""
import glob, json, os, sys
import numpy as np
TAGH = sys.argv[1]
PP = '@RUNS@'; LD = f'{PP}/ecc/results/t13_{TAGH}'; BD = f'{PP}/ecc/results/t13_bank'
NB = f'{PP}/pareto/results/BBH2/noise_bank'; BIN, DT, FARS = 256, 1 / 2048, [1e-2, 3e-3, 1e-3]


def load_inj(pattern, keys):
    I = [np.load(p) for p in sorted(glob.glob(pattern))]
    d = {k: np.concatenate([q[k] for q in I]) for k in keys if k in I[0].files}
    o = np.argsort(d['idx']); return {k: v[o] for k, v in d.items()}


Li = load_inj(f'{LD}/inj_T*_*.npz', ['idx', 'gate', 'local']); Fi = load_inj(f'{LD}/full_inj_T*_*.npz', ['idx', 'full'])
Bi = load_inj(f'{BD}/inj_bank_T*/inj_*.npz', ['idx', 'sigma', 'wimp', 's22p'])
ci = np.intersect1d(np.intersect1d(Li['idx'], Bi['idx']), Fi['idx'])
ci = ci[~np.isin(ci, [int(x) for x in os.environ.get('EXCL', '').split(',') if x])]
Li, Fi, Bi = [{k: v[np.isin(D['idx'], ci)] for k, v in D.items()} for D in (Li, Fi, Bi)]
w = Bi['sigma'] ** 3 * Bi['wimp']
segs = [i for i in range(400) if os.path.exists(f'{LD}/full_noise{i}.npz') and os.path.exists(f'{LD}/noise_seg{i}.npz')]; nseg = len(segs)
S = [np.load(f'{LD}/noise_seg{i}.npz') for i in segs]; FN = [np.load(f'{LD}/full_noise{i}.npz')['full'] for i in segs]
g5 = [s['gate'].astype(np.float32) for s in S]; th5 = float(np.quantile(np.concatenate(g5), 1 - 1e-3)); assert th5 > 21.16
mx = lambda x: x.reshape(-1, BIN).max(1)
stats = {'lib_gated': ([mx(np.where(g >= th5, s['local'], -np.inf)) for s, g in zip(S, g5)], np.where(Li['gate'] >= th5, Li['local'], -np.inf).max(1)),
         'lib_gatefull': ([mx(np.where(g >= th5, f, -np.inf)) for f, g in zip(FN, g5)], np.where(Li['gate'] >= th5, Fi['full'], -np.inf).max(1)),
         'lib_full': ([mx(f) for f in FN], Fi['full'].max(1)),
         'b22_prior': ([mx(np.load(f'{NB}/seg{i}.npz')['s22p']) for i in segs], Bi['s22p'].max(1))}
T = nseg * 262144 * DT


def vt(k, si, ii):
    bb = np.sort(np.concatenate([stats[k][0][s] for s in si]))[::-1]
    return np.array([np.sum(w[ii] * (stats[k][1][ii] > bb[int(f * T)])) for f in FARS])


rng = np.random.default_rng(0); idx = [(np.arange(nseg), np.arange(len(w)))] + [(rng.integers(0, nseg, nseg), rng.integers(0, len(w), len(w))) for _ in range(300)]
V = {k: np.array([vt(k, si, ii) for si, ii in idx]) for k in stats}
res = dict(tagh=TAGH, nseg=nseg, n_inj=int(len(w)), th5=th5, fars=FARS, ratio={})
for a, b in [('lib_gated', 'b22_prior'), ('lib_gatefull', 'b22_prior'), ('lib_full', 'b22_prior'), ('lib_gatefull', 'lib_gated'), ('lib_full', 'lib_gated')]:
    rr = V[a] / V[b]; res['ratio'][f'{a} / {b}'] = dict(point=rr[0].tolist(), std=rr[1:].std(0).tolist())
    print(f'{a:13s}/ {b:10s}', ' '.join(f'{x:.3f}' for x in rr[0]), '+-', ' '.join(f'{x:.3f}' for x in rr[1:].std(0)), flush=True)
print('nseg', nseg, 'n_inj', len(w), 'th5', round(th5, 2))
json.dump(res, open(f'{PP}/ecc/results/t24_gatefull_{TAGH}.json', 'w'), indent=1)
