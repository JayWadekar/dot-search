"""Q17: chi^2 signal-consistency test (exactly as q14_chi2.py) for the q16 scheme sub_full: subspace cut at noise pass
1e-3 -> full marginalized statistic over all library points (light circle of Fig. 1, BBH-2). The library penalty depends
only on the data at the trigger sample, so samples already rescored by q14 (lib_full rows at the same sample) are reused;
only the remaining trigger samples are rescored here.
Modes: trig | noise S C | inj S C | analyze.   Env IB (2).  Usage (cwd precessing/scripts): IB=2 python q17_chi2_subfull.py MODE ...
Output: pareto/results/chi2_BBH<IB>_subfull/, analyze -> pareto/results/vt_chi2_subfull_BBH<IB>.json"""
import os, sys, glob, json
import numpy as np
IB = int(os.environ.get('IB', 2))
CFG = {2: dict(run='p3_BBH2_P_pop', PS='n24000_K100_no48', RR=8, KB=100)}[IB]
os.environ.update(IB=str(IB), POP='1', PS=CFG['PS'], RR=str(CFG['RR']), KB=str(CFG['KB']), PBANKS='7_0', SUB='1')
MODE = sys.argv[1]; ARGV = list(sys.argv)
PP = '@RUNS@'
sys.path.insert(0, f'{PP}/precessing/scripts'); sys.path.insert(0, f'{PP}/pareto/scripts')
R_ = f'{PP}/precessing/results/{CFG["run"]}'
BR = f'{PP}/pareto/results/BBH{IB}'
Q14 = f'{PP}/pareto/results/chi2_BBH{IB}'
OUT = f'{PP}/pareto/results/chi2_BBH{IB}_subfull'; os.makedirs(OUT, exist_ok=True)
PB, NC, PRE_FAR, BIN, DT, FARS = 16, 20, 0.1, 256, 1 / 2048, [1e-2, 3e-3, 1e-3]
def g_of(c):
    return np.where(c <= 1, 1.0, ((1 + c ** 3) / 2) ** (-1 / 6))
def pen(z2, cr):
    return np.nan_to_num(np.nanmax(z2, 1) - np.nanmax(z2 * g_of(cr) ** 2, 1))

if MODE == 'trig':
    nseg = len(glob.glob(f'{R_}/noise_seg*.npz'))
    S = [np.load(f'{R_}/noise_seg{i}.npz') for i in range(nseg)]
    I = [np.load(f) for f in glob.glob(f'{R_}/inj_*.npz')]
    inj = {k: np.concatenate([q[k] for q in I]) for k in ('idx', 'mlr', 'sub', 'gate')}
    o = np.argsort(inj['idx']); inj = {k: v[o] for k, v in inj.items()}
    T14 = np.load(f'{Q14}/trig.npz'); assert np.array_equal(T14['idx'], inj['idx'])
    sn = [s['sub'].astype(np.float32) for s in S]; ths = float(np.quantile(np.concatenate(sn), 1 - 1e-3))
    Tn = nseg * len(S[0]['mlr']) * DT
    V, A = [], []
    for s, g in zip(S, sn):
        a = np.where(g >= ths, s['mlr'], -np.inf).astype(np.float32).reshape(-1, BIN)
        assert np.isfinite(s['mlr'][g >= ths]).all()
        V.append(a.max(1)); A.append(a.argmax(1) + np.arange(a.shape[0]) * BIN)
    V, A = np.stack(V), np.stack(A)
    pre = float(np.sort(V.ravel())[::-1][int(PRE_FAR * Tn)]); assert np.isfinite(pre)
    xi = np.where(inj['sub'] >= ths, inj['mlr'], -np.inf)
    assert np.isfinite(inj['mlr'][inj['sub'] >= ths]).all()
    iv, ia = xi.max(1), xi.argmax(1)
    # reuse: q14 lib_full rescored the same sample?
    reuse_n = np.zeros(V.shape, bool)
    for i in range(nseg):
        q = np.load(f'{Q14}/noise{i}.npz'); ids = q['lib_full_id']
        same = T14['lib_full_A'][i][ids] == A[i][ids]
        reuse_n[i, ids[same]] = True
    test_n = (V >= pre) & ~reuse_n
    reuse_i = np.isfinite(iv) & (T14['lib_full_ia'] == ia) & np.isfinite(T14['lib_full_iv'])
    test_i = np.isfinite(iv) & ~reuse_i
    print('ths', ths, 'pre', pre, 'noise bins >= pre', int((V >= pre).sum()), 'new', int(test_n.sum()),
          '| inj finite', int(np.isfinite(iv).sum()), 'new', int(test_i.sum()), flush=True)
    np.savez(f'{OUT}/trig.npz', V=V, A=A, pre=pre, ths=ths, iv=iv, ia=ia, test_n=test_n, test_i=test_i, reuse_i=reuse_i,
             idx=inj['idx'], nseg=nseg, Tn=Tn)
    sys.exit(0)

if MODE in ('noise', 'inj'):
    import pfw
    sys.argv = ['p3_harness.py', 'P', 'maxj', '0', '0']   # maxj with COUNT 0: builds the globals, runs/writes nothing
    import p3_harness as H3
    fw = pfw.fw; f = H3.f; i0, L, N = H3.i0, H3.L, H3.N
    BK, Q, WN, QH, J, R = H3.BK, H3.Q, H3.WN, H3.QH, H3.J, H3.R; BKC = np.ascontiguousarray(BK.conj())
    TR = np.load(f'{OUT}/trig.npz')

    def chi_rw(x, Ts):   # identical to q14
        z2, cr = np.empty(len(Ts)), np.empty(len(Ts))
        for a, T in enumerate(Ts):
            c = np.cumsum(np.abs(T) ** 2); c /= c[-1]; e = np.searchsorted(c, np.arange(1, PB) / PB)
            zb = np.add.reduceat(x * T.conj(), np.r_[0, e]); z_ = zb.sum()
            z2[a] = abs(z_) ** 2; cr[a] = PB * np.sum(np.abs(zb - z_ / PB) ** 2) / (2 * PB - 2)
        return z2, cr

    def lib_rw(x):   # identical to q14
        zt = BKC @ x
        Y = (zt @ QH).reshape(J, R); ov = np.abs(np.einsum('jr,jre->je', Y, WN))
        top = np.argsort(ov.ravel())[::-1][:NC]; jj, ee = np.divmod(top, WN.shape[2])
        cK = np.einsum('crk,cr->ck', Q[jj].conj(), WN[jj, :, ee]); Ts = cK.conj() @ BK
        Ts /= np.linalg.norm(Ts, axis=1, keepdims=True)
        z2, cr = chi_rw(x, Ts)
        return z2, cr, float((np.abs(zt[:5]) ** 2).sum())

    def close(a, b):
        return abs(a - b) < 2e-3 * abs(b) + 0.05

if MODE == 'noise':
    S0, C = int(ARGV[2]), int(ARGV[3])
    for iseg in range(S0, min(S0 + C, int(TR['nseg']))):
        path = f'{OUT}/noise{iseg}.npz'
        if os.path.exists(path):
            continue
        e5ref = np.load(f'{R_}/noise_seg{iseg}.npz')['gate'][:, 0]
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        ids = np.nonzero(TR['test_n'][iseg])[0]; z2s = np.full((len(ids), NC), np.nan); crs = z2s.copy()
        for a, b in enumerate(ids):
            t = int(TR['A'][iseg][b])
            x = (n_fd * np.exp(2j * np.pi * (i0 + np.arange(L)) * (t / N))).astype(np.complex64)
            z2, cr, e5 = lib_rw(x); assert close(e5, float(e5ref[t])), (iseg, t, e5, e5ref[t])
            z2s[a], crs[a] = z2, cr
        np.savez(path + '.tmp.npz', id=ids, z2=z2s, cr=crs); os.replace(path + '.tmp.npz', path)
        print('noise', iseg, len(ids), flush=True)
elif MODE == 'inj':
    S0, C = int(ARGV[2]), int(ARGV[3])
    path = f'{OUT}/inj{S0}.npz'
    I = [np.load(fn) for fn in glob.glob(f'{R_}/inj_*.npz')]
    ii = np.concatenate([q['idx'] for q in I]); gg = np.concatenate([q['gate'][:, :, 0] for q in I])
    e5ref = gg[np.argsort(ii)]
    H, sh, rh, eh = pfw.cached_signals(IB, 'test', 4000, 22, True)
    rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    idx = TR['idx']; rows = []
    for a in range(S0, min(S0 + C, len(idx))):
        if not TR['test_i'][a]:
            continue
        i = int(idx[a]); r_ = np.random.default_rng(10 ** 6 + i)
        n_fd = (r_.standard_normal(L) + 1j * r_.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        am = int(TR['ia'][a]); x = (d * np.exp(2j * np.pi * f * tm[am])).astype(np.complex64)
        z2, cr, e5 = lib_rw(x); assert close(e5, float(e5ref[a, am])), (a, am, e5, e5ref[a, am])
        rows.append((a, z2, cr))
    np.savez(path + '.tmp.npz', id=np.array([r[0] for r in rows], int), z2=np.array([r[1] for r in rows]).reshape(-1, NC),
             cr=np.array([r[2] for r in rows]).reshape(-1, NC)); os.replace(path + '.tmp.npz', path)
    print('inj done', S0, len(rows), flush=True)
elif MODE == 'analyze':
    TR = np.load(f'{OUT}/trig.npz'); T14 = np.load(f'{Q14}/trig.npz'); nseg = int(TR['nseg']); Tn = float(TR['Tn'])
    I = [np.load(f) for f in glob.glob(f'{R_}/inj_*.npz')]
    inj = {k: np.concatenate([q[k] for q in I]) for k in ('idx', 'sigma', 'wimp')}; o = np.argsort(inj['idx']); inj = {k: v[o] for k, v in inj.items()}
    assert np.array_equal(inj['idx'], TR['idx'])
    w = inj['sigma'] ** 3 * inj['wimp']
    NB, DI = {}, {}
    # sub_full noise: penalties from q14 lib_full rows at the same sample, else from q17 rows
    V = TR['V']; Vc = V.copy(); pre = float(TR['pre']); done = np.zeros(V.shape, bool)
    for i in range(nseg):
        q = np.load(f'{Q14}/noise{i}.npz'); ids = q['lib_full_id']
        same = T14['lib_full_A'][i][ids] == TR['A'][i][ids]
        p = pen(q['lib_full_z2'], q['lib_full_cr'])
        Vc[i, ids[same]] = V[i, ids[same]] - p[same]; done[i, ids[same]] = True
        q = np.load(f'{OUT}/noise{i}.npz')
        if len(q['id']):
            assert not done[i, q['id']].any()
            Vc[i, q['id']] = V[i, q['id']] - pen(q['z2'], q['cr']); done[i, q['id']] = True
    assert done[V >= pre].all()
    NB['sub_full'], NB['sub_full+chi2'] = V, Vc
    v = TR['iv'].copy(); vc = v.copy(); di = np.zeros(len(v), bool)
    for fn in glob.glob(f'{Q14}/inj[0-9]*.npz'):
        q = np.load(fn); ids = q['lib_full_id']; m = TR['reuse_i'][ids]
        vc[ids[m]] = v[ids[m]] - pen(q['lib_full_z2'], q['lib_full_cr'])[m]; di[ids[m]] = True
    for fn in glob.glob(f'{OUT}/inj[0-9]*.npz'):
        q = np.load(fn)
        if len(q['id']):
            assert not di[q['id']].any()
            vc[q['id']] = v[q['id']] - pen(q['z2'], q['cr']); di[q['id']] = True
    assert di[np.isfinite(v)].all() and (di == np.isfinite(v)).all()
    DI['sub_full'], DI['sub_full+chi2'] = v, vc
    # reference b22p (+chi2), exactly as q14 analyze
    Vb = T14['b22p_V']; Vbc = Vb.copy()
    for i in range(nseg):
        q = np.load(f'{Q14}/noise{i}.npz')
        if len(q['b22p_id']):
            Vbc[i, q['b22p_id']] = Vb[i, q['b22p_id']] - pen(q['b22p_z2'], q['b22p_cr'])
    vb = T14['b22p_iv'].copy(); vbc = vb.copy()
    for fn in glob.glob(f'{Q14}/inj[0-9]*.npz'):
        q = np.load(fn)
        if len(q['b22p_id']):
            vbc[q['b22p_id']] = vb[q['b22p_id']] - pen(q['b22p_z2'], q['b22p_cr'])
    NB['b22p'], NB['b22p+chi2'], DI['b22p'], DI['b22p+chi2'] = Vb, Vbc, vb, vbc
    thr = {k: np.sort(x.ravel())[::-1][[int(f_ * Tn) for f_ in FARS]] for k, x in NB.items()}
    assert thr['sub_full+chi2'][0] > pre, (thr['sub_full+chi2'], pre)
    def vt(k, si, ii):
        bb = np.sort(NB[k][si].ravel())[::-1]
        return np.array([np.sum(w[ii] * (DI[k][ii] > bb[int(f_ * len(si) * Tn / nseg)])) for f_ in FARS])
    keys = list(NB); a_s, a_i = np.arange(nseg), np.arange(len(w))
    V0 = {k: vt(k, a_s, a_i) for k in keys}
    rng = np.random.default_rng(0); B = {k: [] for k in keys}
    for _ in range(300):
        si = rng.integers(0, nseg, nseg); ii = rng.integers(0, len(w), len(w))
        for k in keys:
            B[k].append(vt(k, si, ii))
    B = {k: np.array(x) for k, x in B.items()}
    res = dict(IB=IB, fars=FARS, pre=pre, thresholds={k: x.tolist() for k, x in thr.items()}, ratio={})
    for a, b in [('sub_full', 'b22p'), ('sub_full+chi2', 'b22p+chi2'), ('sub_full', 'b22p+chi2')]:
        pt = V0[a] / V0[b]; sd = (B[a] / B[b]).std(0)
        res['ratio'][f'{a} / {b}'] = dict(point=pt.tolist(), std=sd.tolist())
        print(f'{a + " / " + b:28s} ' + ' '.join(f'{x:.3f}' for x in pt) + '  +- ' + ' '.join(f'{x:.3f}' for x in sd))
    q16 = json.load(open(f'{PP}/pareto/results/vt_gateonly_BBH{IB}.json'))['ratio_b22p']['sub_full']['point']
    assert np.allclose(res['ratio']['sub_full / b22p']['point'], q16), (res['ratio']['sub_full / b22p']['point'], q16)
    print('no-chi2 ratio reproduces q16')
    json.dump(res, open(f'{PP}/pareto/results/vt_chi2_subfull_BBH{IB}.json', 'w'), indent=1)
