"""N17: trigger-level power chi^2 signal-consistency test (PyCBC style) in the NSBH harness, post hoc, for the library
(schemes 'b8 3e-3 -> LOCAL32' and FULL mlr = REF / UB) and the aligned-22 bank, on the SAME noise and injections.
Trigger = arg-max sample of a scheme's statistic in a 256-sample bin (noise) or in the +-40-sample window (injection).
At a trigger, data x(f) = d(f) exp(2 pi i f t) (exactly the harness filter convention). Candidates: the NC = 20 best
templates at that sample (bank: aligned-22 templates; library: (point j, n5 extrinsic draw e) templates over all J,
FD template T = (sum_r conj(Q_jr) WN_jre) . B). Per candidate z = <x, T>, p = 16 equal-|T|^2 bins, chi2 =
p sum_b |z_b - z/p|^2, chi2r = chi2 / (2p - 2); g = 1 if chi2r <= 1 else ((1 + chi2r^3)/2)^(-1/6) (PyCBC newsnr).
rhohat^2 = max_c |z_c|^2 g_c^2. Reweighted statistics: bank -> rhohat^2 (newsnr^2); library -> stat - max(0,
|z_best|^2 - rhohat^2) (the same SNR^2 penalty applied to the marginalized statistic, which grows like |z|^2).
Noise: only bins above the no-chi^2 threshold at FAR PRE_FAR = 0.1 / s are reweighted (reweighting only lowers a
statistic; analyze checks that the reweighted thresholds stay above the pre-threshold).
Modes: trig | lib noise S C | lib inj S C | bank noise S C | bank inj S C | analyze
Usage: FLOW=.. MC0=.. THETA=.. python n17_chisq_trig.py NP K r MODE [...]"""
import os, sys, glob, json, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import nfw  # noqa: E402
NP, K, R, MODE = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
THETA = os.environ.get('THETA', '0.95'); KIND = 'P'; PB, NC, PRE_FAR, BIN, Mw = 16, 20, 0.1, 256, 40
D5 = f'{nfw.NPROJ}/results/n5_{nfw.tag()}_{KIND}_n{NP}_K{K}_no48_r{R}_th{THETA}'
DA = f'{nfw.NPROJ}/results/n10_{nfw.tag()}_a22'; OUT = f'{D5}/chi2'; os.makedirs(OUT, exist_ok=True)
N = nfw.FFTSIZE; L = len(nfw.F); i0 = nfw.I0; Tseg = N * nfw.DT
LSCH = {'b8': ('loc32', [('b8', 3e-3)]), 'full': ('mlr', [('e5', 1e-2), ('s16', 1e-2)])}   # library schemes (noise gate)
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
def g_of(c):
    return np.where(c <= 1, 1.0, ((1 + c ** 3) / 2) ** (-1 / 6))
def chi_rw(x, Ts):
    """x (L,), Ts (n, L) unit templates -> |z|^2 (n,), chi2r (n,)."""
    z2, cr = np.empty(len(Ts)), np.empty(len(Ts))
    for a, T in enumerate(Ts):
        c = np.cumsum(np.abs(T) ** 2); c /= c[-1]; e = np.searchsorted(c, np.arange(1, PB) / PB)
        zb = np.add.reduceat(x * T.conj(), np.r_[0, e]); z = zb.sum()
        z2[a] = abs(z) ** 2; cr[a] = PB * np.sum(np.abs(zb - z / PB) ** 2) / (2 * PB - 2)
    return z2, cr
def vshift(n_fd, t):     # harness convention: Z[t] = sum_f n_f conj(W_f) exp(2 pi i (i0 + f) t / N)
    return n_fd * np.exp(2j * np.pi * (i0 + np.arange(L)) * (t / N)).astype(np.complex64)
def noise_fd(iseg):
    rng = np.random.default_rng(5000 + iseg); return (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
def inj_setup():
    H, sh, _, _ = nfw.cached_signals('test', 2000, 22, KIND); H2 = nfw.cached_signals('test', 2000, 23, KIND)[0]
    H = np.concatenate([H, H2]); rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, nfw.DT, n)
    E = np.exp(2j * np.pi * np.outer(np.arange(-Mw, Mw + 1) * nfw.DT, nfw.F)).astype(np.complex64)
    def data(i):
        r = np.random.default_rng(10 ** 6 + i); n_fd = (r.standard_normal(L) + 1j * r.standard_normal(L)).astype(np.complex64)
        return rho[i] * H[i] * np.exp(-2j * np.pi * nfw.F * tau0[i]).astype(np.complex64) + n_fd
    return data, E, n

def load_harness():
    nseg = len(glob.glob(f'{D5}/noise_seg*.npz'))
    segs = [np.load(f'{D5}/noise_seg{i}.npz') for i in range(nseg)]; augs = [np.load(f'{D5}/noise_aug{i}.npz') for i in range(nseg)]
    G = {k[2:]: np.concatenate([s[k] for s in segs]).astype(np.float32) for k in segs[0].files if k.startswith('g_')}
    G['b8'] = np.concatenate([a['g_b8'] for a in augs]).astype(np.float32)
    injf = [np.load(f) for f in glob.glob(f'{D5}/inj_[0-9]*.npz')]
    inj = {k: np.concatenate([q[k] for q in injf]) for k in injf[0].files}
    o = np.argsort(inj['idx']); inj = {k: v[o] for k, v in inj.items()}
    gb = np.load(f'{D5}/inj_gb8.npz'); inj['g_b8'] = gb['g_b8'][np.argsort(gb['idx'])]
    return nseg, segs, augs, G, inj
def lib_noise_bins(stat, spec, nseg, segs, augs, G):
    """per segment: (value, argmax sample) of the gated statistic in each 256-sample bin."""
    gn = None
    for k, p in spec:
        x = G[k] >= float(np.quantile(G[k], 1 - p)); gn = x if gn is None else (gn | x)
    V, A = [], []
    for i in range(nseg):
        a = np.full(N, -np.inf, np.float32)
        for src in (segs[i], augs[i]):
            a[src['idx']] = src[stat] if stat != 'loc32' else src['local'][:, 0]
        a[~gn[i * N:(i + 1) * N]] = -np.inf; a = a.reshape(-1, BIN)
        A.append(a.argmax(1) + np.arange(a.shape[0]) * BIN); V.append(a.max(1))
    return np.stack(V), np.stack(A)
def lib_inj_trig(stat, spec, inj):
    v = inj[stat] if stat != 'loc32' else inj['local'][:, :, 0]
    if spec == 'ungated':
        m = np.ones_like(v, bool)
    else:
        G_ = {k[2:]: v_ for k, v_ in inj.items() if k.startswith('g_')}
        m = None
        for k, p in spec:
            x = G_[k] >= THR_G[k][p]; m = x if m is None else (m | x)
    vv = np.where(m, v, -np.inf); return vv.max(1), vv.argmax(1)

if MODE == 'trig':
    nseg, segs, augs, G, inj = load_harness(); out = {}
    for name, (stat, spec) in LSCH.items():
        V, A = lib_noise_bins(stat, spec, nseg, segs, augs, G)
        pre = float(np.sort(V.ravel())[::-1][int(PRE_FAR * nseg * Tseg)])
        out[f'lib_{name}_V'], out[f'lib_{name}_A'], out[f'lib_{name}_pre'] = V, A, pre
        log(name, 'pre-threshold', pre, 'bins to test', int((V >= pre).sum()))
    MX = np.stack([np.load(f'{DA}/noise_seg{i}.npy') for i in range(nseg)]).reshape(nseg, -1, BIN)
    V, A = MX.max(2), MX.argmax(2) + np.arange(MX.shape[1])[None] * BIN
    pre = float(np.sort(V.ravel())[::-1][int(PRE_FAR * nseg * Tseg)])
    out['bank_V'], out['bank_A'], out['bank_pre'] = V, A, pre
    log('bank pre-threshold', pre, 'bins to test', int((V >= pre).sum()))
    thg = {k: {p: float(np.quantile(G[k], 1 - p)) for p in (1e-2, 3e-3)} for k in ('e5', 's16', 'b8')}
    np.savez(f'{OUT}/trig.npz', **out, thg=json.dumps(thg)); sys.exit(0)

TR = np.load(f'{OUT}/trig.npz'); THR_G = {k: {float(p): v for p, v in d.items()} for k, d in json.loads(str(TR['thg'])).items()}
if MODE == 'lib':
    SUB, S0, C = sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
    sys.argv = ['n5_harness.py', KIND, str(NP), str(K), str(R), 'lib']
    import n5_harness as H5  # noqa: E402  (library, basis, WN exactly as the harness)
    BK, Q, WN, QH, J = H5.BK, H5.Q, H5.WN, H5.QH, H5.J; BKC = np.ascontiguousarray(BK.conj())
    def lib_rw(x):
        zt = BKC @ x                                       # (K,) basis outputs at the trigger sample
        Y = (zt @ QH).reshape(J, R); ov = np.abs(np.einsum('jr,jre->je', Y, WN))
        top = np.argsort(ov.ravel())[::-1][:NC]; jj, ee = np.divmod(top, WN.shape[2])
        cK = np.einsum('crk,cr->ck', Q[jj].conj(), WN[jj, :, ee]); Ts = cK.conj() @ BK
        Ts /= np.linalg.norm(Ts, axis=1, keepdims=True)
        z2, cr = chi_rw(x, Ts); return float(z2.max()), float(np.max(z2 * g_of(cr) ** 2)), float(cr[z2.argmax()]), zt
    if SUB == 'noise':
        for iseg in range(S0, S0 + C):
            path = f'{OUT}/lib_noise{iseg}.npz'
            if os.path.exists(path):
                continue
            n_fd = noise_fd(iseg); res = {}
            for name in LSCH:
                V, A, pre = TR[f'lib_{name}_V'][iseg], TR[f'lib_{name}_A'][iseg], float(TR[f'lib_{name}_pre'])
                bins = np.nonzero(V >= pre)[0]; o = []
                for b in bins:
                    zb, rh, cr, zt = lib_rw(vshift(n_fd, int(A[b])))
                    if len(o) == 0:   # sanity: recomputed basis outputs reproduce the harness gate at this sample
                        s16 = float((np.abs(zt @ H5.PSH[16]) ** 2).reshape(16, 5).sum(1).max())
                        ref = float(np.load(f'{D5}/noise_seg{iseg}.npz')['g_s16'][int(A[b])])
                        assert abs(s16 - ref) < 2e-3 * ref + 0.05, (s16, ref)
                    o.append((b, zb, rh, cr))
                res[name] = np.array(o).reshape(-1, 4)
            np.savez(path + '.tmp.npz', **res); os.replace(path + '.tmp.npz', path)
            log('lib noise', iseg, {k: len(v) for k, v in res.items()})
    else:
        _, _, _, _, inj = load_harness(); data, E, _ = inj_setup(); idx = inj['idx']
        path = f'{OUT}/lib_inj{S0}.npz'
        trig = {'b8': lib_inj_trig('loc32', [('b8', 3e-3)], inj), 'full': lib_inj_trig('mlr', 'ungated', inj)}
        o = {k: [] for k in trig}
        for a in range(S0, min(S0 + C, len(idx))):
            d = data(int(idx[a]))
            for k, (v, am) in trig.items():
                if not np.isfinite(v[a]):
                    o[k].append((a, 0, 0, 1)); continue
                zb, rh, cr, _ = lib_rw(E[am[a]] * d); o[k].append((a, zb, rh, cr))
            if a % 100 == 0:
                log('lib inj', a)
        np.savez(path, **{k: np.array(v) for k, v in o.items()}); log('lib inj done', S0)
elif MODE == 'bank':
    SUB, S0, C = sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
    src, b = nfw.a22_bank(); WC = np.asarray(src[b]).astype(np.complex64, copy=False)
    for c0 in range(0, len(WC), 1000):                                            # in place, no full-size temporaries
        blk = WC[c0:c0 + 1000]; blk /= np.sqrt((blk.real ** 2 + blk.imag ** 2).sum(1))[:, None]; np.conjugate(blk, out=blk)
    log('bank', WC.shape)                                                         # WC = conj(W), one copy only                              # WC = conj(W), one copy only
    def bank_rw(X):        # X (n, L) shifted data -> per trigger (|z_best|^2, rhohat^2, chi2r_best)
        Z = np.abs(X @ WC.T) ** 2; out = []
        for a in range(len(X)):
            top = np.argsort(Z[a])[::-1][:NC]; z2, cr = chi_rw(X[a], WC[top].conj())
            out.append((float(z2.max()), float(np.max(z2 * g_of(cr) ** 2)), float(cr[z2.argmax()])))
        return out
    if SUB == 'noise':
        for iseg in range(S0, S0 + C):
            path = f'{OUT}/bank_noise{iseg}.npz'
            if os.path.exists(path):
                continue
            n_fd = noise_fd(iseg); V, A, pre = TR['bank_V'][iseg], TR['bank_A'][iseg], float(TR['bank_pre'])
            bins = np.nonzero(V >= pre)[0]
            X = np.stack([vshift(n_fd, int(A[b_])) for b_ in bins]) if len(bins) else np.zeros((0, L), np.complex64)
            r = bank_rw(X) if len(bins) else []
            if len(bins):
                assert abs(r[0][0] - V[bins[0]]) < 2e-3 * V[bins[0]] + 0.05, (r[0][0], V[bins[0]])   # reproduces n10
            np.savez(path + '.tmp.npz', bank=np.array([(b_, *x) for b_, x in zip(bins, r)]).reshape(-1, 4)); os.replace(path + '.tmp.npz', path)
            log('bank noise', iseg, len(bins))
    else:
        a22f = [np.load(f) for f in glob.glob(f'{DA}/inj_*.npz')]
        a22 = {k: np.concatenate([q[k] for q in a22f]) for k in a22f[0].files}; o = np.argsort(a22['idx']); a22 = {k: v[o] for k, v in a22.items()}
        data, E, _ = inj_setup(); out = []
        for c0 in range(S0, min(S0 + C, len(a22['idx'])), 16):
            aa = list(range(c0, min(c0 + 16, S0 + C, len(a22['idx']))))
            X = np.stack([E[int(a22['mx'][a].argmax())] * data(int(a22['idx'][a])) for a in aa])
            r = bank_rw(X); out += [(a, *x) for a, x in zip(aa, r)]
            if c0 == S0:
                assert abs(r[0][0] - a22['mx'][aa[0]].max()) < 2e-3 * a22['mx'][aa[0]].max() + 0.05   # reproduces n10
            if c0 % 400 == 0:
                log('bank inj', c0)
        np.savez(f'{OUT}/bank_inj{S0}.npz', bank=np.array(out)); log('bank inj done', S0)
elif MODE == 'analyze':
    nseg, segs, augs, G, inj = load_harness(); FARS = [1e-2, 3e-3, 1e-3]; Ttot = nseg * Tseg
    def lib_pen(zb, rh):
        return np.maximum(0, zb - rh)
    NBv, DIv = {}, {}
    # library noise: reweight tested bins
    for name in LSCH:
        V = TR[f'lib_{name}_V'].copy(); Vc = V.copy()
        for i in range(nseg):
            r = np.load(f'{OUT}/lib_noise{i}.npz')[name]
            if len(r):
                bb = r[:, 0].astype(int); Vc[i, bb] = V[i, bb] - lib_pen(r[:, 1], r[:, 2])
        NBv[f'lib_{name}'], NBv[f'lib_{name}+chi2'] = V, Vc
    Vb = TR['bank_V'].copy(); Vbc = Vb.copy()
    for i in range(nseg):
        r = np.load(f'{OUT}/bank_noise{i}.npz')['bank']
        if len(r):
            bb = r[:, 0].astype(int); Vbc[i, bb] = r[:, 2]
    NBv['bank'], NBv['bank+chi2'] = Vb, Vbc
    # injections
    trig = {'b8': lib_inj_trig('loc32', [('b8', 3e-3)], inj), 'full': lib_inj_trig('mlr', 'ungated', inj)}
    for name in LSCH:
        r = np.concatenate([np.load(f)[name] for f in glob.glob(f'{OUT}/lib_inj*.npz')]); r = r[np.argsort(r[:, 0])]
        assert len(r) == len(inj['idx']) and np.array_equal(r[:, 0].astype(int), np.arange(len(inj['idx'])))
        v = trig[name][0]; DIv[f'lib_{name}'] = v; DIv[f'lib_{name}+chi2'] = np.where(np.isfinite(v), v - lib_pen(r[:, 1], r[:, 2]), v)
        DIv[f'lib_{name}_chi2r'] = r[:, 3]
    a22f = [np.load(f) for f in glob.glob(f'{DA}/inj_*.npz')]
    a22 = {k: np.concatenate([q[k] for q in a22f]) for k in a22f[0].files}; o = np.argsort(a22['idx']); a22 = {k: v[o] for k, v in a22.items()}
    rb = np.concatenate([np.load(f)['bank'] for f in glob.glob(f'{OUT}/bank_inj*.npz')]); rb = rb[np.argsort(rb[:, 0])]
    assert len(rb) == len(a22['idx'])
    DIv['bank'] = a22['mx'].max(1); DIv['bank+chi2'] = rb[:, 2]; DIv['bank_chi2r'] = rb[:, 3]
    # FULL: noise thresholds from REF (gated mlr), injections ungated (= the UB scheme of n14)
    w0 = inj['sigma'] ** 3 * inj['wimp']
    thr = {k: np.sort(v.ravel())[::-1][[int(f * Ttot) for f in FARS]] for k, v in NBv.items()}
    for k in ('lib_b8', 'lib_full', 'bank'):
        pre = float(TR[f'{k}_pre'] if k != 'bank' else TR['bank_pre'])
        print(f'{k}: pre-threshold {pre:.2f}; thresholds no-chi2 {np.round(thr[k], 2)}, chi2 {np.round(thr[k + "+chi2"], 2)}'
              + ('' if thr[k + '+chi2'][0] > pre else '   WARNING: chi2 threshold below pre-threshold'))
    def vt(nb, det, w):
        s = np.sort(nb.ravel())[::-1]; return np.array([np.sum(w * (det > s[int(f * nb.shape[0] * Tseg)])) for f in FARS])
    rows = np.concatenate([np.load(f'{nfw.NPROJ}/cache/sig_{nfw.tag()}_P_test_n2000_s{s}.npz')['rows'] for s in (22, 23)])
    chip = np.hypot(rows[:, 2], rows[:, 3])[inj['idx']]
    ffs = np.load(f'{nfw.NPROJ}/results/n12_ff22_{nfw.tag()}.npz'); ff = ffs['ff22'][np.searchsorted(ffs['idx'], inj['idx'])]
    mtot = (rows[:, 0] + rows[:, 1])[inj['idx']]
    SPL = {'all': np.ones(len(w0), bool), 'chi1p>0.67': chip > 0.67, 'FF22<0.8': ff < 0.8, 'Mtot>17.5&chi1p>0.67': (mtot > 17.5) & (chip > 0.67)}
    SPL = {k: m for k, m in SPL.items() if m.sum() > 0}
    PAIRS = [('lib_b8', 'bank'), ('lib_b8+chi2', 'bank+chi2'), ('lib_b8+chi2', 'bank'), ('bank+chi2', 'bank'),
             ('lib_full', 'bank'), ('lib_full+chi2', 'bank+chi2'), ('lib_full+chi2', 'bank'), ('lib_b8+chi2', 'lib_b8')]
    rng = np.random.default_rng(0); res = dict(tag=nfw.tag(), theta=THETA, noise_s=Ttot, FARS=FARS, splits={},
                                              chi2r_median=dict(lib_b8=float(np.median(DIv['lib_b8_chi2r'])), bank=float(np.median(DIv['bank_chi2r']))))
    print(f'{nfw.tag()}: median chi2r at injection triggers: library {res["chi2r_median"]["lib_b8"]:.2f}, bank {res["chi2r_median"]["bank"]:.2f}')
    nbk = lambda k: NBv[k.replace('lib_full', 'lib_full')]
    for lab, m in SPL.items():
        wm = w0 * m; res['splits'][lab] = {}
        print(f'-- {lab}: {m.sum()} injections, {wm.sum() / w0.sum():.3f} of the weight; VT ratio at FAR {FARS}')
        for a_, b_ in PAIRS:
            pt = vt(NBv[a_], DIv[a_], wm) / vt(NBv[b_], DIv[b_], wm); bs = []
            for _ in range(200):
                si = rng.integers(0, nseg, nseg); ii = rng.integers(0, len(w0), len(w0)); w = np.bincount(ii, minlength=len(w0)) * wm
                bs.append(vt(NBv[a_][si], DIv[a_], w) / vt(NBv[b_][si], DIv[b_], w))
            bs = np.array(bs); res['splits'][lab][f'{a_} / {b_}'] = dict(point=pt.tolist(), std=bs.std(0).tolist())
            print(f'   {a_ + " / " + b_:32s} ' + ' '.join(f'{x:.3f}' for x in pt) + '   +- ' + ' '.join(f'{x:.3f}' for x in bs.std(0)))
    json.dump(res, open(f'{OUT}/vt_chi2.json', 'w'), indent=1)
