"""T15: power chi^2 signal-consistency test for the P+E+HM (TP) comparison, adapted from pareto/scripts/q15_chi2_ecc.py (spec
nsbh/CHI2_BBH_SPEC.md; NC = 20 candidates, 16 equal-power bins, penalty g(chi2_r)), on the t13 noise segments (rng 5000+iseg) and TP
injections (T23, T24; t13_harness.py / t13_bank.py recipe).
Schemes: lib_gated (TP library, E5 gate 1e-3 -> DIR -> LOCAL64; candidates = best (point, draw) pairs over all J), b22p ((2,2) bank
with template prior), iashm (phase-marginalized IAS-HM with prior, pmmq). Only noise bins / injections reaching the scheme's
pre-threshold (noise FAR 0.1 per s) are rescored. Library globals from t13_harness.py (imported in noise mode with COUNT 0).
Env: TAGH (library tag of t13_<TAGH>), LIBC (as t13_harness).  Modes: trig | noise S C | inj S C | analyze.
-> ecc/results/t15_chi2_<TAGH>/ and ecc/results/t15_chi2_<TAGH>.json"""
import os, sys, glob, json, time
import numpy as np
TAGH = os.environ['TAGH']; MODE = sys.argv[1]; ARGV = list(sys.argv)
PP = '@RUNS@'; LD = f'{PP}/ecc/results/t13_{TAGH}'; BD = f'{PP}/ecc/results/t13_bank'
NB = f'{PP}/pareto/results/BBH2/noise_bank'; PH = f'{PP}/pareto/results/BBH2_phi/noise_bank'
OUT = f'{PP}/ecc/results/t15_chi2_{TAGH}'; os.makedirs(OUT, exist_ok=True)
PB, NC, PRE_FAR, BIN, DT, FARS, NSEG = 16, 20, 0.1, 256, 1 / 2048, [1e-2, 3e-3, 1e-3], int(os.environ.get('NSEG', 400))
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
def g_of(c):
    return np.where(c <= 1, 1.0, ((1 + c ** 3) / 2) ** (-1 / 6))
def close(a, b):
    return abs(a - b) < 2e-3 * abs(b) + 0.05
def bins(a):
    a = a.reshape(-1, BIN); return a.max(1), a.argmax(1) + np.arange(a.shape[0]) * BIN
def load_inj(pattern, keys):
    I = [np.load(p) for p in sorted(glob.glob(pattern))]
    d = {k: np.concatenate([q[k] for q in I]) for k in keys if k in I[0].files}
    o = np.argsort(d['idx']); return {k: v[o] for k, v in d.items()}

# ---------------------------------------------------------------- triggers (t13_vt definitions)
if MODE == 'trig':
    Li = load_inj(f'{LD}/inj_T*_*.npz', ['idx', 'rho', 'sigma', 'e', 'gate', 'local'])
    B = load_inj(f'{BD}/inj_bank_T*/inj_*.npz', ['idx', 'rho', 'sigma', 'wimp', 'e', 's22p', 'pmmq'])
    ci = np.intersect1d(Li['idx'], B['idx'])
    Li = {k: v[np.isin(Li['idx'], ci)] for k, v in Li.items()}; B = {k: v[np.isin(B['idx'], ci)] for k, v in B.items()}
    assert np.array_equal(Li['idx'], B['idx']) and np.allclose(Li['rho'], B['rho']) and np.allclose(Li['sigma'], B['sigma'])
    S = [np.load(f'{LD}/noise_seg{i}.npz') for i in range(NSEG)]
    g5 = [s['gate'].astype(np.float32) for s in S]; th5 = float(np.quantile(np.concatenate(g5), 1 - 1e-3)); assert th5 > 21.16
    noise = {'lib_gated': [np.where(g >= th5, s['local'], -np.inf) for s, g in zip(S, g5)],
             'b22p': [np.load(f'{NB}/seg{i}.npz')['s22p'] for i in range(NSEG)],
             'iashm': [np.load(f'{PH}/seg{i}.npz')['pmmq'] for i in range(NSEG)]}
    injs = {'lib_gated': np.where(Li['gate'] >= th5, Li['local'], -np.inf), 'b22p': B['s22p'], 'iashm': B['pmmq']}
    SCH = ['lib_gated', 'b22p', 'iashm']
    if os.environ.get('FULLSTAT') == '1':   # t18_full.py: ungated full-library statistic (noise on the pre-gate rows)
        noise['lib_full'] = [np.load(f'{LD}/full_noise{i}.npz')['full'] for i in range(NSEG) if os.path.exists(f'{LD}/full_noise{i}.npz')]   # may be fewer segments (0..NF-1)
        assert all(os.path.exists(f'{LD}/full_noise{i}.npz') for i in range(len(noise['lib_full'])))
        Fi = load_inj(f'{LD}/full_inj_T*_*.npz', ['idx', 'full']); Fi = {k: v[np.isin(Fi['idx'], ci)] for k, v in Fi.items()}
        assert np.array_equal(Fi['idx'], B['idx']); injs['lib_full'] = Fi['full']; SCH = ['lib_full'] + SCH
    Tn = NSEG * len(S[0]['local']) * DT; out = {}
    for k in SCH:
        VA = [bins(np.asarray(a, np.float32)) for a in noise[k]]
        V, A = np.stack([v for v, _ in VA]), np.stack([a for _, a in VA])
        Tk = len(V) * len(S[0]['local']) * DT; pre = float(np.sort(V.ravel())[::-1][int(PRE_FAR * Tk)])
        x = np.asarray(injs[k], np.float64).copy(); x[x < -1e30] = -np.inf
        iv = x.max(1); ia = x.argmax(1)
        out[f'{k}_V'], out[f'{k}_A'], out[f'{k}_pre'], out[f'{k}_iv'], out[f'{k}_ia'] = V, A, pre, iv, ia
        log(k, 'pre', round(pre, 2), 'noise bins', int((V >= pre).sum()), 'inj >= pre', int((iv >= pre).sum()))
    np.savez(f'{OUT}/trig.npz', idx=B['idx'], sigma=B['sigma'], wimp=B['wimp'], e=B['e'], nseg=NSEG, Tn=Tn, th5=th5, sch=np.array(SCH), **out)
    np.savez(f'{OUT}/trig_ref.npz', inj_e5=Li['gate'], **{f'noise_e5_{i}': S[i]['gate'] for i in range(NSEG)})
    sys.exit(0)

TR = np.load(f'{OUT}/trig.npz'); SCH = [str(x) for x in TR['sch']]
SCHS = [x for x in os.environ.get('SCHS', '').split(',') if x]   # e.g. lib_full: rescore only these, files full_noise*/full_inj*
PFX = 'full_' if SCHS == ['lib_full'] else ''
if MODE in ('noise', 'inj') and SCHS:
    SCH = SCHS
# ---------------------------------------------------------------- reweighting
if MODE in ('noise', 'inj'):
    sys.path.insert(0, f'{PP}/ecc/scripts'); sys.path.insert(0, f'{PP}/pareto/scripts'); sys.path.insert(0, f'{PP}/precessing/scripts')
    sys.argv = ['t13_harness.py', 'noise', '0', '0']   # COUNT 0: builds the library globals, runs no segment
    import t13_harness as H
    import prod_filters as pf, pfw
    from ias_phase_marg import scores_phase_marg
    fw = H.fw; f = H.f; i0, L, N = H.i0, H.L, H.N
    BK, Q, WN, QH, J, R = H.BK, H.Q, H.WN, H.QH, H.J, H.R; BKC = np.ascontiguousarray(BK.conj())
    PBL = [tuple(int(x) for x in b.split('_')) for b in '2_0,2_1,2_2,3_1,3_2'.split(',')]
    PALL = [pf.prod_filters(*b) for b in PBL]; BANKS = [fw.load_bank(*b) for b in PBL]
    PRI = [np.load(f'{pfw.PPROJ}/cache/prior_BBH_{b[0]}_{b[1]}.npz')['logpi_nf0'] for b in PBL]
    P3 = np.concatenate(PALL); LP = 2 * np.concatenate(PRI).astype(np.float64); NT = len(P3)
    BOFF = np.cumsum([0] + [len(P) for P in PALL])
    P3C = np.ascontiguousarray(P3.reshape(-1, L).conj().T)
    log('library J', J, 'R', R, 'NE', WN.shape[2], 'templates', NT)
    REF = np.load(f'{OUT}/trig_ref.npz')

    def chi_rw(x, Ts):
        z2, cr = np.empty(len(Ts)), np.empty(len(Ts))
        for a, T in enumerate(Ts):
            c = np.cumsum(np.abs(T) ** 2); c /= c[-1]; e = np.searchsorted(c, np.arange(1, PB) / PB)
            zb = np.add.reduceat(x * T.conj(), np.r_[0, e]); z_ = zb.sum()
            z2[a] = abs(z_) ** 2; cr[a] = PB * np.sum(np.abs(zb - z_ / PB) ** 2) / (2 * PB - 2)
        return z2, cr

    def lib_rw(x):
        zt = BKC @ x
        Y = (zt @ QH).reshape(J, R); ov = np.abs(np.einsum('jr,jre->je', Y, WN))
        top = np.argsort(ov.ravel())[::-1][:NC]; jj, ee = np.divmod(top, WN.shape[2])
        cK = np.einsum('crk,cr->ck', Q[jj].conj(), WN[jj, :, ee]); Ts = cK.conj() @ BK
        Ts /= np.linalg.norm(Ts, axis=1, keepdims=True)
        z2, cr = chi_rw(x, Ts)
        return dict(z2=z2, cr=cr, e5=float((np.abs(zt[:5]) ** 2).sum()), fit=float(z2.max() / ov.max() ** 2))

    def bank_rw(x, Z3):
        x2 = np.abs(Z3[:, 0]) ** 2; top = np.argsort(x2)[::-1][:NC]
        z2, cr = chi_rw(x, P3[top, 0])
        return dict(z2=z2, cr=cr, s22p=float((x2 + LP).max()))

    def ias_rw(x, Z3):
        x6 = (np.abs(Z3) ** 2).sum(1); sc = np.full(NT, -np.inf)
        for b, bank in enumerate(BANKS):
            jj = np.nonzero(x6[BOFF[b]:BOFF[b + 1]] > 22.0)[0] + BOFF[b]
            if len(jj):
                sc[jj] = scores_phase_marg(bank, Z3[jj].astype(np.complex128), mode='marg') + LP[jj]
        top = np.argsort(sc)[::-1][:NC]; top = top[np.isfinite(sc[top])]
        if not len(top):
            return dict(z2=np.zeros(0), cr=np.zeros(0), pmmq=-np.inf, fit=1.0)
        Ts = np.einsum('cm,cmf->cf', Z3[top], P3[top]) / np.sqrt(x6[top])[:, None]
        z2, cr = chi_rw(x, Ts)
        return dict(z2=z2, cr=cr, pmmq=float(sc[top[0]]), fit=float(z2[0] / x6[top[0]]))

    def all_rw(x, keys):
        Z3 = (x @ P3C).reshape(NT, 3) if any(k in keys for k in ('b22p', 'iashm')) else None
        return {k: lib_rw(x) if k.startswith('lib') else (ias_rw(x, Z3) if k == 'iashm' else bank_rw(x, Z3)) for k in keys}

    def check(k, r, stored, e5):
        if k.startswith('lib'):
            assert close(r['e5'], e5) and r['fit'] > 0.999, (k, r['e5'], e5, r['fit'])
        elif k == 'b22p':
            assert close(r['s22p'], stored), (k, r['s22p'], stored)
        else:   # q1 PHI scored only templates near the window max: stored values far below threshold are lower bounds
            ok = close(r['pmmq'], stored) if stored >= 15 else r['pmmq'] >= stored - 0.05
            assert ok and r['fit'] > 0.999, (k, r['pmmq'], stored, r['fit'])

    def pack(rows):
        n = len(rows); z2 = np.full((n, NC), np.nan); cr = np.full((n, NC), np.nan)
        for a, (_, _, r) in enumerate(rows):
            z2[a, :len(r['z2'])] = r['z2']; cr[a, :len(r['cr'])] = r['cr']
        return dict(id=np.array([r[0] for r in rows], int), stat=np.array([r[1] for r in rows]), z2=z2, cr=cr)

if MODE == 'noise':
    S0, C = int(ARGV[2]), int(ARGV[3])
    for iseg in range(S0, min(S0 + C, NSEG)):
        path = f'{OUT}/{PFX}noise{iseg}.npz'
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        rows = {k: [] for k in SCH}; tests = {}
        for k in SCH:
            V, A, pre = TR[f'{k}_V'][iseg], TR[f'{k}_A'][iseg], float(TR[f'{k}_pre'])
            for b in np.nonzero(V >= pre)[0]:
                tests.setdefault(int(A[b]), []).append((k, int(b), float(V[b])))
        for t, lst in sorted(tests.items()):
            x = (n_fd * np.exp(2j * np.pi * (i0 + np.arange(L)) * (t / N))).astype(np.complex64)
            o = all_rw(x, [k for k, _, _ in lst])
            for k, b, v in lst:
                check(k, o[k], v, float(REF[f'noise_e5_{iseg}'][t]))
                rows[k].append((b, v, o[k]))
        np.savez(path + '.tmp.npz', **{f'{k}_{a}': v for k in SCH for a, v in pack(rows[k]).items()})
        os.replace(path + '.tmp.npz', path)
        log('noise', iseg, {k: len(v) for k, v in rows.items()})
elif MODE == 'inj':
    S0, C = int(ARGV[2]), int(ARGV[3])
    path = f'{OUT}/{PFX}inj{S0}.npz'
    idx = TR['idx']; rows = {k: [] for k in SCH}; SIG = {}
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    for a in range(S0, min(S0 + C, len(idx))):
        gidx = int(idx[a]); seed = 23 + gidx // 2000; i = gidx - (seed - 23) * 2000
        todo = [k for k in SCH if TR[f'{k}_iv'][a] >= float(TR[f'{k}_pre'])]
        if not todo:
            continue
        if seed not in SIG:
            z = np.load(f'{PP}/ecc/cache/sig_BBH_2_test_TP_pop_e0.4_f10_g0.1_n2000_s{seed}.npz'); Hs = z['W']
            rng = np.random.default_rng(7 + seed - 23); n = len(Hs)
            u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, fw.DT, n)
            SIG = {seed: (Hs, rho, tau0)}
        Hs, rho, tau0 = SIG[seed]
        r_ = np.random.default_rng(10 ** 6 + 10 ** 5 + gidx)
        n_fd = (r_.standard_normal(L) + 1j * r_.standard_normal(L)).astype(np.complex64)
        d = rho[i] * Hs[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        byt = {}
        for k in todo:
            byt.setdefault(int(TR[f'{k}_ia'][a]), []).append((k, float(TR[f'{k}_iv'][a])))
        for am, lst in byt.items():
            x = (d * np.exp(2j * np.pi * f * tm[am])).astype(np.complex64)
            o = all_rw(x, [k for k, _ in lst])
            for k, v in lst:
                check(k, o[k], v, float(REF['inj_e5'][a, am]))
                rows[k].append((a, v, o[k]))
        if a % 50 == 0:
            log('inj', a)
    np.savez(path + '.tmp.npz', **{f'{k}_{q}': v for k in SCH for q, v in pack(rows[k]).items()}); os.replace(path + '.tmp.npz', path)
    log('inj done', S0)
elif MODE == 'analyze':
    nseg = int(TR['nseg']); Tn = float(TR['Tn']); w = TR['sigma'] ** 3 * TR['wimp']; e = TR['e']
    EXCL = [int(x) for x in os.environ.get('EXCL', '').split(',') if x]; w = np.where(np.isin(TR['idx'], EXCL), 0.0, w)   # 2562: TEOB artifact (t13_vt)
    def pen(z2, cr):
        return np.nan_to_num(np.nanmax(z2, 1) - np.nanmax(z2 * g_of(cr) ** 2, 1))
    NBv, DIv, CR = {}, {}, {}
    IQ0 = [np.load(fn) for fn in sorted(glob.glob(f'{OUT}/inj[0-9]*.npz'))]; IQF = [np.load(fn) for fn in sorted(glob.glob(f'{OUT}/full_inj[0-9]*.npz'))]
    for k in SCH:
        IQ = IQF if k == 'lib_full' else IQ0; NPF = 'full_' if k == 'lib_full' else ''
        V = TR[f'{k}_V']; Vc = V.copy(); crn = []; pre = float(TR[f'{k}_pre'])
        for i in range(len(V)):
            q = np.load(f'{OUT}/{NPF}noise{i}.npz')
            assert len(q[f'{k}_id']) == int((V[i] >= pre).sum()), (k, i)
            if len(q[f'{k}_id']):
                Vc[i, q[f'{k}_id']] = V[i, q[f'{k}_id']] - pen(q[f'{k}_z2'], q[f'{k}_cr'])
                crn.append(q[f'{k}_cr'][np.arange(len(q[f'{k}_id'])), np.nanargmax(q[f'{k}_z2'], 1)])
        NBv[k], NBv[k + '+chi2'] = V, Vc
        v = TR[f'{k}_iv'].copy(); cri = np.full(len(v), np.nan); vc = v.copy()
        for q in IQ:
            if len(q[f'{k}_id']):
                vc[q[f'{k}_id']] = v[q[f'{k}_id']] - pen(q[f'{k}_z2'], q[f'{k}_cr'])
                cri[q[f'{k}_id']] = q[f'{k}_cr'][np.arange(len(q[f'{k}_id'])), np.nanargmax(q[f'{k}_z2'], 1)]
        need = v >= pre; assert np.isfinite(cri[need]).all(), (k, int(need.sum()), int(np.isfinite(cri[need]).sum()))
        DIv[k], DIv[k + '+chi2'] = v, vc
        CR[k] = dict(noise_median=float(np.median(np.concatenate(crn))), inj_median=float(np.median(cri[np.isfinite(cri)])))
    masks = {'all': np.ones(len(w)), 'e>0.3': (e >= 0.3).astype(float)}
    def vt(k, si, ii, m):   # schemes with fewer noise segments (lib_full: 0..nk-1) resample them as si % nk
        sk = si % len(NBv[k]); bb = np.sort(NBv[k][sk].ravel())[::-1]
        return np.array([np.sum(w[ii] * m[ii] * (DIv[k][ii] > bb[int(f_ * len(sk) * Tn / nseg)])) for f_ in FARS])
    thr = {k: np.sort(v.ravel())[::-1][[int(f_ * Tn * len(v) / nseg) for f_ in FARS]] for k, v in NBv.items()}
    res_nseg = {k: len(v) for k, v in NBv.items()}
    for k in SCH:
        pre = float(TR[f'{k}_pre'])
        print(f'{k:10s} pre {pre:6.2f}  thr no-chi2 {np.round(thr[k], 2)}  chi2 {np.round(thr[k + "+chi2"], 2)}  chi2r median noise '
              f'{CR[k]["noise_median"]:.2f} inj {CR[k]["inj_median"]:.2f}')
        assert thr[k + '+chi2'][0] > pre   # injections below pre (not rescored) cannot pass any chi2 threshold
    assert thr['iashm+chi2'][0] > 7.6 + 5.9   # BBH_2 PHICUT bound of the phase-marginalized noise background (as q15)
    keys = list(NBv); a_s, a_i = np.arange(nseg), np.arange(len(w))
    res = dict(tagh=TAGH, fars=FARS, T_noise=Tn, nseg_scheme=res_nseg, n_inj=len(w), chi2r=CR, thresholds={k: v.tolist() for k, v in thr.items()}, ratio={})
    rng = np.random.default_rng(0); idx = [(rng.integers(0, nseg, nseg), rng.integers(0, len(w), len(w))) for _ in range(300)]
    for mk, m in masks.items():
        V0 = {k: vt(k, a_s, a_i, m) for k in keys}; Bt = {k: np.array([vt(k, si, ii, m) for si, ii in idx]) for k in keys}
        for a, b in [(k + s, ref) for ref in ('b22p+chi2', 'b22p') for k in SCH for s in ('', '+chi2')]:
            pt = V0[a] / V0[b]; sd = (Bt[a] / Bt[b]).std(0)
            res['ratio'][f'{a} / {b}|{mk}'] = dict(point=pt.tolist(), std=sd.tolist(), n=int(m.sum()))
            print(f'  {mk:6s} {a + " / " + b:28s} ' + ' '.join(f'{x:.3f}' for x in pt) + '  +- ' + ' '.join(f'{x:.3f}' for x in sd))
    res['excl'] = EXCL
    json.dump(res, open(f'{PP}/ecc/results/t15_chi2_{TAGH}' + ('_x' if EXCL else '') + '.json', 'w'), indent=1)
