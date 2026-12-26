"""Q15: power chi^2 signal-consistency test (as q14_chi2.py; spec nsbh/CHI2_BBH_SPEC.md) for the eccentric comparison of
q5_vt_ecc.py, on the SAME noise (400 segments, rng 5000+iseg) and injections (ecc e5/e7 harness sets).
Schemes (triggers exactly as q5): lib_full (E library, mlr on the injection pre-gate), lib_gated (E5 gate 1e-3 -> LOCAL 64),
b22p ((2,2) bank with template prior), iashm (phase-marginalized IAS-HM with prior, pmmq; where computed).
Candidates and chi^2 as q14 (NC = 20, 16 equal-power bins; library candidates = best (point, draw) pairs, the draws being
orientation x mean-anomaly grid index). Only injections whose statistic reaches the scheme's pre-threshold (noise FAR 0.1 per s)
are rescored; the others stay below every chi^2 threshold (asserted in analyze).
Env: IB (2 | 4), INJ (E | H).  Modes: trig | noise S C | inj S C | analyze.
Usage (any cwd): IB=2 INJ=E python q15_chi2_ecc.py MODE [...] -> pareto/results/chi2_ecc_BBH<IB>_<INJ>/"""
import os, sys, glob, json, time
import numpy as np
IB, INJ = int(os.environ['IB']), os.environ['INJ']
MODE = sys.argv[1]; ARGV = list(sys.argv)
PP = '@RUNS@'
E0 = f'{PP}/ecc/results'
ENV = {4: dict(E_POOL='pool_BBH_4_E_bE_pop_e0.4_n10000_K120_nl16.npz', E_K='80', E_R='10'),
       2: dict(E_POOL='pool_BBH_2_E_bE_pop_e0.4_n10000_K160_nl16.npz', E_K='150', E_R='8')}[IB]
os.environ.update(IB=str(IB), POP='1', NE='512', LIB='E', **ENV)
LIBD = {(4, 'E'): 'e5_E', (4, 'H'): 'e7_E', (2, 'E'): 'e7_BBH2_E', (2, 'H'): 'e7_BBH2_E'}[(IB, INJ)]
C22D = {(4, 'E'): 'e5_C22', (4, 'H'): 'e7_C22', (2, 'E'): 'e7_BBH2_C22', (2, 'H'): 'e7_BBH2_C22'}[(IB, INJ)]
BR = f'{PP}/pareto/results' + ('' if IB == 4 else f'/BBH{IB}')
PHD = f'{PP}/pareto/results_phi' if IB == 4 else f'{PP}/pareto/results/BBH{IB}_phi'
OUT = f'{PP}/pareto/results/chi2_ecc_BBH{IB}_{INJ}'; os.makedirs(OUT, exist_ok=True)
PB, NC, PRE_FAR, BIN, MI, DT, FARS, NSEG = 16, 20, 0.1, 256, 2, 1 / 2048, [1e-2, 3e-3, 1e-3], 400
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

# ---------------------------------------------------------------- triggers (q5 definitions)
if MODE == 'trig':
    Li = load_inj(f'{E0}/{LIBD}/inj_{INJ}_*.npz', ['idx', 'rho', 'e', 'gate', 'x1', 'mlr', 'local'])
    Ci = load_inj(f'{E0}/{C22D}/inj_{INJ}_*.npz', ['idx'])
    B = load_inj(f'{BR}/inj_bank_{INJ}*/inj_*.npz', ['idx', 'rho', 'sigma', 'wimp', 'e', 's22p', 'pmm'])
    ci = np.array(sorted(set(B['idx'].tolist()) & set(Li['idx'].tolist()) & set(Ci['idx'].tolist())))   # as q5
    Li = {k: v[np.isin(Li['idx'], ci)] for k, v in Li.items()}; B = {k: v[np.isin(B['idx'], ci)] for k, v in B.items()}
    assert np.array_equal(Li['idx'], B['idx']) and np.allclose(Li['rho'], B['rho']) and np.allclose(Li['e'], B['e'])
    S = [np.load(f'{E0}/{LIBD}/noise_seg{i}.npz') for i in range(NSEG)]
    Bk = [np.load(f'{BR}/noise_bank/seg{i}.npz') for i in range(NSEG)]
    x1q = float(np.quantile(np.concatenate([s['x1'] for s in S]), 1 - 0.015))
    g5 = [s['gate'][:, 0].astype(np.float32) for s in S]; th5 = float(np.quantile(np.concatenate(g5), 1 - 1e-3))
    ipre = (Li['gate'][:, :, 0] > 21.16) | (Li['x1'] >= x1q); gi = Li['gate'][:, :, 0] >= th5
    noise = {'lib_full': [s['mlr'] for s in S], 'lib_gated': [np.where(g >= th5, s['local'][:, MI], -np.inf) for s, g in zip(S, g5)],
             'b22p': [b['s22p'] for b in Bk]}
    injs = {'lib_full': np.where(ipre, Li['mlr'], -np.inf), 'lib_gated': np.where(gi, Li['local'][:, :, MI], -np.inf), 'b22p': B['s22p']}
    SCH = ['lib_full', 'lib_gated', 'b22p']
    if 'pmm' in B:   # phase-marginalized IAS-HM: 'mid' rerun windows, 'low' -> -inf, 'loud' -> NaN (rescored in inj mode)
        SCH.append('iashm')
        import phi_merge
        noise['iashm'] = [phi_merge.phi_noise(IB, i)['pmmq'] for i in range(NSEG)]
        pq = np.full(B['pmm'].shape, np.nan, np.float32); known = np.zeros(len(pq), bool)
        for d in sorted(glob.glob(f'{PHD}/inj_bank_{INJ}*')):
            z = np.load(f'{PP}/pareto/cache/phi_sel/BBH{IB}_{d.split("inj_bank_")[1]}.npz')
            pos = np.searchsorted(B['idx'], z['idx']); ok = (pos < len(pq)) & (B['idx'][np.minimum(pos, len(pq) - 1)] == z['idx'])
            lo = z['low'] & ok; pq[pos[lo]] = -np.inf; known[pos[lo]] = True
            for fn in glob.glob(f'{d}/inj_*.npz'):
                q = np.load(fn); p_ = np.searchsorted(B['idx'], q['idx']); m = (p_ < len(pq)) & (B['idx'][np.minimum(p_, len(pq) - 1)] == q['idx'])
                pq[p_[m]] = q['pmmq'][m]; known[p_[m]] = True
        injs['iashm'] = pq   # NaN rows: loud
        _, amq = phi_merge.phi_inj(IB, INJ, B['idx'])        # q5 values: max over windows must agree where not loud
        nl = ~np.isnan(pq[:, 0]); assert np.allclose(np.nan_to_num(pq[nl].max(1), neginf=-1e9), np.nan_to_num(amq[nl], neginf=-1e9))
    Tn = NSEG * len(S[0]['mlr']) * DT; out = {}
    for k in SCH:
        VA = [bins(np.asarray(a, np.float32)) for a in noise[k]]
        V, A = np.stack([v for v, _ in VA]), np.stack([a for _, a in VA])
        pre = float(np.sort(V.ravel())[::-1][int(PRE_FAR * Tn)])
        if not np.isfinite(pre):
            pre = float(V[np.isfinite(V)].min())
        x = np.nan_to_num(injs[k], nan=-np.inf); x[x < -1e30] = -np.inf
        iv = np.where(np.isnan(injs[k][:, 0]), np.nan, x.max(1)); ia = x.argmax(1)
        if k == 'iashm':
            loud = np.isnan(iv); ia[loud] = B['pmm'][loud].argmax(1)
        out[f'{k}_V'], out[f'{k}_A'], out[f'{k}_pre'], out[f'{k}_iv'], out[f'{k}_ia'] = V, A, pre, iv, ia
        log(k, 'pre', round(pre, 2), 'noise bins', int((V >= pre).sum()), 'inj >= pre', int((iv >= pre).sum()), 'loud', int(np.isnan(iv).sum()))
    np.savez(f'{OUT}/trig.npz', idx=B['idx'], sigma=B['sigma'], wimp=B['wimp'], nseg=NSEG, Tn=Tn, sch=np.array(SCH), **out)
    np.savez(f'{OUT}/trig_ref.npz', inj_e5=Li['gate'][:, :, 0], **{f'noise_e5_{i}': S[i]['gate'][:, 0] for i in range(NSEG)})
    sys.exit(0)

TR = np.load(f'{OUT}/trig.npz'); SCH = [str(x) for x in TR['sch']]
# ---------------------------------------------------------------- reweighting
if MODE in ('noise', 'inj'):
    sys.path.insert(0, f'{PP}/ecc/scripts'); sys.path.insert(0, f'{PP}/pareto/scripts'); sys.path.insert(0, f'{PP}/precessing/scripts')
    os.chdir(f'{PP}/ecc/scripts')
    sys.argv = ['e7_harness.py', 'noise', '0', '0']   # noise with COUNT 0: builds the library globals, runs no segment, writes nothing new
    import e7_harness as H7
    import esw, prod_filters as pf
    from ias_phase_marg import scores_phase_marg
    fw = H7.fw; f = H7.f; i0, L, N = H7.i0, H7.L, H7.N
    BK, Q, WN, QH, J, R = H7.BK, H7.Q, H7.WN, H7.QH, H7.J, H7.R; BKC = np.ascontiguousarray(BK.conj())
    Q = Q.reshape(J, R, -1)
    PDEF = {2: '2_0,2_1,2_2,3_1,3_2', 4: '3_1,3_2,4_1,4_2,5_1,5_2'}
    PBL = [tuple(int(x) for x in b.split('_')) for b in PDEF[IB].split(',')]
    PALL = [pf.prod_filters(*b) for b in PBL]; BANKS = [fw.load_bank(*b) for b in PBL]
    import pfw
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
        path = f'{OUT}/noise{iseg}.npz'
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
    path = f'{OUT}/inj{S0}.npz'
    esw.pfw.POP = True
    idx = TR['idx']; rows = {k: [] for k in SCH}; SIG = {}
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    for a in range(S0, min(S0 + C, len(idx))):
        gidx = int(idx[a]); seed = 23 + gidx // 4000; i = gidx - (seed - 23) * 4000
        todo = [k for k in SCH if np.isnan(TR[f'{k}_iv'][a]) or TR[f'{k}_iv'][a] >= float(TR[f'{k}_pre'])]
        if not todo:
            continue
        if seed not in SIG:
            H, sh, rh, eh = esw.cached_signals(IB, 'test', 4000, seed, INJ)
            rng = np.random.default_rng(7 + seed - 23); n = len(H)
            u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, fw.DT, n)
            SIG = {seed: (H, rho, tau0)}
        H, rho, tau0 = SIG[seed]
        r_ = np.random.default_rng(10 ** 6 + gidx)
        n_fd = (r_.standard_normal(L) + 1j * r_.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        byt = {}
        if 'iashm' in todo and np.isnan(TR['iashm_iv'][a]):   # loud: IAS-HM at the as-released trigger +-3 samples, keep the max
            best = None
            for am in range(max(0, int(TR['iashm_ia'][a]) - 3), min(2 * Mw + 1, int(TR['iashm_ia'][a]) + 4)):
                x = (d * np.exp(2j * np.pi * f * tm[am])).astype(np.complex64)
                r = all_rw(x, ['iashm'])['iashm']
                if best is None or r['pmmq'] > best['pmmq']:
                    best = r
            assert best['fit'] > 0.999
            rows['iashm'].append((a, best['pmmq'], best)); todo.remove('iashm')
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
    nseg = int(TR['nseg']); Tn = float(TR['Tn']); w = TR['sigma'] ** 3 * TR['wimp']
    def pen(z2, cr):
        return np.nan_to_num(np.nanmax(z2, 1) - np.nanmax(z2 * g_of(cr) ** 2, 1))
    NBv, DIv, CR = {}, {}, {}
    IF = sorted(glob.glob(f'{OUT}/inj[0-9]*.npz')); IQ = [np.load(fn) for fn in IF]
    for k in SCH:
        V = TR[f'{k}_V']; Vc = V.copy(); crn = []; pre = float(TR[f'{k}_pre'])
        for i in range(nseg):
            q = np.load(f'{OUT}/noise{i}.npz')
            assert len(q[f'{k}_id']) == int((V[i] >= pre).sum()), (k, i)
            if len(q[f'{k}_id']):
                Vc[i, q[f'{k}_id']] = V[i, q[f'{k}_id']] - pen(q[f'{k}_z2'], q[f'{k}_cr'])
                crn.append(q[f'{k}_cr'][np.arange(len(q[f'{k}_id'])), np.nanargmax(q[f'{k}_z2'], 1)])
        NBv[k], NBv[k + '+chi2'] = V, Vc
        v = TR[f'{k}_iv'].copy(); cri = np.full(len(v), np.nan)
        for q in IQ:
            nn = np.isnan(v[q[f'{k}_id']]); v[q[f'{k}_id'][nn]] = q[f'{k}_stat'][nn]
        assert not np.isnan(v).any(), k
        vc = v.copy()
        for q in IQ:
            if len(q[f'{k}_id']):
                vc[q[f'{k}_id']] = v[q[f'{k}_id']] - pen(q[f'{k}_z2'], q[f'{k}_cr'])
                cri[q[f'{k}_id']] = q[f'{k}_cr'][np.arange(len(q[f'{k}_id'])), np.nanargmax(q[f'{k}_z2'], 1)]
        need = v >= pre; assert np.isfinite(cri[need]).all(), (k, int(need.sum()), int(np.isfinite(cri[need]).sum()))
        DIv[k], DIv[k + '+chi2'] = v, vc
        CR[k] = dict(noise_median=float(np.median(np.concatenate(crn))), inj_median=float(np.median(cri[np.isfinite(cri)])))
    def vt(k, si, ii):
        bb = np.sort(NBv[k][si].ravel())[::-1]
        return np.array([np.sum(w[ii] * (DIv[k][ii] > bb[int(f_ * len(si) * Tn / nseg)])) for f_ in FARS])
    thr = {k: np.sort(v.ravel())[::-1][[int(f_ * Tn) for f_ in FARS]] for k, v in NBv.items()}
    CUTB = {2: 7.6 + 5.9, 4: 8.5 + 5.9}[IB]
    if 'iashm' in SCH:
        print(f'iashm: PHICUT bound {CUTB:.1f}; chi2 thresholds {np.round(thr["iashm+chi2"], 2)}')
        assert thr['iashm+chi2'][0] > CUTB
    for k in SCH:
        pre = float(TR[f'{k}_pre'])
        print(f'{k:10s} pre {pre:6.2f}  thr no-chi2 {np.round(thr[k], 2)}  chi2 {np.round(thr[k + "+chi2"], 2)}  chi2r median noise '
              f'{CR[k]["noise_median"]:.2f} inj {CR[k]["inj_median"]:.2f}')
        assert thr[k + '+chi2'][0] > pre   # injections below pre (not rescored) cannot pass any chi2 threshold
    keys = list(NBv); a_s, a_i = np.arange(nseg), np.arange(len(w))
    V0 = {k: vt(k, a_s, a_i) for k in keys}
    rng = np.random.default_rng(0); Bt = {k: [] for k in keys}
    for _ in range(300):
        si = rng.integers(0, nseg, nseg); ii = rng.integers(0, len(w), len(w))
        for k in keys:
            Bt[k].append(vt(k, si, ii))
    Bt = {k: np.array(v) for k, v in Bt.items()}
    res = dict(IB=IB, inj=INJ, fars=FARS, T_noise=Tn, n_inj=len(w), chi2r=CR, thresholds={k: v.tolist() for k, v in thr.items()}, ratio={})
    PAIRS = [(k + s, ref) for ref in ('b22p+chi2', 'b22p') for k in SCH for s in ('', '+chi2')]
    for a, b in PAIRS:
        pt = V0[a] / V0[b]; sd = (Bt[a] / Bt[b]).std(0)
        res['ratio'][f'{a} / {b}'] = dict(point=pt.tolist(), std=sd.tolist())
        print(f'  {a + " / " + b:28s} ' + ' '.join(f'{x:.3f}' for x in pt) + '  +- ' + ' '.join(f'{x:.3f}' for x in sd))
    q5 = json.load(open(f'{PP}/pareto/results/vt_ecc_BBH{IB}_{INJ}.json'))['ratio_b22p']
    for k, k5 in [('lib_full', 'E_full'), ('lib_gated', 'E_gated'), ('iashm', 'iashm_phimarg')]:
        if k in SCH and f'{k5}|all' in q5:
            assert np.allclose(res['ratio'][f'{k} / b22p']['point'], q5[f'{k5}|all']['point']), (k, res['ratio'][f'{k} / b22p']['point'], q5[f'{k5}|all']['point'])
    print('no-chi2 ratios reproduce q5')
    json.dump(res, open(f'{PP}/pareto/results/vt_chi2_ecc_BBH{IB}_{INJ}.json', 'w'), indent=1)
