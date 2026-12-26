"""Q14: post-hoc power chi^2 signal-consistency test (PyCBC style, spec nsbh/CHI2_BBH_SPEC.md, reference
nsbh/scripts/n17_chisq_trig.py) for the BBH precessing (P_pop) comparison of q4, on the SAME noise and injections.
Schemes (triggers exactly as q4): lib_full (mlr, injection pre-gate), lib_gated (E5 gate 1e-3 -> LOCAL m=64),
b22p / b22 ((2,2) bank with / without template prior), iashm (phase-marginalized IAS-HM with prior, pmmq; q1 PHI=1).
At a trigger sample t, x(f) = d(f) exp(2 pi i f t) (harness convention). NC = 20 candidate templates:
  library: best (point j, extrinsic draw e) pairs by |overlap| over all J, T = (sum_r conj(Q_jr) WN_jre) . B;
  bank: largest |z_j|^2 (2,2) filters; IAS-HM: best templates by their phase-marginalized score + 2 log prior
  (x6 > 22), T = sum_m Z_m P_m / sqrt(x6) (unconstrained ML mode amplitudes).
Per candidate: p = 16 equal-|T|^2 bins, chi2r = p sum_b |z_b - z/p|^2 / (2p - 2), g = newsnr factor.
Penalty D = max_c |z_c|^2 - max_c |z_c|^2 g_c^2; reweighted statistic = statistic - D (b22: = newsnr^2).
Noise: per 256-sample bin, arg-max sample of each scheme; only bins above its FAR-0.1 threshold are reweighted.
Modes: trig | noise S C | inj S C | analyze.   Env: IB (7), as q4 (PS/RR/KB set below per region).
Usage (cwd precessing/scripts): IB=7 python q14_chi2.py MODE [...] -> pareto/results/chi2_BBH<IB>/"""
import os, sys, glob, json, time
import numpy as np
from scipy.special import logsumexp
IB = int(os.environ.get('IB', 7))
CFG = {2: dict(run='p3_BBH2_P_pop', PS='n24000_K100_no48', RR=8, KB=100, head='SUB'),
       4: dict(run='p3_BBH4_P_pop', PS='n24000_K100_no48', RR=8, KB=60, head='E5'),
       7: dict(run='p3_P_pop', PS='n6000_K100_no48', RR=5, KB=60, head='E5')}[IB]
os.environ.update(IB=str(IB), POP='1', PS=CFG['PS'], RR=str(CFG['RR']), KB=str(CFG['KB']), PBANKS='7_0')
if CFG['head'] == 'SUB':
    os.environ['SUB'] = '1'
MODE = sys.argv[1]; ARGV = list(sys.argv)
PP = '@RUNS@'
sys.path.insert(0, f'{PP}/precessing/scripts'); sys.path.insert(0, f'{PP}/pareto/scripts')
R_ = f'{PP}/precessing/results/{CFG["run"]}'
BR = f'{PP}/pareto/results' + ('' if IB == 4 else f'/BBH{IB}')
PHD = f'{PP}/pareto/results_phi' if IB == 4 else f'{PP}/pareto/results/BBH{IB}_phi'
OUT = f'{PP}/pareto/results/chi2_BBH{IB}'; os.makedirs(OUT, exist_ok=True)
PB, NC, PRE_FAR, BIN, MI, DT, FARS = 16, 20, 0.1, 256, 3, 1 / 2048, [1e-2, 3e-3, 1e-3]
SCH = ['lib_full', 'lib_gated', 'b22p', 'b22', 'iashm']
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
def g_of(c):
    return np.where(c <= 1, 1.0, ((1 + c ** 3) / 2) ** (-1 / 6))
def close(a, b):
    return abs(a - b) < 2e-3 * abs(b) + 0.05

# ---------------------------------------------------------------- triggers (q4 definitions)
def load_q4():
    nseg = len(glob.glob(f'{R_}/noise_seg*.npz'))
    S = [np.load(f'{R_}/noise_seg{i}.npz') for i in range(nseg)]
    Bk = [np.load(f'{BR}/noise_bank/seg{i}.npz') for i in range(nseg)]
    Ph = [np.load(f'{PHD}/noise_bank/seg{i}.npz') for i in range(nseg)]
    I = [np.load(f) for f in glob.glob(f'{R_}/inj_*.npz')]
    inj = {k: np.concatenate([q[k] for q in I]) for k in I[0].files}
    o = np.argsort(inj['idx']); inj = {k: v[o] for k, v in inj.items()}
    IBK = [np.load(f) for f in glob.glob(f'{BR}/inj_bank_P/inj_*.npz')]
    ib = {k: np.concatenate([q[k] for q in IBK]) for k in IBK[0].files}
    o = np.argsort(ib['idx']); ib = {k: v[o] for k, v in ib.items()}
    assert np.array_equal(ib['idx'], inj['idx']) and np.allclose(ib['rho'], inj['rho'])
    import phi_merge
    if IB == 7:   # BBH_7 P was rerun on all injections
        IPH = [np.load(f) for f in glob.glob(f'{PHD}/inj_bank_P/inj_*.npz')]
        ph = {k: np.concatenate([q[k] for q in IPH]) for k in ('idx', 'pmmq')}; o = np.argsort(ph['idx']); ph = {k: v[o] for k, v in ph.items()}
        assert np.array_equal(ph['idx'], inj['idx'])
        pmmq_i = ph['pmmq']
    else:   # BBH_2/4 (q12_phi_sel): 'mid' rerun windows; 'low' -> -inf (never detected); 'loud' -> NaN, rescored in inj mode
        z = np.load(f'{PP}/pareto/cache/phi_sel/BBH{IB}_P.npz'); pos = np.searchsorted(inj['idx'], z['idx'])
        pmmq_i = np.full(inj['pmm'].shape, -np.inf, np.float32); pmmq_i[pos[z['loud']]] = np.nan
        for fn in glob.glob(f'{PHD}/inj_bank_P/inj_*.npz'):
            q = np.load(fn); pmmq_i[np.searchsorted(inj['idx'], q['idx'])] = q['pmmq']
        assert int(np.isnan(pmmq_i[:, 0]).sum()) == int(z['loud'].sum())
    return nseg, S, Bk, Ph, inj, ib, pmmq_i

def bins(a):
    a = a.reshape(-1, BIN); return a.max(1), a.argmax(1) + np.arange(a.shape[0]) * BIN

if MODE == 'trig':
    nseg, S, Bk, Ph, inj, ib, pmmq_i = load_q4()
    import pmsl, pfw
    z = np.load(f'{pfw.PPROJ}/cache/pool_BBH_{IB}_P_{CFG["PS"]}.npz')
    BS = '' if IB == 7 else f'_BBH{IB}'
    lib = np.load(f'{pfw.PPROJ}/results/p2y{BS}_lib_P_{CFG["PS"]}_K{CFG["KB"]}_r{CFG["RR"]}_theta0.95.npy')
    Q, _, _ = pmsl.compress(pmsl.modes_from_pool(z['C'][lib][:, :, :CFG['KB']], z['iota'], z['phi']), CFG['RR'])
    NB = np.argsort(-np.abs(Q[:, 0] @ Q[:, 0].conj().T), axis=1)[:, :64]; del Q, z
    L = inj['L'].astype(np.float32)
    loc_i = 2 * logsumexp(np.take_along_axis(L, NB[inj['j1'].astype(int)], axis=2), axis=2); del L
    cat = lambda k: np.concatenate([s[k] for s in S])
    x1q = float(np.quantile(cat('x1'), 1 - 0.015))
    ipre = (inj['gate'][:, :, 0] > 21.16) | (inj['x1'] >= x1q)
    if 'sub' in S[0].files:
        ipre |= inj['sub'] >= float(np.quantile(cat('sub'), 1 - 0.015))
    kind = CFG['head']
    gn_all = cat('sub') if kind == 'SUB' else cat('gate')[:, 0].astype(np.float32)
    th = float(np.quantile(gn_all, 1 - 1e-3))
    noise = {'lib_full': [s['mlr'] for s in S],
             'lib_gated': [np.where((s['sub'] if kind == 'SUB' else s['gate'][:, 0].astype(np.float32)) >= th, s['local'][:, MI], -np.inf) for s in S],
             'b22p': [b['s22p'] for b in Bk], 'b22': [b['s22'] for b in Bk], 'iashm': [p['pmmq'] for p in Ph]}
    gi = (inj['sub'] if kind == 'SUB' else inj['gate'][:, :, 0]) >= th
    injs = {'lib_full': np.where(ipre, inj['mlr'], -np.inf), 'lib_gated': np.where(gi, loc_i, -np.inf),
            'b22p': ib['s22p'], 'b22': ib['s22'], 'iashm': pmmq_i}
    loud = np.isnan(pmmq_i[:, 0])
    Tn = nseg * len(S[0]['mlr']) * DT; out = {}
    for k in SCH:
        VA = [bins(np.asarray(a, np.float32)) for a in noise[k]]
        V, A = np.stack([v for v, _ in VA]), np.stack([a for _, a in VA])
        pre = float(np.sort(V.ravel())[::-1][int(PRE_FAR * Tn)])
        if not np.isfinite(pre):   # IAS-HM noise with PHICUT: fewer finite bins than FAR 0.1 -> test every finite bin
            pre = float(V[np.isfinite(V)].min())
        out[f'{k}_V'], out[f'{k}_A'], out[f'{k}_pre'] = V, A, pre
        iv = np.where(np.isnan(injs[k][:, 0]), np.nan, np.nan_to_num(injs[k], nan=-np.inf).max(1))
        ia = np.nan_to_num(injs[k], nan=-np.inf).argmax(1)
        if k == 'iashm' and loud.any():   # loud: trigger searched in inj mode around the as-released IAS-HM trigger
            ia[loud] = inj['pmm'][loud].argmax(1)
        out[f'{k}_iv'], out[f'{k}_ia'] = iv, ia
        log(k, 'pre-threshold', round(pre, 2), 'noise bins to test', int((V >= pre).sum()), 'inj finite', int(np.isfinite(iv).sum()), 'loud (rescore)', int(np.isnan(iv).sum()))
    np.savez(f'{OUT}/trig.npz', idx=inj['idx'], nseg=nseg, Tn=Tn, gate_e5_noise_ref=0, **out)
    # references for the asserts: stored E5 at the library triggers
    np.savez(f'{OUT}/trig_ref.npz', inj_e5=inj['gate'][:, :, 0], **{f'noise_e5_{i}': S[i]['gate'][:, 0] for i in range(nseg)})
    sys.exit(0)

# ---------------------------------------------------------------- reweighting (library, banks, data)
if MODE in ('noise', 'inj'):
    import pfw, prod_filters as pf
    sys.argv = ['p3_harness.py', 'P', 'maxj', '0', '0']   # maxj with COUNT 0 runs no harness mode and writes nothing (any unknown mode falls into the inj branch and overwrites inj_<START>.npz)
    import p3_harness as H3     # library, basis, extrinsic draws exactly as the harness (no harness mode runs)
    from ias_phase_marg import scores_phase_marg
    fw = pfw.fw; f = H3.f; i0, L, N = H3.i0, H3.L, H3.N
    BK, Q, WN, QH, J, R = H3.BK, H3.Q, H3.WN, H3.QH, H3.J, H3.R; BKC = np.ascontiguousarray(BK.conj())
    PDEF = {2: '2_0,2_1,2_2,3_1,3_2', 4: '3_1,3_2,4_1,4_2,5_1,5_2', 7: '6_0,6_1,6_2,7_0,7_1,8_0,8_1'}
    PBL = [tuple(int(x) for x in b.split('_')) for b in PDEF[IB].split(',')]
    PALL = [pf.prod_filters(*b) for b in PBL]; BANKS = [fw.load_bank(*b) for b in PBL]
    PRI = [np.load(f'{pfw.PPROJ}/cache/prior_BBH_{b[0]}_{b[1]}.npz')['logpi_nf0'] for b in PBL]
    P3 = np.concatenate(PALL); LP = 2 * np.concatenate(PRI).astype(np.float64); NT = len(P3)
    BOFF = np.cumsum([0] + [len(P) for P in PALL])
    P3C = np.ascontiguousarray(P3.reshape(-1, L).conj().T)          # L x 3 NT
    log('library J', J, 'templates', NT)
    TR = np.load(f'{OUT}/trig.npz'); REF = np.load(f'{OUT}/trig_ref.npz')

    def chi_rw(x, Ts):
        """x (L,), Ts (n, L) unit templates -> |z|^2 (n,), chi2r (n,)."""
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
        return dict(z2=z2, cr=cr, e5=float((np.abs(zt[:5]) ** 2).sum()))

    def bank_rw(x, Z3):
        x2 = np.abs(Z3[:, 0]) ** 2; top = np.argsort(x2)[::-1][:NC]
        z2, cr = chi_rw(x, P3[top, 0])
        return dict(z2=z2, cr=cr, lp=LP[top], s22=float(x2.max()), s22p=float((x2 + LP).max()))

    def ias_rw(x, Z3):
        x6 = (np.abs(Z3) ** 2).sum(1); sc = np.full(NT, -np.inf)
        for b, bank in enumerate(BANKS):
            jj = np.nonzero(x6[BOFF[b]:BOFF[b + 1]] > 22.0)[0] + BOFF[b]
            if len(jj):
                sc[jj] = scores_phase_marg(bank, Z3[jj].astype(np.complex128), mode='marg') + LP[jj]
        top = np.argsort(sc)[::-1][:NC]; top = top[np.isfinite(sc[top])]
        if not len(top):
            return dict(z2=np.zeros(0), cr=np.zeros(0), sc=np.zeros(0), pmmq=-np.inf, fit=0.0)
        Ts = np.einsum('cm,cmf->cf', Z3[top], P3[top]) / np.sqrt(x6[top])[:, None]
        z2, cr = chi_rw(x, Ts)
        return dict(z2=z2, cr=cr, sc=sc[top], pmmq=float(sc[top[0]]), fit=float(z2[0] / x6[top[0]]))

    def all_rw(x, keys):
        Z3 = (x @ P3C).reshape(NT, 3) if any(k in keys for k in ('b22p', 'b22', 'iashm')) else None
        o = {}
        for k in keys:
            o[k] = lib_rw(x) if k.startswith('lib') else (ias_rw(x, Z3) if k == 'iashm' else bank_rw(x, Z3))
        return o

    def check(k, r, stored, e5=None):
        if k.startswith('lib'):
            assert close(r['e5'], e5), (k, r['e5'], e5)
        elif k == 'b22':
            assert close(r['s22'], stored), (k, r['s22'], stored)
        elif k == 'b22p':
            assert close(r['s22p'], stored), (k, r['s22p'], stored)
        else:
            # q1 PHI scored only templates with sc >= window max - 12 (and above PHICUT): stored values far below the
            # thresholds (~20) are lower bounds; require an exact match from 15 up
            ok = close(r['pmmq'], stored) if stored >= 15 else r['pmmq'] >= stored - 0.05
            assert ok and r['fit'] > 0.999, (k, r['pmmq'], stored, r['fit'])

    def pack(rows):
        """list of (id, value, dict) -> arrays: id, stat, z2 (n, NC), cr (n, NC) (nan-padded)"""
        n = len(rows); z2 = np.full((n, NC), np.nan); cr = np.full((n, NC), np.nan)
        for a, (_, _, r) in enumerate(rows):
            z2[a, :len(r['z2'])] = r['z2']; cr[a, :len(r['cr'])] = r['cr']
        return dict(id=np.array([r[0] for r in rows], int), stat=np.array([r[1] for r in rows]), z2=z2, cr=cr)

if MODE == 'noise':
    S0, C = int(ARGV[2]), int(ARGV[3])
    for iseg in range(S0, min(S0 + C, int(TR['nseg']))):
        path = f'{OUT}/noise{iseg}.npz'
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        ph = np.exp(2j * np.pi * (i0 + np.arange(L)) / N)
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
    H, sh, rh, eh = pfw.cached_signals(IB, 'test', 4000, 22, True)
    rng = np.random.default_rng(7); n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    idx = TR['idx']; rows = {k: [] for k in SCH}
    for a in range(S0, min(S0 + C, len(idx))):
        i = int(idx[a])
        r_ = np.random.default_rng(10 ** 6 + i)
        n_fd = (r_.standard_normal(L) + 1j * r_.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        byt = {}
        if np.isnan(TR['iashm_iv'][a]):   # loud: phase-marginalized IAS-HM at the as-released trigger +-3 samples, keep the max
            best = None
            for am in range(max(0, int(TR['iashm_ia'][a]) - 3), min(2 * Mw + 1, int(TR['iashm_ia'][a]) + 4)):
                x = (d * np.exp(2j * np.pi * f * tm[am])).astype(np.complex64)
                r = all_rw(x, ['iashm'])['iashm']
                if best is None or r['pmmq'] > best['pmmq']:
                    best = r
            assert best['fit'] > 0.999
            rows['iashm'].append((a, best['pmmq'], best))
        for k in SCH:
            v = float(TR[f'{k}_iv'][a])
            if np.isfinite(v) and v > -1e30:   # q1 PHI windows hold float32 -3.4e38 where no template scored
                byt.setdefault(int(TR[f'{k}_ia'][a]), []).append((k, v))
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
    TR = np.load(f'{OUT}/trig.npz'); nseg = int(TR['nseg']); Tn = float(TR['Tn']); idx = TR['idx']
    I = [np.load(f) for f in glob.glob(f'{R_}/inj_*.npz')]
    inj = {k: np.concatenate([q[k] for q in I]) for k in ('idx', 'sigma', 'wimp')}; o = np.argsort(inj['idx']); inj = {k: v[o] for k, v in inj.items()}
    assert np.array_equal(inj['idx'], idx)
    w = inj['sigma'] ** 3 * inj['wimp']
    SUBSET = os.environ.get('SUBSET', '')          # e.g. chip0.7: VT on the injections with chi_p > 0.7 only (same noise thresholds)
    if SUBSET:
        zs = np.load(f'{PP}/precessing/cache/sig_BBH_{IB}_test_P_pop_n4000_s22.npz'); rows = zs['rows'][idx]
        m1, m2 = rows[:, 0], rows[:, 1]; qq = m2 / m1
        a1 = np.hypot(rows[:, 2], rows[:, 3]); a2 = np.hypot(rows[:, 5], rows[:, 6])
        chip = np.maximum(a1, (4 * qq + 3) / (4 + 3 * qq) * qq * a2)        # pfw.chi_p
        assert SUBSET.startswith('chip')
        msk = chip > float(SUBSET[4:]); w = w * msk
        print(f'SUBSET {SUBSET}: {int(msk.sum())} injections, weight fraction {w.sum() / (inj["sigma"] ** 3 * inj["wimp"]).sum():.3f}')
    def pen(z2, cr):
        return np.nan_to_num(np.nanmax(z2, 1) - np.nanmax(z2 * g_of(cr) ** 2, 1))
    NBv, DIv, CR = {}, {}, {}
    for k in SCH:
        V = TR[f'{k}_V']; Vc = V.copy(); crn = []
        for i in range(nseg):
            q = np.load(f'{OUT}/noise{i}.npz')
            if len(q[f'{k}_id']):
                Vc[i, q[f'{k}_id']] = V[i, q[f'{k}_id']] - pen(q[f'{k}_z2'], q[f'{k}_cr'])
                crn.append(q[f'{k}_cr'][np.arange(len(q[f'{k}_id'])), np.nanargmax(q[f'{k}_z2'], 1)])
        NBv[k], NBv[k + '+chi2'] = V, Vc
        v = TR[f'{k}_iv'].copy(); v[v < -1e30] = -np.inf; cri = np.full(len(v), np.nan)
        for fn in glob.glob(f'{OUT}/inj[0-9]*.npz'):   # loud IAS-HM (NaN in trig): value rescored in inj mode
            q = np.load(fn); nn = np.isnan(v[q[f'{k}_id']])
            v[q[f'{k}_id'][nn]] = q[f'{k}_stat'][nn]
        assert not np.isnan(v).any(), k
        vc = v.copy()
        for fn in glob.glob(f'{OUT}/inj[0-9]*.npz'):
            q = np.load(fn)
            if len(q[f'{k}_id']):
                vc[q[f'{k}_id']] = v[q[f'{k}_id']] - pen(q[f'{k}_z2'], q[f'{k}_cr'])
                cri[q[f'{k}_id']] = q[f'{k}_cr'][np.arange(len(q[f'{k}_id'])), np.nanargmax(q[f'{k}_z2'], 1)]
        nf = int(np.isfinite(v).sum()); ndone = int(np.isfinite(cri).sum())
        assert ndone == nf, (k, ndone, nf)
        DIv[k], DIv[k + '+chi2'] = v, vc
        CR[k] = dict(noise_median=float(np.median(np.concatenate(crn))), inj_median_w=float(np.median(cri[np.isfinite(cri)])))
    def vt(k, si, ii):
        bb = np.sort(NBv[k][si].ravel())[::-1]
        return np.array([np.sum(w[ii] * (DIv[k][ii] > bb[int(f_ * len(si) * Tn / nseg)])) for f_ in FARS])
    thr = {k: np.sort(v.ravel())[::-1][[int(f_ * Tn) for f_ in FARS]] for k, v in NBv.items()}
    CUTB = {2: 7.6 + 5.9, 4: 8.5 + 5.9}.get(IB)   # IAS-HM noise bins with old pmm below the PHICUT are -inf; their new value < cut + 5.9
    if CUTB is not None:
        print(f'iashm: PHICUT bound {CUTB:.1f}; chi2 thresholds {np.round(thr["iashm+chi2"], 2)}' + ('' if thr['iashm+chi2'][0] > CUTB else '   WARNING: below PHICUT bound'))
    for k in SCH:
        pre = float(TR[f'{k}_pre'])
        print(f'{k:10s} pre {pre:6.2f}  thr no-chi2 {np.round(thr[k], 2)}  chi2 {np.round(thr[k + "+chi2"], 2)}  chi2r median noise '
              f'{CR[k]["noise_median"]:.2f} inj {CR[k]["inj_median_w"]:.2f}' + ('' if thr[k + '+chi2'][0] > pre else '   WARNING: below pre'))
    keys = list(NBv); a_s, a_i = np.arange(nseg), np.arange(len(w))
    V0 = {k: vt(k, a_s, a_i) for k in keys}
    rng = np.random.default_rng(0); B = {k: [] for k in keys}
    for _ in range(300):
        si = rng.integers(0, nseg, nseg); ii = rng.integers(0, len(w), len(w))
        for k in keys:
            B[k].append(vt(k, si, ii))
    B = {k: np.array(v) for k, v in B.items()}
    res = dict(IB=IB, fars=FARS, T_noise=Tn, n_inj=len(w), chi2r=CR, thresholds={k: v.tolist() for k, v in thr.items()}, ratio={})
    PAIRS = [(k + s, ref) for ref in ('b22p+chi2', 'b22p') for k in SCH for s in ('', '+chi2')] + [('b22+chi2', 'b22')]
    for a, b in PAIRS:
        pt = V0[a] / V0[b]; sd = (B[a] / B[b]).std(0)
        res['ratio'][f'{a} / {b}'] = dict(point=pt.tolist(), std=sd.tolist())
        print(f'  {a + " / " + b:28s} ' + ' '.join(f'{x:.3f}' for x in pt) + '  +- ' + ' '.join(f'{x:.3f}' for x in sd))
    if SUBSET:
        res['subset'] = SUBSET; res['n_subset'] = int(msk.sum())
        json.dump(res, open(f'{PP}/pareto/results/vt_chi2_BBH{IB}_{SUBSET}.json', 'w'), indent=1); sys.exit(0)
    # no-chi2 ratios must reproduce q4 (vt_prec_BBH<IB>.json, ratio_b22p)
    q4 = json.load(open(f'{PP}/pareto/results/vt_prec_BBH{IB}.json'))['ratio_b22p']
    for k, k4 in [('lib_full', 'lib_full'), ('lib_gated', 'lib_gated'), ('iashm', 'iashm_phimarg')]:
        assert np.allclose(res['ratio'][f'{k} / b22p']['point'], q4[k4]['point']), (k, res['ratio'][f'{k} / b22p']['point'], q4[k4]['point'])
    print('no-chi2 ratios reproduce q4')
    json.dump(res, open(f'{PP}/pareto/results/vt_chi2_BBH{IB}.json', 'w'), indent=1)
