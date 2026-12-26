"""T13 bank (copy of pareto/scripts/q1_prod.py, injection mode only used): + SET T<seed> = TEOB-Dali eccentric precessing HM (TP) clean
test sets (ecc/cache sig_BBH_2_test_TP_pop_e0.4_f10_g0.1_n2000_s<seed>), injection recipe as t13_harness.py: OFF = (seed - 23) * 2000,
rho / tau0 from default_rng(7 + seed - 23), noise default_rng(10**6 + 10**5 + OFF + i). Output ecc/results/t13_bank/inj_bank_T<seed>/.
Original docstring follows.
Q1: template-bank statistics on the SAME noise segments and injections as the BBH_4 library harnesses.
 - (2,2)-only bank (PyCBC-like single-detector statistic): s22 = max_j |<h22_j, d>|^2 over the (2,2) filters (first
   orthonormalized filter = normalized (2,2) template) of the IAS sub-banks 3_1..5_2 (819 templates); s22p adds the
   template prior 2 log pi_j (logpi_nf0) as a variant.
 - IAS-HM (FULL=1): pm / pmm exactly as p3_harness.prod_from_Z3 (marginalized_HM_scores where sum_3 |Z|^2 > 22).
Noise: rng(5000+iseg) as p3/e5 (identical across libraries). Injections: P = precessing pop test set (pfw, s22, 4000),
E<seed>/H<seed> = eccentric test sets from ecc/cache (E seeds 23..26, H seeds 30..33; ecc NOTES B2), same rho/tau0/noise seeds as p3_harness / e5_harness.
Usage (cwd precessing/scripts, IB=4 POP=1): q1_prod.py noise START COUNT FULL | inj SET START COUNT FULL"""
import os, sys, time
import numpy as np
import scipy.fft as sfft
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pfw, prod_filters as pf
fw = pfw.fw
IB = int(os.environ['IB']); assert pfw.POP and IB in (2, 4, 7)
OUTR = '@RUNS@/ecc/results/t13_bank'   # never write into pareto/   # OUTSUF: separate dir for a different PBANKS
MODE = sys.argv[1]
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
PDEF = {2: '2_0,2_1,2_2,3_1,3_2', 4: '3_1,3_2,4_1,4_2,5_1,5_2', 7: '6_0,6_1,6_2,7_0,7_1,8_0,8_1'}
PBL = [tuple(int(x) for x in b.split('_')) for b in os.environ.get('PBANKS', PDEF[IB]).split(',')]
THETA_PROD = 22.0
PHI = os.environ.get('PHI') == '1'   # also the orbital-phase variants (ias_phase_marg): pmx/pmmx = max over phi grid, pmq/pmmq = marginalized
PHM = [m for m in os.environ.get('PHIMODES', 'max,marg').split(',')] if PHI else []   # 'marg' only for production runs
PHK = sum([{'max': ['pmx', 'pmmx'], 'marg': ['pmq', 'pmmq']}[m] for m in PHM], [])
PHICUT = [float(x) for x in os.environ['PHICUT'].split(',')] if os.environ.get('PHICUT') else None   # (no prior, prior): skip triggers below both
if PHI:
    sys.path.insert(0, '@RUNS@/pareto/scripts'); from ias_phase_marg import scores_phase_marg   # read only


def phi_add(out, bank, Zt, tt, lp, sc0=None):
    if PHICUT is not None and sc0 is not None:   # new score <= old + ~6 (BBH_7 noise): cuts set 10 below the old FAR-1e-2 thresholds
        k_ = (sc0 >= PHICUT[0]) | (sc0 + lp >= PHICUT[1]); Zt, tt, lp = Zt[k_], tt[k_], lp[k_]
        if not len(tt):
            return
    for k, mode in [(k, m) for k, m in [('pmx', 'max'), ('pmq', 'marg')] if m in PHM]:
        sc = scores_phase_marg(bank, Zt, mode=mode)
        np.maximum.at(out[k], tt, sc); np.maximum.at(out['pmm' + k[2:]], tt, sc + lp)   # pmx -> pmmx, pmq -> pmmq
fw._init_worker(IB, 0); f = fw._G['f']; i0, i1 = fw.band(IB); L = i1 - i0; N = fw.FFTSIZE
NW = int(os.environ.get('FFTW', 8))
PRI = [np.load(f'{pfw.PPROJ}/cache/prior_BBH_{b[0]}_{b[1]}.npz')['logpi_nf0'] for b in PBL]
PALL = [pf.prod_filters(*b) for b in PBL]
LP22 = np.concatenate(PRI).astype(np.float32)
P22 = np.ascontiguousarray(np.concatenate([P[:, 0] for P in PALL]))          # 819 x L
FULL = sys.argv[-1] == '1'
BANKS = [fw.load_bank(*b) for b in PBL] if FULL else None
log('templates', len(P22), 'FULL', FULL)


def prod_from_Z3(Z3, bank, ib_):
    x6 = (np.abs(Z3) ** 2).sum(axis=1)
    p6 = x6.max(axis=0); out = {k: np.full(Z3.shape[2], -np.inf) for k in ['pm', 'pmm'] + PHK}
    jj, tt = np.nonzero(x6 > THETA_PROD)
    if len(jj):
        sc = bank.marginalized_HM_scores(np.asarray(Z3[jj, :, tt], np.complex128), input_Z=True, marginalized=True)
        np.maximum.at(out['pm'], tt, sc)
        np.maximum.at(out['pmm'], tt, sc + 2 * PRI[ib_][jj])
        if PHI:   # injections: only the per-injection max matters; variants differ from sc by < ~7, keep sc >= max - 12
            k_ = sc >= sc.max() - 12
            phi_add(out, bank, Z3[jj[k_], :, tt[k_]], tt[k_], 2 * PRI[ib_][jj[k_]], sc[k_])
    return p6, out


def ifft_rows(n_fd, F):
    X = np.zeros((len(F), N), np.complex64); X[:, i0:i1] = n_fd[None] * F.conj()
    return sfft.ifft(X, axis=1, workers=NW, overwrite_x=True) * N


if MODE == 'noise':
    START, COUNT = int(sys.argv[2]), int(sys.argv[3])
    od = f'{OUTR}/noise_bank'; os.makedirs(od, exist_ok=True)
    for iseg in range(START, START + COUNT):
        path = f'{od}/seg{iseg}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time()
        rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
        s22 = np.zeros(N, np.float32); s22p = np.full(N, -np.inf, np.float32)
        out = {}
        if FULL:
            p6 = np.zeros(N); pm = np.full(N, -np.inf); pmm = np.full(N, -np.inf); o = 0; ph = {k: np.full(N, -np.inf) for k in PHK}
            for ib_, (P, bank) in enumerate(zip(PALL, BANKS)):
                for s in range(0, len(P), 32):
                    Z3 = ifft_rows(n_fd, P[s:s + 32].reshape(-1, L)).reshape(-1, 3, N)
                    x = np.abs(Z3[:, 0]) ** 2
                    np.maximum(s22, x.max(0), out=s22); np.maximum(s22p, (x + 2 * PRI[ib_][s:s + 32, None]).max(0), out=s22p)
                    x6 = (np.abs(Z3) ** 2).sum(axis=1); np.maximum(p6, x6.max(0), out=p6)
                    jj, tt = np.nonzero(x6 > THETA_PROD)
                    if len(jj):
                        sc = bank.marginalized_HM_scores(np.asarray(Z3[jj, :, tt], np.complex128), input_Z=True, marginalized=True)
                        np.maximum.at(pm, tt, sc); np.maximum.at(pmm, tt, sc + 2 * PRI[ib_][s + jj])
                        if PHI:
                            phi_add(ph, bank, Z3[jj, :, tt], tt, 2 * PRI[ib_][s + jj], sc)
            out = dict(p6=p6.astype(np.float32), pm=pm.astype(np.float32), pmm=pmm.astype(np.float32), **{k: v.astype(np.float32) for k, v in ph.items()})
        else:
            for s in range(0, len(P22), 64):
                x = np.abs(ifft_rows(n_fd, P22[s:s + 64])) ** 2
                np.maximum(s22, x.max(0), out=s22); np.maximum(s22p, (x + 2 * LP22[s:s + 64, None]).max(0), out=s22p)
        np.savez(path, s22=s22, s22p=s22p, **out)
        log('segment', iseg, f'{time.time()-t0:.0f}s', 'max s22', float(s22.max()), *(['max pmm', float(out['pmm'].max())] if FULL else []))
else:
    SET, START, COUNT = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    if SET in ('P', 'Z', 'A'):   # Z: P draws with in-plane spins zeroed; A: aligned population (as p3_harness TAG)
        H, sh, rh, eh = pfw.cached_signals(IB, 'test', *{'P': (4000, 22, True), 'Z': (4000, 22, 'Z'), 'A': (4000, 23, False)}[SET])
        SEED = 23; OFF = 0; ecol = None
        rng = np.random.default_rng(7)
    elif SET.startswith('Q'):   # low-q strongly precessing set from q20_lowq_prec.py: Q<seed> (test, q < 0.2, chi_p > 0.67, n 2000)
        z = np.load(f'@RUNS@/pareto/cache/sig_lqp_BBH{IB}_test_q0.2_chip0.67_n2000_s{SET[1:]}.npz')
        H, sh, rh = z['W'], z['sigma'], z['rows']; OFF = 0
        rng = np.random.default_rng(7)
    elif SET.startswith('L'):   # asymmetric-mass aligned set from q9_lowq_signals.py: L<seed>[_q<QMAX>]
        sd, qm = (SET[1:].split('_q') + ['0.2'])[:2]
        z = np.load(f'@RUNS@/pareto/cache/sig_lowq_BBH{IB}_q{qm}_n4000_s{sd}.npz')
        H, sh, rh = z['W'], z['sigma'], z['rows']; OFF = 0
        rng = np.random.default_rng(7)
    elif SET.startswith('T'):   # TP sets (t13)
        SEED = int(SET[1:]); OFF = (SEED - 23) * 2000; NOFF = 10 ** 5
        z = np.load(f'@RUNS@/ecc/cache/sig_BBH_{IB}_test_TP_pop_e0.4_f10_g0.1_n2000_s{SEED}.npz')
        H, sh, rh = z['W'], z['sigma'], z['rows']
        rng = np.random.default_rng(7 + SEED - 23)
    else:   # eccentric sets from ecc/cache: E<seed> (e ~ U(0,.4), seeds 23..26) or H<seed> (e ~ U(.3,.5), seeds 30..33)
        KIND, SEED = SET[0], int(SET[1:]); OFF = (SEED - 23) * 4000; assert KIND in 'EH'
        z = np.load(f'@RUNS@/ecc/cache/sig_BBH_{IB}_test_{KIND}_pop_e0.4_f10_n4000_s{SEED}.npz')
        H, sh, rh = z['W'], z['sigma'], z['rows']
        rng = np.random.default_rng(7 + SEED - 23)
    n = len(H)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); wimp = rho ** -2
    tau0 = rng.uniform(0, fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * fw.DT
    E = np.exp(2j * np.pi * np.outer(tm, f)).astype(np.complex64)
    SELA = np.load(os.environ['SELFILE']) if os.environ.get('SELFILE') else np.arange(n)   # subset of injection indices (chunked by position)
    sel = [int(x) for x in SELA[START:START + COUNT]]
    P22H = np.ascontiguousarray(P22.conj().T)
    PFH = [np.ascontiguousarray(P.reshape(-1, L).conj().T) for P in PALL] if FULL else None
    S22 = np.zeros((len(sel), 2 * Mw + 1), np.float32); S22P = np.zeros_like(S22); acc = {}
    for k, i in enumerate(sel):
        rng_i = np.random.default_rng(10 ** 6 + (NOFF if SET.startswith('T') else 0) + OFF + i)
        n_fd = (rng_i.standard_normal(L) + 1j * rng_i.standard_normal(L)).astype(np.complex64)
        d = rho[i] * H[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        if os.environ.get('C64') == '1':   # memory-light variant: keep complex64 (default follows p3/e5: complex128 data)
            d = d.astype(np.complex64)
        Dm = E * d[None]
        x = np.abs(Dm @ P22H) ** 2                     # T x 819
        S22[k] = x.max(1); S22P[k] = (x + 2 * LP22[None]).max(1)
        if FULL:
            p6 = np.zeros(2 * Mw + 1); pm = np.full(2 * Mw + 1, -np.inf); pmm = np.full(2 * Mw + 1, -np.inf); ph = {k: np.full(2 * Mw + 1, -np.inf) for k in PHK}
            for ib_, (PH, bank) in enumerate(zip(PFH, BANKS)):
                Z3 = (Dm @ PH).T.reshape(-1, 3, 2 * Mw + 1)
                a6, am = prod_from_Z3(Z3, bank, ib_); np.maximum(p6, a6, out=p6)
                np.maximum(pm, am['pm'], out=pm); np.maximum(pmm, am['pmm'], out=pmm)
                for kk in PHK:
                    np.maximum(ph[kk], am[kk], out=ph[kk])
            for kk, v in [('p6', p6), ('pm', pm), ('pmm', pmm)] + list(ph.items()):
                acc.setdefault(kk, np.zeros((len(sel), 2 * Mw + 1), np.float32))[k] = v
        if k % 250 == 0:
            log('inj', i, 'rho', round(float(rho[i]), 2), 's22', float(S22[k].max()))
    od = f'{OUTR}/inj_bank_{SET}'; os.makedirs(od, exist_ok=True)
    np.savez(f'{od}/inj_{START + OFF}.npz', idx=np.array(sel) + OFF, s22=S22, s22p=S22P, rho=rho[sel], wimp=wimp[sel],
             sigma=sh[sel], **({'e': rh[sel, 4]} if SET[0] in 'EH' else {}), **({'e': rh[sel, 8], 'rows': rh[sel]} if SET[0] == 'T' else {}), **({'q': rh[sel, 1] / rh[sel, 0]} if SET[0] == 'L' else {}), **acc)
log('done')
