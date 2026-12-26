"""NE2: eccentric NSBH mode-subspace library, proof of principle on the Mc 2.4 patch (FLOW = 20).
Signals: SEOBNRv5EHM (aligned spins = z-components of the nfw isotropic draws, l <= 4), e ~ U(0, E_MAX) and mean anomaly
~ U(0, 2 pi) at f22 = F22 = 20 Hz, generated at UP x 2048 Hz (NSBH ringdown). Mode vectors as ecc/esw.fd_modes on the
nfw grid: M = [A_lm ; B_lm] (42, L), whitened (nfw.WT), |h22| peak at t = 0, rotated so arg h22(peak) = 0, nfw
linear-free slope (XAS (2,2) from m1, m2, s1z, s2z). Strain s = pmsl.ext_coeffs(ext) . M.
Modes:
  check            : M-strain vs direct (ne1) strain for 3 draws (overlap ~ 1)
  train NT         : NT normalized strains at random extrinsics -> cache/ecc_train_<tag>_n<NT>.npz ; basis K (Gram SVD)
  pool NP SEED     : NP mode sets projected on the basis -> cache/ecc_pool_<tag>_n<NP>_K<K>_s<SEED>.npz (M (n, 42, K))
  sig NS SEED      : NS injection strains (normalized) + sigma, rows, ext -> cache/ecc_sig_<tag>_n<NS>_s<SEED>.npz
  test NTEST       : NTEST normalized strains (seed 77) + bank FF (nfw.a22_bank, max over templates and time) -> cache
Env: UP (8), E_MAX (0.2), F22 (20), NCORES (40), K (400). Pool mode only: E_LO (0) -> e ~ U(E_LO, E_MAX), C1_MIN (0) -> |chi1z| > C1_MIN, Q_MAX (1) -> q < Q_MAX
(rejection on the patch draws); a targeted pool gets the suffix _elo<E_LO>[_c1m<C1_MIN>] in its file name.
Usage: FLOW=20 MC0=2.4 MCW=0.02 python ne2_ecc.py MODE [...]"""
import os, sys, time, warnings, logging
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')   # before numpy: otherwise each fork worker starts a thread per core (80 on io) -> per-user limit 4096
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pmsl  # noqa: E402
import nfw  # noqa: E402
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
MODE = sys.argv[1]; UP = int(os.environ.get('UP', 8)); E_MAX = float(os.environ.get('E_MAX', 0.2))
F22 = float(os.environ.get('F22', 20.0)); NCORES = int(os.environ.get('NCORES', 40)); K = int(os.environ.get('K', 400))
N, DT, I0, I1 = nfw.FFTSIZE, nfw.DT, nfw.I0, nfw.I1; L = I1 - I0; F = nfw.F
LMI = {lm: k for k, lm in enumerate(pmsl.LM)}; M_OF = np.array([m for (l, m) in pmsl.LM] * 2); SGN = np.r_[-np.ones(21), np.ones(21)]
TAG = f'{nfw.tag()}_e{E_MAX}'
E_LO = float(os.environ.get('E_LO', 0)); C1_MIN = float(os.environ.get('C1_MIN', 0)); Q_MAX = float(os.environ.get('Q_MAX', 1))
SUB = [float(x) for x in os.environ.get('SUB', '').split(',') if x]   # sub-patch m1_lo, m1_hi, |chi1z|_max (pool and sig modes)
SSUF = f'_sub{SUB[0]}-{SUB[1]}_c{SUB[2]}' if SUB else ''
PSUF = (f'_elo{E_LO}' if E_LO > 0 else '') + (f'_c1m{C1_MIN}' if C1_MIN > 0 else '') + (f'_qm{Q_MAX}' if Q_MAX < 1 else '') + SSUF
T0 = time.time()
def log(*a):
    print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)


def draw(n, seed, e_lo=0., c1_min=0., q_max=1.):
    if SUB:                            # sub-patch: rejection on m1 and |chi1z| (and the targeted cuts) from an oversampled draw
        rows, _ = nfw.draw_params(n * 40, seed, 'P')
        rows = rows[(rows[:, 0] >= SUB[0]) & (rows[:, 0] < SUB[1]) & (np.abs(rows[:, 4]) < SUB[2]) & (np.abs(rows[:, 4]) > c1_min) & (rows[:, 1] / rows[:, 0] < q_max)]
        assert len(rows) >= n, len(rows); rows = rows[:n]
    elif c1_min > 0 or q_max < 1:        # targeted pool: rejection on |chi1z| / q = m2/m1 from an oversampled patch draw
        rows, _ = nfw.draw_params(n * 12, seed, 'P'); rows = rows[(np.abs(rows[:, 4]) > c1_min) & (rows[:, 1] / rows[:, 0] < q_max)]; assert len(rows) >= n, len(rows); rows = rows[:n]
    else:
        rows, _ = nfw.draw_params(n, seed, 'P')
    rg = np.random.default_rng(seed + 1000)
    return np.c_[rows[:, 0], rows[:, 1], rows[:, 4], rows[:, 7], rg.uniform(e_lo, E_MAX, n), rg.uniform(0, 2 * np.pi, n)], rows


def init():
    for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    nfw.init_worker(); logging.disable(logging.WARNING)


def td(r):
    from pyseobnr.generate_waveform import GenerateWaveform
    p = dict(mass1=float(r[0]), mass2=float(r[1]), spin1z=float(r[2]), spin2z=float(r[3]), eccentricity=float(r[4]),
             mean_anomaly=float(r[5]) % (2 * np.pi), radial_anomaly_type='mean_anomaly', f22_start=F22, f_ref=F22,
             deltaT=DT / UP, approximant='SEOBNRv5EHM', postadiabatic=False, distance=1.0, inclination=0.0, phi_ref=0.0,
             lmax_nyquist=1)   # ringdown above Nyquist (> 8 kHz) only aliases far above the band (< 1.1 kHz)
    t, h = GenerateWaveform(p).generate_td_modes(); h = dict(h)
    for (l, m) in list(h):
        if (l, -m) not in h and m != 0:                       # aligned spins: h_{l,-m} = (-1)^l conj(h_lm)
            h[(l, -m)] = (-1) ** l * np.conj(h[(l, m)])
    return np.asarray(t), h


def peak(t, h22):
    a = np.abs(h22); i = int(np.argmax(a[1:-1])) + 1; y0, y1, y2 = a[i - 1], a[i], a[i + 1]; den = y0 - 2 * y1 + y2
    d = 0.5 * (y0 - y2) / den if den != 0 else 0.0; c = h22[i - 1:i + 2]
    return t[i] + d * (t[1] - t[0]), np.angle(c[1] + 0.5 * d * (c[2] - c[0]) + 0.5 * d * d * (c[2] - 2 * c[1] + c[0]))


def modes(r, rot=True):
    """eccentric row -> M (42, L) complex64 (whitened, canonical alignment, at 1 Mpc)."""
    t, h = td(r); NU, dt = UP * N, DT / UP
    tp, ph22 = peak(t, h[(2, 2)]); nt = len(t); assert nt < NU, nt
    ntap = min(int(2 / F22 / dt), nt // 3); win = np.ones(nt); win[:ntap] = 0.5 * (1 - np.cos(np.pi * np.arange(ntap) / ntap))
    n0 = int(np.round(t[0] / dt)); idx = (n0 + np.arange(nt)) % NU; off = t[0] - n0 * dt
    row8 = np.array([r[0], r[1], 0, 0, r[2], 0, 0, r[3]])
    shift = nfw.WT * np.exp(2j * np.pi * F * (tp - off)) * np.exp(-1j * nfw.slope(row8) * F)
    M = np.zeros((42, L), np.complex128); buf = np.zeros(NU, np.complex128); kk = I0 + np.arange(L)
    for (l, m), hlm in h.items():
        if l > 4 or (l, m) not in LMI:
            continue
        buf[:] = 0; buf[idx] = hlm * win; X = np.fft.fft(buf) * dt
        M[LMI[(l, m)]] = X[kk] * shift; M[21 + LMI[(l, m)]] = np.conj(X[(NU - kk) % NU]) * shift
    if rot:
        M = M * np.exp(1j * SGN * M_OF * ph22 / 2)[:, None]
    return M.astype(np.complex64)


def strain_direct(r, ext):
    """ne1 construction (real strain, rfft) for the check."""
    t, h = td(r); Y = pmsl.ylm(np.array([ext[0]]), np.array([ext[1]]))[0]; a = np.zeros(len(t), complex)
    for (l, m), hlm in h.items():
        if l <= 4 and (l, m) in LMI:
            a += Y[LMI[(l, m)]] * hlm
    s = ext[2] * a.real - ext[3] * a.imag; dt = DT / UP; nt = len(s); ntap = min(int(2 / F22 / dt), nt // 3)
    s[:ntap] *= 0.5 * (1 - np.cos(np.pi * np.arange(ntap) / ntap)); buf = np.zeros(UP * N); buf[(np.round(t / dt).astype(int)) % (UP * N)] = s
    return np.fft.rfft(buf)[I0:I1] * dt * nfw.WT


_B = {}
def _train_one(a):
    r, e = a; s = (pmsl.ext_coeffs(e[None]) @ modes(r))[0]; sg = float(np.linalg.norm(s)); return (s / sg).astype(np.complex64), sg
def _pool_one(r):
    return modes(r) @ _B['BH']


def run(fn, args):
    import multiprocessing as mp
    with mp.get_context('fork').Pool(NCORES, initializer=init) as pl:
        return pl.map(fn, args, chunksize=1)


BASIS = f'{nfw.NPROJ}/cache/ecc_basis_{TAG}_K{K}.npz'
if MODE == 'check':
    init(); rows, _ = draw(3, 5); ext = nfw.fw.draw_extrinsic(3, np.random.default_rng(6))
    for i in range(3):
        a = (pmsl.ext_coeffs(ext[i:i + 1]) @ modes(rows[i], rot=False))[0]; b = strain_direct(rows[i], ext[i])
        ov = np.abs(np.fft.ifft(np.r_[a * b.conj(), np.zeros(N - L)])).max() * N / np.linalg.norm(a) / np.linalg.norm(b)
        log('check', i, 'e', round(rows[i, 4], 3), 'overlap (max over time)', round(float(ov), 5), 'norm ratio', round(float(np.linalg.norm(a) / np.linalg.norm(b)), 4))
elif MODE == 'train':
    NT = int(sys.argv[2]); rows, _ = draw(NT, 11); ext = nfw.fw.draw_extrinsic(NT, np.random.default_rng(12))
    out = run(_train_one, list(zip(rows, ext))); X = np.stack([o[0] for o in out]); sg = np.array([o[1] for o in out])
    np.savez(f'{nfw.NPROJ}/cache/ecc_train_{TAG}_n{NT}.npz', X=X, sigma=sg, rows=rows, ext=ext); log('train', X.shape)
    G = X @ X.conj().T; ev, U = np.linalg.eigh(G); ev, U = ev[::-1], U[:, ::-1]
    B = (U[:, :K].conj().T @ X) / np.sqrt(ev[:K])[:, None]; B /= np.linalg.norm(B, axis=1, keepdims=True)
    hold = X[-300:]; cap = np.linalg.norm(hold @ B.conj().T, axis=1)   # (in-sample; held-out check in test)
    np.savez(BASIS, B=B.astype(np.complex64), ev=ev[:2 * K]); log('basis K', K, 'capture (train tail) median', float(np.median(cap)), 'min', float(cap.min()))
elif MODE == 'pool':
    NP_, SEED = int(sys.argv[2]), int(sys.argv[3]); _B['BH'] = np.ascontiguousarray(np.load(BASIS)['B'].conj().T)
    rows, _ = draw(NP_, SEED, E_LO, C1_MIN, Q_MAX); log('pool', PSUF, 'e range', rows[:, 4].min(), rows[:, 4].max(), '|chi1| min', np.abs(rows[:, 2]).min(), 'q max', (rows[:, 1] / rows[:, 0]).max())
    Mk = np.stack(run(_pool_one, list(rows)))
    np.savez(f'{nfw.NPROJ}/cache/ecc_pool_{TAG}{PSUF}_n{NP_}_K{K}_s{SEED}.npz', M=Mk, rows=rows); log('pool', Mk.shape)
elif MODE == 'sig':                       # injection signals only (no bank FF): normalized strains + sigma at random extrinsics
    NS, SEED = int(sys.argv[2]), int(sys.argv[3]); rows, _ = draw(NS, SEED); ext = nfw.fw.draw_extrinsic(NS, np.random.default_rng(SEED + 1))
    out = run(_train_one, list(zip(rows, ext))); X = np.stack([o[0] for o in out]); sg = np.array([o[1] for o in out])
    np.savez(f'{nfw.NPROJ}/cache/ecc_sig_{TAG}{SSUF}_n{NS}_s{SEED}.npz', X=X, sigma=sg, rows=rows, ext=ext); log('sig', X.shape)
elif MODE == 'test':
    NTEST = int(sys.argv[2]); rows, rows8 = draw(NTEST, 77); ext = nfw.fw.draw_extrinsic(NTEST, np.random.default_rng(78))
    out = run(_train_one, list(zip(rows, ext))); X = np.stack([o[0] for o in out]); sg = np.array([o[1] for o in out])
    B = np.load(BASIS)['B']; cap = np.linalg.norm(X @ B.conj().T, axis=1); log('held-out basis capture median', float(np.median(cap)), 'q01', float(np.quantile(cap, 0.01)))
    import scipy.fft as sfft
    src, b = nfw.a22_bank(); Wb = np.asarray(src[b]).astype(np.complex64); Wb /= np.linalg.norm(Wb, axis=1, keepdims=True); Wb = Wb.conj()
    ff = np.zeros(NTEST); buf = np.zeros((256, N), np.complex64)
    for i in range(NTEST):
        best = 0.
        for c0 in range(0, len(Wb), 256):
            blk = Wb[c0:c0 + 256]; buf[:] = 0; buf[:len(blk), I0:I1] = blk * X[i][None]
            best = max(best, float(np.abs(sfft.ifft(buf[:len(blk)], axis=1, workers=NCORES)).max()) * N)
        ff[i] = best
        if i % 50 == 0:
            log('bank ff', i, round(best, 3), 'e', round(rows[i, 4], 3))
    np.savez(f'{nfw.NPROJ}/cache/ecc_test_{TAG}_n{NTEST}.npz', X=X, sigma=sg, rows=rows, ext=ext, ff22=ff, cap=cap)
    for lo, hi in [(0, 0.03), (0.03, 0.08), (0.08, 0.14), (0.14, 0.2)]:
        m = (rows[:, 4] >= lo) & (rows[:, 4] < hi); log(f'e in [{lo}, {hi}): n {m.sum()} bank FF median {np.median(ff[m]):.3f} min {ff[m].min():.3f}')
