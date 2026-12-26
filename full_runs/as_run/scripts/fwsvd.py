"""Full-waveform SVD filters vs the production IAS O4 higher-mode bank.

Core utilities (read-only use of the production repo and banks):
  * load a production sub-bank with the search conditioning (2^18 samples, dt = 1/2048);
  * draw signal parameters for a sub-bank (bank's own training / held-out test sets) and
    extrinsic parameters (isotropic sky, polarization, inclination, reference phase);
  * generate whitened, unit-norm, linear-free-aligned single-detector signals
    h = F+ h+ + Fx hx on the dense FFT grid, restricted to [f_min, f_max];
  * SVD basis via the Gram matrix;
  * effectualness of a basis (projection) and of a projected library (max over samples),
    maximized over time shifts and phase.

Conventions: whitened one-sided frequency-domain vectors on bins i0..i1 of rfftfreq(2^18, 1/2048),
unit norm sum |h|^2 = 1. For white complex noise with E|n_f|^2 = 1 the complex overlap
z = sum n conj(b) of a unit-norm b has E|z|^2 = 1. Time shift tau multiplies by exp(2 pi i f tau).
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

REPO = '@IAS_REPO@'
if REPO not in sys.path:
    sys.path.insert(0, REPO)
warnings.filterwarnings('ignore')

import bank_configs  # noqa: E402
from hm_search import template_bank_generator_HM as tg  # noqa: E402
from hm_search import template_bank_builder_HM as tbb  # noqa: E402

TBP = bank_configs.load("bank_configs.template_bank_params_O4")
WF_DIR = '@IAS_BANKS@/wf_reservoir'
PROJ = '@RUNS@'
FFTSIZE, DT, F_MIN = 2 ** 18, 1 / 2048, 15.0
MODES_HM = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4),
            (2, -2), (2, -1), (3, -3), (3, -2), (4, -4)]
MODES_22 = [(2, 2), (2, -2)]


# ----------------------------------------------------------------------------- bank
def load_bank(ib, isb):
    key = f"BBH_{ib}"
    bank = tg.TemplateBank.from_json(f"{TBP.DIR}/{key}/bank_{isb}/metadata.json")
    bank.set_waveform_conditioning(FFTSIZE, DT)
    return bank


def band(ib):
    """Bin range [i0, i1) of rfftfreq(FFTSIZE, DT) used for the vectors."""
    fmax = TBP.fmax[f"BBH_{ib}"]
    df = 1 / (FFTSIZE * DT)
    i0 = int(np.ceil(F_MIN / df))
    i1 = min(int(fmax / df) + 1, FFTSIZE // 2 + 1)
    return i0, i1


def n_production_templates(ib, isb):
    key = f"BBH_{ib}"
    b = tg.TemplateBank.from_json(f"{TBP.DIR}/{key}/bank_{isb}/metadata.json")
    return len(b.get_coeff_grid(delta_calpha=TBP.delta_calpha[key], fudge=TBP.fudge[key]))


# ----------------------------------------------------------------------------- parameters
def subbank_params(ib, isb, which='train'):
    """Rows [m1, m2, s1z, s2z] of the bank's training ('train') or held-out ('test') set
    that the production labelling puts in sub-bank (ib, isb)."""
    if which == 'train':
        pars = np.load(f"{WF_DIR}/pars_samples.npy")
        ids = np.load(f"{WF_DIR}/bank_ids.npy")
    else:
        pars = np.load(f"{WF_DIR}/Testing_effectualness/pars_test.npy")
        ids = np.load(f"{WF_DIR}/Testing_effectualness/bank_ids_test.npy")
    meta = tg.TemplateBank.from_json(f"{TBP.DIR}/BBH_{ib}/bank_{isb}/metadata.json")
    lo, hi = meta.mchirp_edges
    mc = tbb.derived_coordinates(pars)["mchirp"]
    sel = (ids == ib) & (mc > lo) & (mc <= hi)
    return pars[sel, :4]


def draw_extrinsic(n, rng):
    """Columns [iota, phi_ref, F+, Fx]: isotropic inclination and sky, uniform polarization."""
    iota = np.arccos(rng.uniform(-1, 1, n))
    phi_ref = rng.uniform(0, 2 * np.pi, n)
    c = rng.uniform(-1, 1, n)              # cos(theta) of the source in detector frame
    phi = rng.uniform(0, 2 * np.pi, n)
    psi = rng.uniform(0, np.pi, n)
    a = 0.5 * (1 + c ** 2) * np.cos(2 * phi)
    b = c * np.sin(2 * phi)
    fp = a * np.cos(2 * psi) - b * np.sin(2 * psi)
    fc = a * np.sin(2 * psi) + b * np.cos(2 * psi)
    return np.c_[iota, phi_ref, fp, fc]


# ----------------------------------------------------------------------------- signals
_G = {}


def _init_worker(ib, isb):
    os.environ['OMP_NUM_THREADS'] = '1'
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    bank = load_bank(ib, isb)
    i0, i1 = band(ib)
    _G.update(bank=bank, ib=ib, isb=isb, i0=i0, i1=i1, f=bank.fs_fft[i0:i1].copy(),
              wt=bank.wt_filter_fd[i0:i1].copy())


def linear_free_slope(bank, par_dic):
    """d(phase)/df of the weighted linear fit to the (2,2) phase, with the bank's own
    weights and frequency grid (the convention the production templates use)."""
    h22 = tg.compute_hplus_hcross(bank.fs_unwrap, par_dic, "IMRPhenomXAS", [(2, 2)])[0]
    ph = np.interp(bank.fs_basis, bank.fs_unwrap, np.unwrap(np.angle(h22)))
    slope, _ = np.polyfit(bank.fs_basis, ph, 1, w=bank.wts)
    return slope


def _gen_one(args):
    row, ext, modes = args
    bank, f, wt = _G['bank'], _G['f'], _G['wt']
    d = dict(tbb.DEFAULT_PAR_DIC)
    d.update(m1=row[0], m2=row[1], s1z=row[2], s2z=row[3], iota=ext[0], phi_ref=ext[1])
    hp, hc = tg.compute_hplus_hcross(f, d, "IMRPhenomXHM", modes)
    h = (ext[2] * hp + ext[3] * hc) * wt
    slope = linear_free_slope(bank, d)
    h *= np.exp(-1j * slope * f)
    sigma = np.sqrt(np.sum(np.abs(h) ** 2))
    return (h / sigma).astype(np.complex64), sigma, slope


def generate(ib, isb, rows, ext, modes=MODES_HM, ncores=32, chunksize=8):
    """Whitened unit-norm aligned signals. Returns (W [n, L] complex64, sigma [n], slope [n])."""
    import multiprocessing as mp
    args = [(r, e, modes) for r, e in zip(rows, ext)]
    with mp.get_context('fork').Pool(ncores, initializer=_init_worker, initargs=(ib, isb)) as p:
        out = p.map(_gen_one, args, chunksize=chunksize)
    W = np.stack([o[0] for o in out])
    return W, np.array([o[1] for o in out]), np.array([o[2] for o in out])


def cached_signals(ib, isb, which, n, seed, modes_name='HM', ncores=32):
    """Generate (or load) n signals for sub-bank (ib, isb). which in {'train','test'}."""
    path = f"{PROJ}/cache/BBH_{ib}_{isb}_{which}_{modes_name}_n{n}_s{seed}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z['W'], z['sigma'], z['rows'], z['ext']
    rng = np.random.default_rng(seed)
    pool = subbank_params(ib, isb, which)
    idx = rng.choice(len(pool), size=n, replace=n > len(pool))
    rows = pool[idx]
    ext = draw_extrinsic(n, rng)
    modes = MODES_HM if modes_name == 'HM' else MODES_22
    W, sigma, _ = generate(ib, isb, rows, ext, modes=modes, ncores=ncores)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, W=W, sigma=sigma, rows=rows, ext=ext)
    return W, sigma, rows, ext


# ----------------------------------------------------------------------------- SVD
def svd_basis(W, kmax):
    """Orthonormal basis (rows) spanning the training signals W via the Gram matrix.
    Returns B [k, L] complex64 and singular values^2 (all)."""
    G = W @ W.conj().T                       # n x n (complex64 GEMM)
    G = G.astype(np.complex128)
    lam, V = np.linalg.eigh(G)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    k = min(kmax, int(np.sum(lam > lam[0] * 1e-12)))
    B = (V[:, :k].conj().T.astype(np.complex64) @ W) / np.sqrt(lam[:k])[:, None].astype(np.float32)
    return B.astype(np.complex64), lam


# ----------------------------------------------------------------------------- effectualness
def shifted_coeffs(H, B, f, taus, base=None, chunk=256):
    """Yield (tau index, C) with C[i, k] = <H_i shifted by base_i + tau, B_k>."""
    for it, tau in enumerate(taus):
        C = np.empty((len(H), len(B)), np.complex64)
        for s in range(0, len(H), chunk):
            t = tau if base is None else (base[s:s + chunk, None] + tau)
            ph = np.exp(2j * np.pi * np.atleast_2d(t) * f[None, :]).astype(np.complex64)
            C[s:s + chunk] = (H[s:s + chunk] * ph) @ B.conj().T
        yield it, C


def coarse_taus(H, B, f, half_width=40e-3, step=None):
    """Per-signal time shift maximizing the projection norm on a coarse grid (stage 1)."""
    if step is None:
        step = 0.25e-3 if f[-1] > 600 else 0.5e-3
    grid = np.arange(-half_width, half_width + 1e-12, step)
    best = np.full(len(H), -1.0)
    tbest = np.zeros(len(H))
    for it, C in shifted_coeffs(H, B, f, grid):
        p = np.sum(np.abs(C) ** 2, axis=1)
        upd = p > best
        best[upd], tbest[upd] = p[upd], grid[it]
    return tbest, step


def fine_offsets(step, n=17):
    return np.linspace(-step, step, n)


def projection_effectualness(H, B, f, ks, base, offsets):
    """eff[i, j] = sqrt(max_tau sum_{k<ks[j]} |<H_i(tau), B_k>|^2), tau = base_i + offsets.
    Also returns the coefficients at the best shift for the full basis."""
    ks = np.asarray(ks)
    best = np.zeros((len(H), len(ks)))
    best_full = np.full(len(H), -1.0)
    best_C = np.zeros((len(H), len(B)), np.complex64)
    for it, C in shifted_coeffs(H, B, f, offsets, base):
        cs = np.cumsum(np.abs(C) ** 2, axis=1)
        best = np.maximum(best, cs[:, ks - 1])
        upd = cs[:, -1] > best_full
        best_full[upd] = cs[upd, -1]
        best_C[upd] = C[upd]
    return np.sqrt(best), best_C


def library_effectualness(H, B, f, A_lib, k, base, offsets, chunk_lib=20000):
    """Max over library samples and time of |<P_K H(tau), a_j>| with a_j the unit-normalized
    projections (rows of A_lib[:, :k], coefficients in basis B) of library signals."""
    A = A_lib[:, :k]
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    best = np.zeros(len(H))
    for it, C in shifted_coeffs(H, B[:k], f, offsets, base):
        for s in range(0, len(A), chunk_lib):
            ov = np.abs(C @ A[s:s + chunk_lib].conj().T)
            best = np.maximum(best, ov.max(axis=1))
    return best


def full_time_projection(H, B, i0, nfft=FFTSIZE):
    """Exact max over all circular time shifts of the projection norm (validation)."""
    out = np.zeros(len(H))
    for i, h in enumerate(H):
        X = np.zeros((len(B), nfft // 2 + 1), np.complex64)
        X[:, i0:i0 + B.shape[1]] = h[None, :] * B.conj()
        # complex overlap time series: z_k(tau) = sum_f h conj(b) e^{2 pi i f tau}
        Z = np.fft.ifft(np.concatenate([X, np.zeros((len(B), nfft - X.shape[1]), np.complex64)],
                                       axis=1), axis=1) * nfft
        out[i] = np.sqrt(np.max(np.sum(np.abs(Z) ** 2, axis=0)))
    return out


def weighted_quantile(x, q, w=None):
    x = np.asarray(x)
    if w is None:
        return np.quantile(x, q)
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / np.sum(w)
    return np.interp(q, cw, x[o])


def cached_basis(ib, isb, n_train, kmax, seed=11, modes_name='HM'):
    """SVD basis of the cached training signals (computed once, then loaded)."""
    path = f"{PROJ}/cache/basis_BBH_{ib}_{isb}_{modes_name}_n{n_train}_s{seed}_k{kmax}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z['B'], z['lam']
    W, _, _, _ = cached_signals(ib, isb, 'train', n_train, seed=seed, modes_name=modes_name)
    B, lam = svd_basis(W, kmax)
    np.savez(path, B=B, lam=lam)
    return B, lam
