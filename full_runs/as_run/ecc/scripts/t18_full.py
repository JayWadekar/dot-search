"""T18: ungated full-library statistic for the TP library of t13_harness.py (the 'no cut + global marg.' point, as lib_full of
q5/q15 E+HM): mlr = 2 ln sum_{j in all J} exp L_j, L_j as the harness LOCAL kernel (same NE 512 draws, weights, Q). Noise: computed on
the harness pre-gate rows (E5 > 21.16, ~2% of samples; as the E-library harness mlr), -inf elsewhere. Injections: the pre-gate rows of the 81 lags (as noise). The pruned kernel (full_kernel) gave no speed-up on noise (all points contribute at
low SNR); full_kernel_exact is used.
Harness globals by import (t13_harness, argv noise 0 0). Env: TAGH, LIBC (as t13_harness), NBLAS.
Usage: python t18_full.py noise S C | inj T<seed> START COUNT  -> results/t13_<TAGH>/full_noise{iseg}.npz, full_inj_T<seed>_<OFF+START>.npz"""
import os, sys, time
import numpy as np
import numba
ARGV = list(sys.argv); sys.argv = ['t13_harness.py', 'noise', '0', '0']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t13_harness as H  # noqa: E402
J, R, NE = H.J, H.R, H.NE; QH, WN, LW, GT, INV = H.QH, H.WN, H.LW, H.GT, H.INV
log = H.log


@numba.njit(parallel=True, fastmath=True, cache=True)
def full_kernel(Y, WN, LW, LWM, gt, inv, R, out):
    """Y (T, J R) = Z Q^H; out[t] = 2 ln sum_j sum_e exp(gt(|<y_j, wn_je>|) + LW_je). Exact pruning: |<y_j, wn_je>| <= |y_j| (wn unit)
    and gt increasing, so point j contributes <= exp(gt(|y_j|) + max_e LW_je); points with that bound below (exact L of the
    best-bound point) - 25 are skipped (total neglected <= J e^-25 relative)."""
    T = Y.shape[0]; J = WN.shape[0]; NE = WN.shape[2]; ng = len(gt)
    for t in numba.prange(T):
        bnd = np.empty(J, np.float32)
        for j in range(J):
            n2 = np.float32(0.)
            for k in range(R):
                a = Y[t, j * R + k]; n2 += a.real * a.real + a.imag * a.imag
            ix = int(np.sqrt(n2) * inv)
            if ix > ng - 1:
                ix = ng - 1
            bnd[j] = gt[ix] + LWM[j]
        jb = np.argmax(bnd); cut = np.float32(-1e30); first = True
        tot_m = np.float32(-1e30); tot_s = np.float32(0.)
        for jj in range(J + 1):
            j = jb if jj == 0 else jj - 1
            if jj > 0 and (j == jb or bnd[j] < cut):
                continue
            vmax = np.float32(-1e30); s = np.float32(0.)
            for e in range(NE):
                re = np.float32(0.); im = np.float32(0.)
                for k in range(R):
                    a = Y[t, j * R + k]; b = WN[j, k, e]
                    re += a.real * b.real - a.imag * b.imag
                    im += a.real * b.imag + a.imag * b.real
                ix = int(np.sqrt(re * re + im * im) * inv)
                if ix > ng - 1:
                    ix = ng - 1
                v = gt[ix] + LW[j, e]
                if v > vmax:
                    s = s * np.exp(vmax - v) + np.float32(1.); vmax = v
                else:
                    s += np.exp(v - vmax)
            lj = vmax + np.log(s)
            if first:
                cut = lj - np.float32(25.); first = False
            if lj > tot_m:
                tot_s = tot_s * np.exp(tot_m - lj) + np.float32(1.); tot_m = lj
            else:
                tot_s += np.exp(lj - tot_m)
        out[t] = 2 * (tot_m + np.log(tot_s))


@numba.njit(parallel=True, fastmath=True, cache=True)
def full_kernel_exact(Y, WN, LW, gt, inv, R, out):
    T = Y.shape[0]; J = WN.shape[0]; NE = WN.shape[2]; ng = len(gt)
    for t in numba.prange(T):
        tot_m = np.float32(-1e30); tot_s = np.float32(0.)
        for j in range(J):
            for e in range(NE):
                re = np.float32(0.); im = np.float32(0.)
                for k in range(R):
                    a = Y[t, j * R + k]; b = WN[j, k, e]
                    re += a.real * b.real - a.imag * b.imag
                    im += a.real * b.imag + a.imag * b.real
                ix = int(np.sqrt(re * re + im * im) * inv)
                if ix > ng - 1:
                    ix = ng - 1
                v = gt[ix] + LW[j, e]
                if v > tot_m:
                    tot_s = tot_s * np.exp(tot_m - v) + np.float32(1.); tot_m = v
                else:
                    tot_s += np.exp(v - tot_m)
        out[t] = 2 * (tot_m + np.log(tot_s))


LWM = np.ascontiguousarray(LW.max(axis=1)).astype(np.float32)


def full_rows(Z):
    out = np.empty(len(Z), np.float32)
    for c in range(0, len(Z), 128):
        Y = np.ascontiguousarray(Z[c:c + 128] @ QH); o = np.empty(len(Y), np.float32); full_kernel_exact(Y, WN, LW, GT, INV, R, o); out[c:c + 128] = o
    return out


MODE = ARGV[1]
if MODE == 'test':   # pruned vs exact on noise segment 0 pre-gate rows (first 256)
    rng = np.random.default_rng(5000); n_fd = (rng.standard_normal(H.L) + 1j * rng.standard_normal(H.L)).astype(np.complex64)
    Zt = np.ascontiguousarray(H.ifft_rows(n_fd, H.BK).T); g = (np.abs(Zt[:, :5]) ** 2).sum(axis=1); rr = np.argsort(g)[::-1][:256]
    Y = np.ascontiguousarray(np.ascontiguousarray(Zt[rr], dtype=np.complex64) @ QH); a = np.empty(256, np.float32); b = np.empty(256, np.float32)
    t0 = time.time(); full_kernel(Y, WN, LW, LWM, GT, INV, R, a); t1 = time.time(); full_kernel_exact(Y, WN, LW, GT, INV, R, b); t2 = time.time()
    t0 = time.time(); full_kernel(Y, WN, LW, LWM, GT, INV, R, a); t1 = time.time(); full_kernel_exact(Y, WN, LW, GT, INV, R, b); t2 = time.time()
    log('pruned', f'{t1-t0:.2f}s exact', f'{t2-t1:.2f}s max |diff|', float(np.abs(a - b).max()), 'range', float(b.min()), float(b.max()))
    sys.exit()
if MODE == 'noise':
    S0, C = int(ARGV[2]), int(ARGV[3])
    for iseg in range(S0, S0 + C):
        path = f'{H.OUT}/full_noise{iseg}.npz'
        if os.path.exists(path):
            continue
        t0 = time.time(); rng = np.random.default_rng(5000 + iseg)
        n_fd = (rng.standard_normal(H.L) + 1j * rng.standard_normal(H.L)).astype(np.complex64)
        Zt = np.ascontiguousarray(H.ifft_rows(n_fd, H.BK).T)
        gate = (np.abs(Zt[:, :5]) ** 2).sum(axis=1); rows = np.nonzero(gate > H.E5_PRE)[0]
        ref = np.load(f'{H.OUT}/noise_seg{iseg}.npz')['pre']; assert np.array_equal(np.nonzero(ref)[0], rows), iseg
        full = np.full(len(Zt), -np.inf, np.float32); full[rows] = full_rows(np.ascontiguousarray(Zt[rows], dtype=np.complex64))
        np.savez(path + '.tmp.npz', full=full); os.replace(path + '.tmp.npz', path)
        log('full noise', iseg, f'{time.time()-t0:.0f}s', 'rows', len(rows), 'max', float(full.max()))
else:
    SET, START, COUNT = ARGV[2], int(ARGV[3]), int(ARGV[4]); SEED = int(SET[1:]); OFF = (SEED - 23) * 2000
    z = np.load(f'{H.tew.EPROJ}/cache/sig_BBH_2_test_TP_pop_e0.4_f10_g0.1_n2000_s{SEED}.npz'); Hs = z['W']
    rng = np.random.default_rng(7 + SEED - 23); n = len(Hs)
    u = rng.uniform(size=n); rho = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); tau0 = rng.uniform(0, H.fw.DT, n)
    Mw = 40; tm = np.arange(-Mw, Mw + 1) * H.fw.DT; f = H.f
    E = np.exp(2j * np.pi * np.outer(tm, f)).astype(np.complex64); BKH = np.ascontiguousarray(H.BK.conj().T)
    sel = list(range(START, min(START + COUNT, n))); acc = []
    for k, i in enumerate(sel):
        if k % 50 == 0:
            log('full inj', k, 'of', len(sel))
        rng_i = np.random.default_rng(10 ** 6 + 10 ** 5 + OFF + i)
        n_fd = (rng_i.standard_normal(H.L) + 1j * rng_i.standard_normal(H.L)).astype(np.complex64)
        d = rho[i] * Hs[i] * np.exp(-2j * np.pi * f * tau0[i]).astype(np.complex64) + n_fd
        Zi = np.ascontiguousarray((E * d[None]) @ BKH, dtype=np.complex64); rr = np.nonzero((np.abs(Zi[:, :5]) ** 2).sum(axis=1) > H.E5_PRE)[0]
        o = np.full(len(Zi), -np.inf, np.float32); o[rr] = full_rows(np.ascontiguousarray(Zi[rr])) if len(rr) else o[rr]; acc.append(o)   # pre-gate rows only
    np.savez(f'{H.OUT}/full_inj_{SET}_{START + OFF}.npz', idx=np.array(sel) + OFF, full=np.stack(acc))
log('done')
