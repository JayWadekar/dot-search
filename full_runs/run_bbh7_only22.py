"""dot-search built only for quasi-circular (2,2) signals, against the (2,2)-only bank of BBH-7 (90 templates).  Aligned spins, q > 1/18: masses, spins, noise and
SNRs as in Fig. 7b, but IMRPhenomXAS waveforms ((2,2) mode).  One template per library point (r = 1); amplitude and phase marginalized analytically.   
Usage: python run_bbh7_only22.py NPROC   (5 min with 24 processes; writes out/; the paper uses 10 basis vectors)"""
import os, sys, json, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ[v] = '1'
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; sys.path.insert(0, D); os.makedirs('out', exist_ok=True)
import numpy as np, lal, lalsimulation as ls
from multiprocessing import Pool
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from dotsearch import waveforms as wf, simulate as sim, library as lb, statistic as st, vt, cost, effectualness as ef
from dotsearch.region import Region
from dotsearch.template_bank import TemplateBank
T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:5.0f}]', *a, flush=True); NP = int(sys.argv[1]); reg = Region(7); NSEG = 384
z = np.load(wf.INPUTS / 'bbh7_aligned_masses.npz'); COVER, TRAIN, TEST = z['cover'], z['population_train'], z['population_test']
def draw(p, n, r): return p[r.choice(len(p), n, replace=n > len(p))]
def wave(x):
    m1, m2, a, b = x; h, _ = ls.SimInspiralChooseFDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, a, 0, 0, b, 1e6 * lal.PC_SI, 0., 0., 0., 0., 0., wf.FREQS[1] - wf.FREQS[0], 15., wf.FREQS[-1], 15., None, ls.IMRPhenomXAS)
    s = h.data.data[wf.I0:wf.I0 + len(wf.FREQS)] * wf.WHITENING * np.exp(-1j * wf.arrival_time(m1, m2, a, b, reg) * wf.FREQS); n = np.linalg.norm(s); return (s / n).astype(np.complex64), n
def waves(p):
    with Pool(NP) as q: r = q.map(wave, p, chunksize=16)
    return np.stack([x[0] for x in r]), np.array([x[1] for x in r])
G = st.amplitude_phase_marginalization()
def stat(Z, th, l):
    """2 ln sum_j pi_j exp g(|rho_j|) over the 64 points nearest to theta_star; samples below the energy cut: -inf.  th None: no cut, all points."""
    U, lp, nb = l; out = np.full(len(Z), -np.inf); k = np.ones(len(Z), bool) if th is None else (np.abs(Z[:, :5]) ** 2).sum(1) >= th; i = np.nonzero(k)[0]
    for c in np.array_split(i, len(i) // 20000 + 1):
        if len(c): R = np.abs(Z[c] @ U.conj().T); x = G[np.minimum((R * 200).astype(int), 8000)] + lp; out[c] = 2 * logsumexp(x if th is None else np.take_along_axis(x, nb[R.argmax(1)], 1), axis=1)
    return out
def penalty(x, U, B): R = np.abs(U.conj() @ (B.conj() @ x)); return sim.chi2_penalty(x, U[np.argsort(R)[::-1][:20]] @ B)
def nseg(a):
    i, K = a; d = sim.noise(5000 + i); Zf = sim.matched_filter(d, B[:K], 1).T; o = []
    for t in (TH[K], None):
        x = stat(Zf, t, LIB[K]); top, at = sim.loudest_per_bin(x); k = np.argsort(top)[::-1][:8]; k = k[np.isfinite(top[k])]; o += [top[k], np.array([top[j] - penalty(sim.shift(d, at[j] * wf.DT), LIB[K][0], B[:K]) for j in k])]
    return o
def inj(i):
    d = I.data(i); o = []; Zb = sim.matched_filter_near(d, B); x = (np.abs(sim.matched_filter_near(d, F)) ** 2 + 2 * bank.log_prior).max(1); k = x.argmax(); s = x[k]
    o.append((s, s - (sim.chi2_penalty(y := sim.shift(d, sim.WINDOW[k]), bank.best_templates_22(y)) if s > 8 else 0)))
    for K in KS:
        for t in (TH[K], None): x = stat(Zb[:, :K], t, LIB[K]); k = x.argmax(); s = x[k]; o.append((s, s - (penalty(sim.shift(d, sim.WINDOW[k]), LIB[K][0], B[:K]) if s > 8 else 0)))
    return o
E = np.exp(2j * np.pi * np.outer(np.arange(-10e-3, 10e-3 + 1e-9, 2.5e-4), wf.FREQS)).astype(np.complex64)
def match(i):
    X = E * S[i]; Y = X @ B.conj().T; e = [np.abs(X @ F.conj().T).max()]
    for K in KS: e += [np.abs(Y[:, :K] @ LIB[K][0].conj().T).max(), np.sqrt((np.abs(Y[:, :K]) ** 2).sum(1).max())]
    return e
if __name__ == '__main__':
    r = np.random.default_rng(12); A, _ = waves(np.r_[draw(COVER, 3000, r), draw(TRAIN, 3000, r)]); r = np.random.default_rng(5); C, _ = waves(np.r_[draw(COVER, 2000, r), draw(TRAIN, 2000, r)]); P, _ = waves(draw(TRAIN, 6000, np.random.default_rng(33)))
    r = np.random.default_rng(22); th = draw(TEST, 4000, r); S, n = waves(th); e = wf.draw_extrinsic(4000, r); c = np.cos(e[:, 0]); sg = n * np.hypot(e[:, 2] * (1 + c * c) / 2, e[:, 3] * c); log('waveforms')
    with threadpool_limits(NP): B, lam = lb.svd_basis(A, 60)
    log('basis; lost power', {k: float('%.1e' % (lam[k:].sum() / lam.sum())) for k in (5, 10, 15, 20, 30, 40)}); KS = (10, 15, 20, 30); LIB, TH = {}, {}; MATCH = float(os.environ.get('MATCH', .97)); T = lb.shift_matrices(B, lb.TIME_SHIFTS)
    CB, PB = C @ B.conj().T, P @ B.conj().T
    for K in KS:
        V = CB[:, :K] / np.linalg.norm(CB[:, :K], axis=1, keepdims=True); Vt = np.stack([V @ t[:K, :K] for t in T]); cov = np.zeros(len(V)); lib = []
        for i in np.random.default_rng(23).permutation(len(V)):
            if cov[i] < MATCH: lib.append(i); cov = np.maximum(cov, np.abs(Vt @ V[i].conj()).max(0))
        U = V[lib]; Q = PB[:, :K]; Q = Q / np.linalg.norm(Q, axis=1, keepdims=True); a = np.max([np.abs((Q @ t[:K, :K]) @ U.conj().T) for t in T], 0).argmax(1); w = np.maximum(np.bincount(a, minlength=len(U)), .5)
        LIB[K] = (U.astype(np.complex64), np.log(w / w.sum()), np.argsort(-np.abs(U @ U.conj().T), 1)[:, :64]); 
        x = np.concatenate([(np.abs(sim.matched_filter(sim.noise(5000 + i), B[:5], NP)) ** 2).sum(0) for i in range(16)]) if K == KS[0] else x; TH[K] = float(np.quantile(x, 1 - 1e-3))
    log('library points', {k: len(v[0]) for k, v in LIB.items()}, 'cut', TH[10]); bank = TemplateBank(reg); F = bank.filters[:, 0]; I = sim.Injections(S, sg)
    with Pool(NP) as p:
        m = np.array(p.map(match, range(2000), chunksize=16)); log('match'); q = p.map(inj, range(4000), chunksize=16); log('injections'); N = {K: p.map(nseg, [(i, K) for i in range(NSEG)], chunksize=2) for K in KS}; log('noise')
    a = np.load(D + 'data/vt_events/bbh7_aligned.npz'); ev = {k: a[k] for k in a.files if k.startswith('noise_b22') and 'ext' not in k}; ev.update(nseg=a['nseg'], T_seg=a['T_seg'], weight=I.weight); q = np.array(q, float); ev['inj_b22'], ev['inj_b22_chi2'] = q[:, 0].T
    for j, K in enumerate(KS):
        for g, s in enumerate((f'K{K}', f'K{K}nocut')):
            ev[f'noise_{s}'], ev[f'noise_{s}_chi2'] = (np.concatenate([o[2 * g + t] for o in N[K]]) for t in (0, 1)); ev[f'noise_{s}_seg'] = np.repeat(np.arange(NSEG), [len(o[2 * g]) for o in N[K]]); ev[f'inj_{s}'], ev[f'inj_{s}_chi2'] = q[:, 1 + 2 * j + g].T
    np.savez_compressed('out/events.npz', **ev); np.savez('out/eff.npz', m=m, weight=sg[:2000] ** 3, KS=KS); W = sg[:2000] ** 3; b = cost.template_bank(90); print('bank: 1%% eff %.3f, cost %.3f us' % (ef.quantile(m[:, 0], W), b))
    for j, K in enumerate(KS):
        J = len(LIB[K][0]); c1 = cost.dot_search(K, 1, J, m=min(64, J), n_epsilon=1)['total']; c2 = K * cost.FFT + J * (cost.product(K) + cost.ABS + cost.ORIENTATION)
        for s, c in ((f'K{K}', c1), (f'K{K}nocut', c2)): print(f'{s:9s} J={J} 1% eff {ef.quantile(m[:, 1 + 2 * j], W):.3f} (basis only {ef.quantile(m[:, 2 + 2 * j], W):.3f}) cost {c:.3f} us, bank/dot {b / c:.2f};', *('test=%d %.3f+-%.3f;' % (t, *vt.vt_ratio(ev, s, test=bool(t))) for t in (1, 0)), flush=True)
