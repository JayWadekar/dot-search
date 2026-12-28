"""(2,2)-only and IAS-HM searches with only the templates of the region itself (no neighbouring sub-banks), on the noise and injections of the paper.
run.py noise IB START COUNT | inj IB SET START COUNT NPROC | eff IB SET NPROC | check IB SET         SET: P, E23.., H30.., T23, T24"""
import os, sys, time, copy
D = '@RUNS@/'; sys.path.insert(0, D + '../..')
import numpy as np
from multiprocessing import Pool
from dotsearch import search, simulate as sim, waveforms as wf
from dotsearch.region import Region
O = D + 'ownbank/out/'; T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:6.0f} s]', *a, flush=True)
mode, IB = sys.argv[1], int(sys.argv[2]); OWN = {2: [0, 1, 2], 4: [2, 3], 7: [3, 4]}[IB]; N_TOP = 8
full = search.TemplateBank(Region(IB), neighbours=True); m = np.isin(full.sub_bank, OWN); bank = copy.copy(full); bank.filters, bank.log_prior, bank.sub_bank = full.filters[m], full.log_prior[m], full.sub_bank[m]
if mode != 'check': del full
F = bank.filters; J = len(F); log('templates', J)

def basis(F):
    """V (orthonormal rows), C with F = C @ V."""
    F = F.reshape(-1, F.shape[2]).astype(np.complex64); lam, U = np.linalg.eigh((F @ F.conj().T).astype(np.complex128)); k = lam > 1e-7 * lam[-1]
    V = ((U[:, k] / np.sqrt(lam[k])).conj().T).astype(np.complex64) @ F; C = (F @ V.conj().T).astype(np.complex64); log('bank basis', k.sum(), 'worst norm', (np.abs(C) ** 2).sum(1).min()); return V, C

def templates(Zx, b, F, kind, n=20):
    """Same as TemplateBank.best_templates_*, from the filter outputs Zx (templates, 3) at the trigger."""
    if kind == 'b22': return F[np.argsort(np.abs(Zx[:, 0]))[::-1][:n], 0]
    j = np.nonzero((np.abs(Zx) ** 2).sum(1) > 22.0)[0]; j = j[np.argsort(b.score_hm(Zx[j], j))[::-1][:n]]; T = np.einsum('cm,cmf->cf', Zx[j], F[j]); return T / np.linalg.norm(T, axis=1, keepdims=True)

def signals(s):
    """Signals (unit norm), optimal SNRs, injected SNR, time offset, noise seeds."""
    if s == 'P': S, sg = np.load(O + f'sig{IB}_P_S.npy', mmap_mode='r'), np.load(O + f'sig{IB}_P_sigma.npy'); seed, off = 7, 0
    elif s == 'L41': z = np.load(D + f'pareto/cache/sig_lowq_BBH{IB}_q0.2_n4000_s41.npz'); S, sg = z['W'], z['sigma']; seed, off = 7, 0      # aligned, q < 0.2
    else:
        q = int(s[1:]); f = f'sig_BBH_{IB}_test_TP_pop_e0.4_f10_g0.1_n2000_s{q}' if s[0] == 'T' else f'sig_BBH_{IB}_test_{s[0]}_pop_e0.4_f10_n4000_s{q}'
        z = np.load(D + f'ecc/cache/{f}.npz'); S, sg = z['W'], z['sigma']; seed = 7 + q - 23; off = (q - 23) * (2000 if s[0] == 'T' else 4000)
    r = np.random.default_rng(seed); u = r.uniform(size=len(S)); return S, sg, 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)), r.uniform(0, wf.DT, len(S)), off, 10 ** 6 + (10 ** 5 if s[0] == 'T' else 0) + off

def one(i, b=None, V_=None, C_=None):
    b = b or bank; V_ = V if V_ is None else V_; C_ = C if C_ is None else C_
    S, sg, snr, t0, off, seed = SIG; d = (snr[i] * S[i] * np.exp(-2j * np.pi * wf.FREQS * t0[i]).astype(np.complex64) + sim.noise(seed + i)).astype(np.complex64)
    Y = sim.matched_filter_near(d, V_); Z = (Y @ C_.conj().T).T.reshape(-1, 3, len(sim.WINDOW)); pos = [0]         # C, V: F = C V, <F|d> = conj(C) <V|d>
    def f(h): a = pos[0]; pos[0] += len(h) // 3; return Z[a:pos[0]]
    out = [i + off]
    for kind, x in zip(('b22', 'iashm'), b.statistics(f, len(sim.WINDOW))):
        k = x.argmax(); out += [x[k], x[k] - sim.chi2_penalty(sim.shift(d, sim.WINDOW[k]), templates(Z[:, :, k], b, b.filters, kind)) if x[k] > 8 else x[k]]
    return out

def eff(i):
    P = np.abs(((ESH * SIG[0][i]) @ V.conj().T) @ C.conj().T) ** 2; P = P.reshape(len(ESH), -1, 3); return P[:, :, 0].max() ** .5, P.sum(2).max() ** .5

if mode == 'noise':
    for i in range(int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4])):
        p = O + f'noise{IB}_{i:03d}.npz'
        if os.path.exists(p): continue
        d = sim.noise(5000 + i); out = {}
        for kind, x in zip(('b22', 'iashm'), bank.statistics(lambda h: sim.matched_filter(d, h, int(os.environ['OMP_NUM_THREADS'])), wf.N_SAMPLES)):
            top, at = sim.loudest_per_bin(x); k = np.argsort(top)[::-1][:N_TOP]; new = []
            for a in k:
                y = sim.shift(d, at[a] * wf.DT); Zx = (F.reshape(-1, len(y)) @ y.conj()).conj().reshape(-1, 3); new.append(top[a] - sim.chi2_penalty(y, templates(Zx, bank, F, kind)))
            out[kind + '_0'], out[kind + '_1'] = top[k], np.array(new)
        np.savez(p, **out); log('segment', i)
elif mode == 'inj':
    s = sys.argv[3]; a, n, nproc = (int(x) for x in sys.argv[4:7]); V, C = basis(F); SIG = signals(s); I = range(a, min(a + n, len(SIG[0]))); r = []
    with Pool(nproc) as p:
        for k, x in enumerate(p.imap_unordered(one, I, chunksize=4)):
            r.append(x)
            if k in (100, 1000, 3000): log(k)
    r = np.array(sorted(r)); np.savez(O + f'inj{IB}_{s}_{a}.npz', idx=r[:, 0].astype(int), b22=r[:, 1:3], iashm=r[:, 3:5]); log('done', len(r))
elif mode == 'eff':
    s = sys.argv[3]; V, C = basis(F); SIG = [np.load(D + f'ecc/cache/sig_BBH_{IB}_test_E_pop_e0.4_f10_n2000_s22.npz')['W']] if s == 'E' else signals(s)
    ESH = np.exp(2j * np.pi * np.outer(np.arange(-40e-3, 40e-3 + 1e-9, 2.5e-4), wf.FREQS)).astype(np.complex64)
    with Pool(int(sys.argv[4])) as p: r = np.array(p.map(eff, range(len(SIG[0])), chunksize=8))
    np.savez(O + f'eff{IB}_{s}.npz', eff_b22=r[:, 0], eff_iashm=r[:, 1]); log('done', np.quantile(r, .01, 0))
elif mode == 'check':                      # all sub-banks: must give the stored statistics
    s = sys.argv[3]; SIG = signals(s); V, C = basis(full.filters); name = {'P': 'precessing', 'E': 'eccentric', 'T': 'eccentric_precessing', 'H': 'eccentric_e0.3-0.5'}[s[0]]; e = np.load(D + f'../../data/vt_events/bbh{IB}_{name}.npz')
    for i in (0, 1, 2, 7, 11):
        t = time.time(); o = one(i, full, V, C); print(i, np.round(o[1:], 3), 'stored', [round(float(e[k][i]), 3) for k in ('inj_b22', 'inj_b22_chi2', 'inj_iashm', 'inj_iashm_chi2')], round(time.time() - t, 2), 's', flush=True)
