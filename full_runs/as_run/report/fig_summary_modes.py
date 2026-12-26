"""(l,m) decomposition of the precessing example signal of fig_summary_data.py (test signal 39, BBH-2) for the TikZ figures
-> fig_summary_data/mode_*.dat. Checks s = sum_alpha kappa_alpha(omega) M_alpha(theta) against the stored test signal, and that
rho = conj(kappa W) . (conj(Q) z) / ||kappa W|| reproduces the direct overlap <s|d>/||s|| in the K = 100 basis.
Usage: IB=2 POP=1 nice python fig_summary_modes.py"""
import sys; sys.argv = sys.argv[:1]
import os; os.environ.setdefault('IB', '2'); os.environ.setdefault('POP', '1')
import numpy as np, scipy.fft as sfft
from pathlib import Path
PP = Path('@RUNS@'); sys.path.insert(0, str(PP / 'precessing/scripts'))
import pfw, pmsl
fw = pfw.fw; N, DT = fw.FFTSIZE, fw.DT; i0, i1 = fw.band(2); I = 39
OUT = PP / 'report/fig_summary_data'
z = np.load(PP / 'precessing/cache/sig_BBH_2_test_P_pop_n4000_s22.npz'); row, ext = z['rows'][I], z['ext'][I]
import zipfile
def rows(path, name, n):
    f = zipfile.ZipFile(path).open(name + '.npy'); v = np.lib.format.read_magic(f); sh, _, dt = np.lib.format._read_array_header(f, v)
    b = f.tell(); m = int(np.prod(sh[1:])); f.seek(b + n[0] * m * dt.itemsize)
    return np.frombuffer(f.read(len(n) * m * dt.itemsize), dt).reshape(len(n), *sh[1:])
s = rows(PP / 'precessing/cache/sig_BBH_2_test_P_pop_n4000_s22.npz', 'W', [I])[0]
B = rows(PP / 'precessing/cache/basis_BBH_2_P_n8000_s12_k800.npz', 'B', range(100))
pfw.init_worker(2); wt = pfw._G['wt']
rng = np.random.default_rng(1); io = np.arccos(rng.uniform(-1, 1, 48)); ph = rng.uniform(0, 2 * np.pi, 48)
C = np.empty((1, 96, i1 - i0), complex)
for k in range(48):
    C[0, 2 * k], C[0, 2 * k + 1] = pfw.polarizations(row, io[k], ph[k])
M = pmsl.modes_from_pool(C, io, ph)[0]; kap = pmsl.ext_coeffs(ext[None])[0]
sm = kap @ M; nrm = np.linalg.norm(sm); print('decomposition error', np.linalg.norm(sm / nrm - s))
MB = (M @ B.conj().T)[None]; Q, W, res = pmsl.compress(MB, 8); print('rank-8 residual', res)
zd = rng.standard_normal(100) + 1j * rng.standard_normal(100)
v = kap @ W[0]; direct = np.vdot(kap @ MB[0], zd) / np.linalg.norm(kap @ MB[0]); fac = np.vdot(v, Q[0].conj() @ zd) / np.linalg.norm(v)
print('rho direct', direct, 'factorized', fac)
lab = pmsl.LM * 2; p = np.linalg.norm(kap[:, None] * M, axis=1) / nrm; o = np.argsort(-p)[:10]
for a in o: print(lab[a], 'A' if a < 21 else 'B', round(p[a], 3))
t = (np.arange(N) - N // 2) * DT; ss = (t > -1.35) & (t < 0.08)
def td(F):
    X = np.zeros(N, complex); X[i0:i1] = F / wt; return sfft.fftshift(sfft.ifft(X)).real[ss]
h = td(s); np.savetxt(OUT / 'mode_sum.dat', np.c_[t[ss], h / abs(h).max()], fmt='%.5g')
for l, m in [(2, 2), (2, 1), (2, 0), (3, 3), (4, 4), (2, -1), (3, 2)]:
    x = td(M[21 + pmsl.LM.index((l, m))])   # conj h_lm(-f) set: carries most of the power for m > 0; print(l, m, abs(x).max())
    np.savetxt(OUT / f'mode_{l}{m}.dat', np.c_[t[ss], x / abs(x).max()], fmt='%.5g')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(8, 1, figsize=(8, 9))
for a, n in zip(ax, ['sum', '22', '21', '20', '33', '44', '2-1', '32']):
    a.plot(*np.loadtxt(OUT / f'mode_{n}.dat').T, lw=.6); a.set_ylabel(n)
fig.savefig(os.environ.get('CHK', '/tmp/modes.png'))
