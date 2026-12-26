"""Data for the TikZ summary figure (fig_summary.tex) -> report/fig_summary_data/*.dat. BBH-2 region; read-only on all inputs.
signals: whitened test signals (real part, time domain) from the precessing, eccentric and eccentric+precessing sets;
basis: leading SVD basis vectors (precessing basis); cut: 16-subspace energy of one noise realisation with one injected
precessing signal, with the p = 1e-3 threshold measured on the harness noise (fig_method_data.npz: thr_cut);
z_k: single filter outputs of the same stretch; rho: |rho| of nearby points and extrinsic draws at the peak;
library: all 4989 points, the m = 64 points nearest to theta_star at the peak of that injection.
Usage: IB=2 POP=1 nice python fig_summary_data.py [scan]   (scan: contact sheet of candidate signals)"""
import os, sys, zipfile
os.environ.setdefault('IB', '2'); os.environ.setdefault('POP', '1')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '4')
from pathlib import Path
import numpy as np, scipy.fft as sfft
PP = Path('@RUNS@'); sys.path.insert(0, str(PP / 'precessing/scripts'))
import pfw, pmsl, p5sub
fw = pfw.fw; N, DT = fw.FFTSIZE, fw.DT; i0, i1 = fw.band(2); L = i1 - i0; f = np.arange(i0, i1) / (N * DT)
OUT = PP / 'report/fig_summary_data'; OUT.mkdir(exist_ok=True)
SIGS = {'P': PP / 'precessing/cache/sig_BBH_2_test_P_pop_n4000_s22.npz',
        'E': PP / 'ecc/cache/sig_BBH_2_test_E_pop_e0.4_f10_n2000_s22.npz',
        'TP': PP / 'ecc/cache/sig_BBH_2_test_TP_pop_e0.4_f10_g0.1_n2000_s23.npz'}
PICK = {'P': 39, 'E': 181, 'TP': 569}
RHO, SEED = 9.0, 3          # injected SNR and noise seed of the cut / library example


def npz_rows(path, name, idx):
    """Rows of an uncompressed npz member without loading it."""
    z = zipfile.ZipFile(path); info = z.getinfo(name + '.npy'); assert info.compress_type == 0
    with z.open(info) as g:
        v = np.lib.format.read_magic(g); shape, fo, dt = np.lib.format._read_array_header(g, v); off = g.tell()
        out = []
        for i in idx:
            g.seek(off + int(i) * int(np.prod(shape[1:])) * dt.itemsize)
            out.append(np.frombuffer(g.read(int(np.prod(shape[1:])) * dt.itemsize), dt).reshape(shape[1:]))
    return np.stack(out)


def td(F):
    X = np.zeros((len(F), N), np.complex64); X[:, i0:i1] = F
    return sfft.fftshift(sfft.ifft(X, axis=1, workers=4) * N, axes=1).real      # t = 0 at N/2


t = (np.arange(N) - N // 2) * DT
if len(sys.argv) > 1:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(8, 3, figsize=(16, 14))
    for c, (k, p) in enumerate(SIGS.items()):
        z = np.load(p); r, e = z['rows'], z['ext']
        ok = (r[:, 0] + r[:, 1] < 50)
        if k != 'E':
            ok &= (np.hypot(r[:, 2], r[:, 3]) > 0.6) & (np.abs(np.cos(e[:, 0])) < 0.5) & (r[:, 1] / r[:, 0] < 0.6)
        if k != 'P':
            ok &= r[:, 4 if k == 'E' else 8] > (0.33 if k == 'E' else 0.27)
        i = np.nonzero(ok)[0][:8]; h = td(npz_rows(p, 'W', i)); s = (t > -1.6) & (t < .3)
        for a, x, ii in zip(ax[:, c], h, i):
            a.plot(t[s], x[s], lw=.6); a.set_title(f'{k} {ii} ' + ' '.join(f'{q:.2f}' for q in r[ii]), fontsize=7)
    fig.tight_layout(); fig.savefig(sys.argv[1]); sys.exit()


def dump(name, *cols):
    np.savetxt(OUT / f'{name}.dat', np.c_[cols], fmt='%.5g')


# signals: strain (whitening undone), scaled to unit maximum
fw._init_worker(2, 0); wt = fw._G['wt']
T0, T1 = -1.35, 0.08
s = np.nonzero((t > T0) & (t < T1))[0]
for k, p in SIGS.items():
    W = npz_rows(p, 'W', [PICK[k]])
    x = td(W / wt)[0][s]; dump(f'sig_{k}', t[s], x / np.abs(x).max())
    r = np.load(p)['rows'][PICK[k]]; print(k, r.round(2))

# basis
B = npz_rows(PP / 'precessing/cache/basis_BBH_2_P_n8000_s12_k800.npz', 'B', range(100))
for k in (0, 1, 2, 99):
    x = td(B[k:k + 1])[0]; c = np.abs(x) ** 2; ic = int((np.arange(N) * c).sum() / c.sum())
    ss = np.nonzero((t > -0.5) & (t < 0.15))[0]; dump(f'basis_{k + 1}', t[ss], x[ss] / np.abs(x[ss]).max())

# one stretch of noise + injection through the K = 100 filters and the 16-subspace cut
rng = np.random.default_rng(SEED)
d = (rng.standard_normal(L) + 1j * rng.standard_normal(L)).astype(np.complex64)
H = npz_rows(SIGS['P'], 'W', [PICK['P']])[0]; tinj = 20.0
d = d + RHO * H * np.exp(-2j * np.pi * f * tinj).astype(np.complex64)
X = np.zeros((100, N), np.complex64); X[:, i0:i1] = d[None] * B.conj()
Z = (sfft.ifft(X, axis=1, workers=4) * N).T
E = p5sub.gate(np.ascontiguousarray(Z), p5sub.get_P(2, 100))
thr = float(np.load(PP / 'report/fig_method_data.npz')['thr_cut'])
ii = int(round(tinj / DT)); far = np.abs(np.arange(N) - ii) > 2048
print('threshold', thr, 'noise pass fraction', (E[far] > thr).mean(), 'peak', E[ii - 40:ii + 40].max())
ss = np.arange(ii - 2048, ii + 700); dump('cut', (ss - ii) * DT, E[ss]); print('window samples above', (E[ss] > thr).sum(), 'of', len(ss))
for k in (0, 1, 2, 3, 4, 99):   # single matched-filter outputs |z_k(t)|, in units of the noise rms
    dump(f'z_{k + 1}', (ss - ii) * DT, np.abs(Z[ss, k]) / np.sqrt((np.abs(Z[far, k]) ** 2).mean())); print('z', k + 1, 'max', np.loadtxt(OUT / f'z_{k + 1}.dat')[:, 1].max())
(OUT / 'thr.tex').write_text(f'\\def\\CutThr{{{thr:.2f}}}\n')

# library
z = np.load(PP / 'precessing/cache/pool_BBH_2_P_n24000_K100_no48.npz')
lib = np.load(PP / 'precessing/results/p2y_BBH2_lib_P_n24000_K100_no48_K100_r8_theta0.95.npy')
Q, W, _ = pmsl.compress(pmsl.modes_from_pool(z['C'][lib][:, :, :100], z['iota'], z['phi']), 8)
r = z['rows'][lib]; u = Q[:, 0]; ip = ii - 40 + int(E[ii - 40:ii + 40].argmax())
js = int((np.abs(Z[ip] @ u.conj().T) ** 2).argmax()); nb = np.argsort(-np.abs(u[js].conj() @ u.T))[:64]; assert js in nb[:1]
mc = (r[:, 0] * r[:, 1]) ** .6 / (r[:, 0] + r[:, 1]) ** .2; ce = (r[:, 0] * r[:, 4] + r[:, 1] * r[:, 7]) / (r[:, 0] + r[:, 1])
o = np.setdiff1d(np.arange(len(lib)), nb)
dump('lib_all', mc[o], ce[o]); dump('lib_near', mc[nb[1:]], ce[nb[1:]]); dump('lib_star', mc[[js]], ce[[js]])
q = np.load(SIGS['P'])['rows'][PICK['P']]; print('N_theta', len(lib), 'star', mc[js], ce[js], 'inj Mc', (q[0] * q[1]) ** .6 / (q[0] + q[1]) ** .2,
      'chi_eff', (q[0] * q[4] + q[1] * q[7]) / (q[0] + q[1]), 'near range', mc[nb].min(), mc[nb].max(), ce[nb].min(), ce[nb].max(), 'all', mc.min(), mc.max())

# |rho_{theta eps}| at the peak: 64 points x the 256 extrinsic draws of the harness; the figure shows a 5 x 10 excerpt
ce = pmsl.ext_coeffs(fw.draw_extrinsic(256, np.random.default_rng(99)))
v = np.einsum('ei,jir->jer', ce, W[nb]); y = np.einsum('jrk,k->jr', Q[nb].conj(), Z[ip])
rho = np.abs(np.einsum('jer,jr->je', v.conj(), y)) / np.linalg.norm(v, axis=2)
print('rho max', rho.max(), 'min', rho.min(), 'median', np.median(rho), 'injected', RHO)
COLS = (3, 9, 11, 18, 27)      # schematic positions of 5 of the 64 computed columns in the library (30 drawn columns)
g = rho[:5, :10]; print('excerpt', g.min(), g.max())
(OUT / 'rho.tex').write_text('\\def\\RhoCells{' + ','.join(f'{COLS[a]}/{b}/{85 * (g[a, b] / g.max()) ** 2:.0f}' for a in range(5) for b in range(10)) + '}\n')
