"""Energy-cut statistic and local statistic at every sample around the two-detector injections of precessing/scripts/t1_twodet.py,
from the public package (library rebuilt from scratch).  inj_gate.py START COUNT"""
import sys, time; sys.path.insert(0, '@RUNS@/../..')
import numpy as np, lal
from dotsearch import statistic as st, waveforms as wf
from dotsearch.region import Region
D = '@RUNS@/'; T0 = time.time()
start, count = int(sys.argv[1]), int(sys.argv[2]); reg = Region(2); f = wf.FREQS; L = len(f); DT = wf.DT; WIN, MW = 22, 40
lib = np.load(D + '../../full_runs/output/bbh2/library.npz'); B = lib['B']; ds = st.DotSearch(lib['Q'], lib['W'], lib['weights'], subspaces=lib['subspaces'])
DH, DL = lal.cached_detector_by_prefix['H1'], lal.cached_detector_by_prefix['L1']; GPS = 1e9; GMST = lal.GreenwichMeanSiderealTime(GPS) % (2 * np.pi)
rng = np.random.default_rng(22); th = wf.draw_intrinsic(reg.masses_population_test, 4000, rng); ep = wf.draw_extrinsic(4000, rng)
rng = np.random.default_rng(7); u = rng.uniform(size=4000); RHO = 1 / (1 / 4.0 - u * (1 / 4.0 - 1 / 40.0)); TAU0 = rng.uniform(0, DT, 4000)
tH = np.arange(-MW, MW + 1) * DT; tL = np.arange(-MW - WIN, MW + WIN + 1) * DT; EL = np.exp(2j * np.pi * np.outer(tL, f)).astype(np.complex64)
def noise(s):
    r = np.random.default_rng(s); return r.standard_normal(L) + 1j * r.standard_normal(L)
def series(d, E):
    Z = ((E * d) @ B.conj().T).astype(np.complex64); return ds.energy(Z), ds.local(Z), (np.abs(Z @ ds.u) ** 2).max(1), (np.abs(Z[:, :5]) ** 2).sum(1)
acc = {k: [] for k in 'idx signet cutH locH x1H e5H cutL locL x1L e5L'.split()}
for i in range(start, start + count):
    r = np.random.default_rng(3 * 10 ** 6 + i); ra = r.uniform(0, 2 * np.pi, 1)[0]; dec = np.arcsin(r.uniform(-1, 1, 1))[0]; psi = r.uniform(0, np.pi, 1)[0]
    FH, FL = (lal.ComputeDetAMResponse(x.response, ra, dec, psi, GMST) for x in (DH, DL)); dt = lal.TimeDelayFromEarthCenter(DL.location, ra, dec, GPS) - lal.TimeDelayFromEarthCenter(DH.location, ra, dec, GPS)
    hp, hc = wf.polarizations(th[i], ep[i, 0], ep[i, 1], wf.arrival_time(th[i, 0], th[i, 1], th[i, 4], th[i, 7], reg))
    hH = FH[0] * hp + FH[1] * hc; hL = (FL[0] * hp + FL[1] * hc) * np.exp(-2j * np.pi * f * dt); sn = np.sqrt((np.abs(hH) ** 2).sum() + (np.abs(hL) ** 2).sum())
    a = RHO[i] / sn * np.exp(-2j * np.pi * f * TAU0[i])
    v = (i, sn, *series((a * hH + noise(10 ** 6 + i)).astype(np.complex64), EL[WIN:-WIN]), *series((a * hL + noise(2 * 10 ** 6 + i)).astype(np.complex64), EL))
    for k, x in zip(acc, v): acc[k].append(x)
    if i in (start, start + 19): print(i, round(time.time() - T0, 1), flush=True)
np.savez(D + f'report/twodet_cut/g_{start}.npz', **{k: np.array(v) for k, v in acc.items()}); print('done', round(time.time() - T0, 1))
