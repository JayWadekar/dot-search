"""Single-detector statistic of the stored noise segments at the samples in the top PM of the subspace cut only.  noise_sub.py START COUNT"""
import sys; sys.path.insert(0, '@RUNS@/../..')
import numpy as np
from dotsearch import statistic as st, simulate as sim
D = '@RUNS@/'; lib = np.load(D + '../../full_runs/output/bbh2/library.npz'); ds = st.DotSearch(lib['Q'], lib['W'], lib['weights'], subspaces=lib['subspaces'])
for i in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
    s = np.load(D + f'precessing/results/p3_BBH2_P_pop/noise_seg{i}.npz'); Z = np.ascontiguousarray(sim.matched_filter(sim.noise(5000 + i), lib['B']).T); e = ds.energy(Z)
    k = np.nonzero(e >= 26.5)[0]; loc = ds.local(Z[k]); old = s['local'][k, 3]; ok = np.isfinite(old); print(i, 'frac', len(k) / len(e), 'max diff to stored', np.abs(loc[ok] - old[ok]).max(), 'cut diff', np.abs(e - s['sub']).max(), 'new samples', (~ok).sum(), 'their max', loc[~ok].max(), flush=True)
    np.savez(D + f'report/twodet_cut/n_{i}.npz', k=k, loc=loc, cut=e[k])
