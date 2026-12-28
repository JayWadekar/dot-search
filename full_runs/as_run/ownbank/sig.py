"""Precessing test signals of the three regions."""
import sys, os; sys.path.insert(0, '@RUNS@/../..')
import numpy as np
from dotsearch import search; from dotsearch.region import Region
for b in (2, 4, 7):
    t, S, sg = search.test_signals(Region(b), 4000, n_cores=30); O = f'@RUNS@/ownbank/out/sig{b}_P_'; np.save(O + 'S.npy', S.astype(np.complex64)); np.save(O + 'sigma.npy', sg)
    e = np.load(f'@RUNS@/../../data/effectualness/bbh{b}_precessing.npz')['weight']; w = sg[:2000] ** 3; print(b, S.shape, 'sigma check', np.abs(w / w.mean() / e - 1).max(), flush=True)
