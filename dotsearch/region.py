"""Settings and inputs of the three BBH regions of the paper (BBH-2, BBH-4 and BBH-7, in order of increasing mass)."""
import numpy as np
from .waveforms import INPUTS

# N_SVD: number of basis vectors; r: effective number of harmonics; n_candidates: candidates for the library;
# n_subspaces: subspaces of the SVD energy cut (1: energy of the five leading basis vectors, E_5).  Table III.
SETTINGS = {2: dict(n_svd=100, r=8, n_candidates=24000, n_subspaces=16),
            4: dict(n_svd=60, r=8, n_candidates=24000, n_subspaces=1),
            7: dict(n_svd=60, r=5, n_candidates=6000, n_subspaces=1)}


class Region:
    """masses_cover: (m1, m2) covering the region, used to train the basis and to place the library;
    masses_population_train / _test: (m1, m2) of an astrophysical population (Sec. IV A), used for the prior weights of the
    library / for the injections.  All have q = m2/m1 > 0.2."""

    def __init__(self, number):
        self.number = number; self.settings = dict(SETTINGS[number])
        with np.load(INPUTS / f'bbh{number}_masses.npz') as z:
            self.masses_cover, self.masses_population_train, self.masses_population_test = z['cover'], z['population_train'], z['population_test']
            self.f_unwrap, self.f_fit, self.w_fit = z['f_unwrap'], z['f_fit'], z['w_fit']    # for waveforms.arrival_time
