"""T20: 'self' candidate pool for a placement-ceiling diagnostic: for the given test signals (sig order of s23 + s24), candidates at the
signals' own intrinsic parameters (m1, m2, spins, e) with the usual NZ-point mean-anomaly grid at a RANDOM offset ell0 (not the
signal's anomaly), written as a tew.zpool file (seed tag S) so that t6a_align / t6_place (BASE + SIGIDX) evaluate a library that
contains each signal's own intrinsic point. Usage: python t20_selfpool.py <idx.npy> <seed tag S> [NZ 8] [ncores 20]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tew  # noqa: E402
IX = np.load(sys.argv[1]); S = int(sys.argv[2]); NZ = int(sys.argv[3]) if len(sys.argv) > 3 else 8; NC = int(sys.argv[4]) if len(sys.argv) > 4 else 20
BF = f'{tew.EPROJ}/cache/basis_BBH_2_TP_pop_e0.4_f10_g0.1_n8000_s12_k400.npz'; K = 250
rows = np.concatenate([np.load(f'{tew.EPROJ}/cache/sig_BBH_2_test_TP_pop_e0.4_f10{tew.GS}_n2000_s{s}.npz')['rows'] for s in (23, 24)])[IX]
ell0 = np.random.default_rng(S).uniform(0, 2 * np.pi, len(rows))
jobs = [np.r_[r[:9], (e0 + 2 * np.pi * k / NZ) % (2 * np.pi)] for r, e0 in zip(rows, ell0) for k in range(NZ)]
tew._B['BH'] = np.ascontiguousarray(np.load(BF)['B'][:K].conj().T)
out = tew._run(tew._zp_one, jobs, NC, 2)
ok = np.array([o is not None for o in out]).reshape(len(rows), NZ).all(1)
M = np.zeros((ok.sum(), NZ, 42, K), np.complex64); j = 0
for c in range(len(rows)):
    if ok[c]:
        M[j] = np.stack([out[c * NZ + k] for k in range(NZ)]); j += 1
path = f"{tew.EPROJ}/cache/zpool_BBH_2_TP_pop_e{tew.E_MAX}_f{tew.F22:g}{tew.GS}{tew.QS}_nc{len(rows)}_z{NZ}_K{K}_s{S}.npz"
np.savez(path, M=M, rows=rows[ok], failed_rows=rows[~ok], commit=tew.COMMIT, basisf=BF, sig_idx=IX[ok])
print('selfpool:', ok.sum(), 'of', len(rows), '->', path, flush=True)
