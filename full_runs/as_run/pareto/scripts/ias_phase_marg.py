"""Local variant of IAS-HM marginalized_HM_scores (hm_search/template_bank_generator_HM.py, single-detector, input_Z,
marginalized=True) that MARGINALIZES over the orbital (reference) phase instead of maximizing over it.
IAS: L(r) = max_phi |Z22 + r33 Z33 e^{-i phi} + r44 Z44 e^{-2i phi}|^2 / (2 (1 + r33^2 + r44^2)) (phase-alignment heuristic),
     score = (2/N) ln sum_s w_s exp(N L_s), N = N_det_effective = 2.
Here: phi on a uniform grid of NPHI values, score = (2/N) ln sum_s sum_phi (w_s/NPHI) exp(N L_{s,phi}).
Overall amplitude and phase stay maximized (|.|^2), mode-ratio samples, PSD factors and tempering as IAS.
mode='max' returns the max over the phi grid instead (check against the IAS heuristic)."""
import numpy as np


def scores_phase_marg(bank, Z, nphi=32, ndet=2, mode='marg', batch=200):
    Z = np.asarray(Z, np.complex128)
    r33, r44, w = bank.HM_amp_ratio_samples[0].T.copy()
    w = w / w.sum(); r33 = r33 * bank.HM_amp_ratio_PSD_factor[0]; r44 = r44 * bank.HM_amp_ratio_PSD_factor[1]
    norm = 1 / (2 * (1 + r33 ** 2 + r44 ** 2))                       # (S,)
    e1 = np.exp(-1j * 2 * np.pi * np.arange(nphi) / nphi)             # (P,)
    a33 = r33[:, None] * e1[None]; a44 = r44[:, None] * e1[None] ** 2  # (S, P)
    lw = np.log(w)[:, None] - np.log(nphi)
    out = np.empty(len(Z))
    for b in range(0, len(Z), batch):
        z = Z[b:b + batch]
        X = z[:, 0, None, None] + a33[None] * z[:, 1, None, None] + a44[None] * z[:, 2, None, None]   # (n, S, P)
        L = (X.real ** 2 + X.imag ** 2) * norm[None, :, None]
        if mode == 'max':
            Lm = L.max(2)                                              # max over phi, then IAS marginalization over s
            m = (ndet * Lm).max(1)
            out[b:b + batch] = 2 / ndet * (m + np.log(np.exp(ndet * Lm - m[:, None]) @ w))
        else:
            A = ndet * L + lw[None]
            m = A.reshape(len(z), -1).max(1)
            out[b:b + batch] = 2 / ndet * (m + np.log(np.exp(A - m[:, None, None]).sum((1, 2))))
    return out
