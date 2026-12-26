"""Phase-marginalized IAS-HM (pmq: no prior, pmmq: template prior) for the VT scripts (q4, q5; env IASPHI=1).
Noise: q1_prod PHI=1 OUTSUF=_phi noise_bank (all segments; values below PHICUT are -inf, irrelevant at FAR <= 1e-2).
Injections: rerun subset 'mid' from q12_phi_sel (inj_bank_<SET> in the _phi dir); 'low' -> -inf, 'loud' -> old pm/pmm
(detected by every statistic). BBH_7 P was run on all injections (no selection file)."""
import glob, os
import numpy as np
P = '@RUNS@/pareto'
def phi_dir(IB):
    return f'{P}/results_phi' if IB == 4 else f'{P}/results/BBH{IB}_phi'
def phi_noise(IB, i):
    return np.load(f'{phi_dir(IB)}/noise_bank/seg{i}.npz')
def phi_inj(IB, prefix, idx):
    """max over time of (pmq, pmmq) for global injection indices idx, over all sets <prefix>* (e.g. 'P', 'E', 'H')"""
    out = {}
    for d in sorted(glob.glob(f'{phi_dir(IB)}/inj_bank_{prefix}*')):
        S = d.split('inj_bank_')[1]
        sf = f'{P}/cache/phi_sel/BBH{IB}_{S}.npz'
        if os.path.exists(sf):
            z = np.load(sf)
            for i, lo, ld, a, b in zip(z['idx'], z['low'], z['loud'], z['pm'], z['pmm']):
                out[int(i)] = (-np.inf, -np.inf) if lo else ((float(a), float(b)) if ld else None)
        for f in glob.glob(f'{d}/inj_*.npz'):
            q = np.load(f)
            for i, a, b in zip(q['idx'], q['pmq'].max(1), q['pmmq'].max(1)):
                if os.environ.get('PHI_EMUL') == '1' and os.path.exists(sf) and out.get(int(i)) is not None:
                    continue   # validation: keep the low/loud fill even where the full rerun exists
                out[int(i)] = (float(a), float(b))
    miss = [int(i) for i in idx if out.get(int(i)) is None]
    assert not miss, f'BBH{IB} {prefix}: {len(miss)} injections missing, e.g. {miss[:5]}'
    v = np.array([out[int(i)] for i in idx])
    return v[:, 0], v[:, 1]
