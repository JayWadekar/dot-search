"""Q2: noiseless effectualness of the template banks on the population test sets used for the library effectualness:
eff_hm = sqrt(max_{template, t} sum_3 |<s(t), P_k>|^2) (IAS-HM filters: free over the 3 mode amplitudes/phases),
eff_22 = max_{template, t} |<s(t), h22>| ((2,2)-only bank), via prod_filters.prod_effectualness (+-40 ms, 0.25 ms + refine).
Sub-banks per region (BBH_4: 3_1..5_2, 819). SET: P (precessing pop injection set n4000 seed 22, first 2000) or E (eccentric pop test, 2000, seed 22), or L<seed> (q9 low-q set).
Usage (IB=4 POP=1): q2_bankeff.py SET START COUNT"""
import os, sys, time
import numpy as np
sys.path.insert(0, '@RUNS@/precessing/scripts')
import pfw, prod_filters as pf
fw = pfw.fw
SET, START, COUNT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
IB = int(os.environ['IB'])
PDEF = {2: '2_0,2_1,2_2,3_1,3_2', 4: '3_1,3_2,4_1,4_2,5_1,5_2', 7: '6_0,6_1,6_2,7_0,7_1,8_0,8_1'}
PBL = [tuple(int(x) for x in b.split('_')) for b in os.environ.get('PBANKS', PDEF[IB]).split(',')]
OSUF = os.environ.get('OSUF', '')   # output name suffix (e.g. for a non-default PBANKS)
T0 = time.time()
fw._init_worker(IB, 0); f = fw._G['f']
from threadpoolctl import threadpool_limits
threadpool_limits(int(os.environ.get('NTHR', 8)))   # fw._init_worker limits BLAS to 1 thread
P = np.concatenate([pf.prod_filters(*b) for b in PBL])
if SET == 'P':
    H, sh, rh, eh = pfw.cached_signals(IB, 'test', 4000, 22, True)   # injection set; first 2000 used
elif SET.startswith('T'):   # q20 targeted low-q strongly-precessing set, e.g. T51 (q < 0.2, chi_p > 0.67)
    zs = '_Z' if SET.startswith('TZ') else ''   # TZ<seed>: aligned twin (in-plane spins zeroed)
    z = np.load(f'@RUNS@/pareto/cache/sig_lqp_BBH{IB}_test_q0.2_chip0.67_n2000_s{SET.lstrip("TZ")}{zs}.npz')
    H, sh = z['W'], z['sigma']
elif SET.startswith('L'):   # q9 low-q aligned set, e.g. L41 (q < 0.2)
    z = np.load(f'@RUNS@/pareto/cache/sig_lowq_BBH{IB}_q0.2_n4000_s{SET[1:]}.npz')
    H, sh = z['W'], z['sigma']
else:
    z = np.load(f'@RUNS@/ecc/cache/sig_BBH_{IB}_test_E_pop_e0.4_f10_n2000_s22.npz')
    H, sh = z['W'], z['sigma']
sl = slice(START, START + COUNT)
e, e22, bj = pf.prod_effectualness(H[sl], P, f, chunk=250)
od = f'@RUNS@/pareto/results/bankeff_BBH{IB}'; os.makedirs(od, exist_ok=True)
np.savez(f'{od}/{SET}{OSUF}_{START}.npz', idx=np.arange(len(H))[sl], eff_hm=e, eff_22=e22, best=bj, sigma=sh[sl])
print(f'{SET} {START}: {time.time()-T0:.0f}s median hm {np.median(e):.3f} 22 {np.median(e22):.3f}', flush=True)
