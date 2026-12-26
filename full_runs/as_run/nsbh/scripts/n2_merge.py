"""Merge NSBH pools of several draw seeds into one file pool_<tag>_<KIND>_n<total>_K<K>_no48.npz.
Usage: FLOW=.. python n2_merge.py KIND NP K seeds(comma, 5 = default file)"""
import sys
import numpy as np
import nfw
KIND, NP, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); seeds = [int(x) for x in sys.argv[4].split(',')]
zs = [np.load(f'{nfw.NPROJ}/cache/pool_{nfw.tag()}_{KIND}_n{NP}_K{K}_no48{"" if s == 5 else f"_s{s}"}.npz') for s in seeds]
C = np.concatenate([z['C'] for z in zs]); rows = np.concatenate([z['rows'] for z in zs])
np.savez(f'{nfw.NPROJ}/cache/pool_{nfw.tag()}_{KIND}_n{len(C)}_K{K}_no48.npz', C=C, rows=rows, iota=zs[0]['iota'], phi=zs[0]['phi'])
print('merged', C.shape)
