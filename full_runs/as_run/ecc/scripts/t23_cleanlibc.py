"""T23: remove TEOB higher-mode blow-up anomaly slices from a t13 library coefficient file (LIBC, (J, NZ, 42, K)). A slice (point j,
anomaly z) is an artifact when its norm exceeds FAC x the median norm of the point's NZ slices (natural anomaly variation < ~1.5x;
artifacts 30-135x). Flagged slices are zeroed (t13_harness then gives their draws zero prior: LW = -inf, WN = 0).
Usage: python t23_cleanlibc.py <LIBC in> <LIBC out> [FAC 3]  -> also <out>_flag.npy (J, NZ) bool"""
import sys
import numpy as np
IN, OUT = sys.argv[1], sys.argv[2]; FAC = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
C = np.load(IN, mmap_mode='r'); J, NZ = C.shape[:2]
D = np.lib.format.open_memmap(OUT, mode='w+', dtype=C.dtype, shape=C.shape); FL = np.zeros((J, NZ), bool); rat = np.zeros((J, NZ), np.float32)
for c0 in range(0, J, 2000):
    x = np.array(C[c0:c0 + 2000]); n = np.sqrt((np.abs(x) ** 2).sum(axis=(2, 3))); r = n / np.median(n, axis=1, keepdims=True)
    fl = r > FAC; x[fl] = 0; D[c0:c0 + 2000] = x; FL[c0:c0 + 2000] = fl; rat[c0:c0 + 2000] = r
D.flush(); np.save(OUT[:-4] + '_flag.npy', FL)
print('J', J, 'flagged slices', int(FL.sum()), 'points', int(FL.any(1).sum()), 'ratio q99 (unflagged)', float(np.quantile(rat[~FL], 0.99)),
      'max', float(rat.max()), 'hist >1.5/2/3/10:', [int((rat > t).sum()) for t in (1.5, 2, 3, 10)])
