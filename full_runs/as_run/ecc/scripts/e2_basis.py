"""E2: SVD bases (bank-coverage training, POP=0) and their projection effectualness on held-out test signals.
Usage: e2_basis.py KIND [n_train] [ncores]  -> cache/basis_*.npz, results/e2_basis_KIND.json"""
import sys, json, time
import numpy as np
import esw
fw = esw.fw
kind = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 8000; nc = int(sys.argv[3]) if len(sys.argv) > 3 else 35
t0 = time.time()
pop0 = esw.pfw.POP; esw.pfw.POP = False
W, _, _, _ = esw.cached_signals(esw.IB, 'train', n, 12, kind, ncores=nc)
esw.pfw.POP = pop0
B, lam = esw.cached_basis(esw.IB, n, 12, 400, kind)
print(kind, 'basis', B.shape, f'{time.time()-t0:.0f}s', flush=True)
esw.init_worker(esw.IB); f = esw._G['f']
res = {}
for tk in sorted({kind, 'E', 'CHM'}):
    esw.pfw.POP = True
    H, sh, rows, ext = esw.cached_signals(esw.IB, 'test', 2000, 22, tk, ncores=nc)
    taus = np.arange(-5e-3, 5e-3 + 1e-9, 2.5e-4)
    ks = [5, 10, 20, 40, 60, 80, 100, 150, 200]
    eff, _ = fw.projection_effectualness(H, B[:max(ks)], f, ks, np.zeros(len(H)), taus)
    w3 = sh ** 3
    res[tk] = {k: dict(median=float(np.median(eff[:, i])), q01=float(np.quantile(eff[:, i], .01)),
                       q01w=float(fw.weighted_quantile(eff[:, i], .01, w3))) for i, k in enumerate(ks)}
    for k in ks:
        print(kind, 'basis on', tk, 'test: K', k, {a: round(b, 4) for a, b in res[tk][k].items()}, flush=True)
json.dump(res, open(f'{esw.EPROJ}/results/e2_basis{esw.BS}_{kind}.json', 'w'), indent=1)
