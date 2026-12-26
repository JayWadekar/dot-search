"""Full comparison for precessing BBH signals in one region, with the settings of the paper (Figs. 2b and 7, Table I).

  python run_bbh_precessing.py REGION library              basis and library
  python run_bbh_precessing.py REGION noise START COUNT    noise segments (128 s each; the paper uses 0-95)
  python run_bbh_precessing.py REGION injections START COUNT                  (the paper uses 0-3999)
  python run_bbh_precessing.py REGION collect              event file and VT ratios, next to those stored in data/

REGION is 2, 4 or 7.  Outputs go to full_runs/output/bbh<REGION>/.  Several noise and injection jobs can run at once, with
different ranges, also on different machines.  Set the number of threads with OMP_NUM_THREADS and NUMBA_NUM_THREADS, and the
number of waveform processes with N_CORES (default 8).  Run times: see full_runs/README.md.
"""
import os, sys, time
from pathlib import Path
for v in ('OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, os.environ.get('N_CORES', '8'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dotsearch import search, simulate, vt
from dotsearch.region import Region

number, stage = int(sys.argv[1]), sys.argv[2]; N_CORES = int(os.environ.get('N_CORES', 8))
HERE = Path(__file__).resolve().parent; OUT = HERE / 'output' / f'bbh{number}'; OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:6.0f} s]', *a, flush=True)
region = Region(number)

if stage == 'library':
    lib = search.build_library(region, n_cores=N_CORES, log=log)
    theta, S, sigma = search.test_signals(region, 4000, n_cores=N_CORES)
    c = search.Comparison(region, lib); c.set_energy_threshold(range(5000, 5096)); log('threshold of the energy cut', round(c.threshold, 2))
    np.savez(OUT / 'library.npz', threshold=c.threshold, **lib); np.savez(OUT / 'test_signals.npz', theta=theta, S=S, sigma=sigma)
elif stage in ('noise', 'injections'):
    start, count = int(sys.argv[3]), int(sys.argv[4])
    with np.load(OUT / 'library.npz') as z:
        lib = {k: z[k] for k in z.files}
    c = search.Comparison(region, lib); c.threshold = float(lib['threshold']); log('ready')
    if stage == 'noise':
        for i in range(start, start + count):
            np.savez(OUT / f'noise_{i:03d}.npz', **{f'{k}_{t}': v[t] for k, v in c.noise_segment(5000 + i).items() for t in (0, 1)}); log('segment', i)
    else:
        with np.load(OUT / 'test_signals.npz') as z:
            inj = simulate.Injections(z['S'], z['sigma'])
        r = [c.injection(inj.data(i)) for i in range(start, min(start + count, len(inj.S)))]
        np.savez(OUT / f'injections_{start:04d}.npz', **{k: np.array([x[k] for x in r]) for k in c.SEARCHES}); log(len(r), 'injections')
elif stage == 'collect':
    names = search.Comparison.SEARCHES; noise = []
    for f in sorted(OUT.glob('noise_*.npz')):
        with np.load(f) as z:
            noise.append({k: (z[f'{k}_0'], z[f'{k}_1']) for k in names})
    parts = [dict(np.load(f)) for f in sorted(OUT.glob('injections_*.npz'))]; inj = [{k: p[k][i] for k in names} for p in parts for i in range(len(p[names[0]]))]
    with np.load(OUT / 'test_signals.npz') as z:
        ev = search.collect_events(noise, inj, simulate.Injections(z['S'], z['sigma']).weight[:len(inj)])
    np.savez_compressed(OUT / 'events.npz', **ev); ref = vt.load_events(HERE.parent / 'data' / 'vt_events' / f'bbh{number}_precessing.npz')
    log(len(noise), 'noise segments,', len(inj), 'injections; VT relative to the (2,2)-only search, this run | stored')
    for k in ('dotsearch', 'iashm'):
        for test in (True, False):
            a, b = (vt.vt_ratio(e, k, test=test) for e in (ev, ref)); print(f'{k:10s} consistency test {str(test):5s}  {a[0]:.3f} +- {a[1]:.3f} | {b[0]:.3f} +- {b[1]:.3f}')
