# Full runs

Nothing here is needed to make the figures; the outputs are already in `data/`.

## Precessing BBH signals (Figs. 2b and 7, Table I)

`run_bbh_precessing.py` repeats the comparison with the settings of the paper, using only this repository:

```bash
export N_CORES=32
python run_bbh_precessing.py 7 library               # once, first
python run_bbh_precessing.py 7 noise 0 96            # can be split into ranges and run in parallel
python run_bbh_precessing.py 7 injections 0 4000     # same
python run_bbh_precessing.py 7 collect               # VT ratios, next to the stored ones
```

Measured run times (wall time):

| Xeon Gold 6230 | BBH-7 | BBH-2 |
|---|---|---|
| library (8000 training signals; 6000 and 24000 candidates) | 20 min | 2.9 h |
| 96 noise segments, as 4 parallel jobs of 9 threads | 10 min | 1.5 h |
| 4000 injections, as 4 parallel jobs of 9 threads | 46 min | 5.1 h |

BBH-4 also has 24000 candidates; we have not timed it.

For a quick test, use fewer noise segments and injections (`noise 0 8`, `injections 0 300`): `collect` uses what it finds.
Outputs go to `full_runs/output/` (about 3 GB per region).

**Check.** We ran BBH-7 and BBH-2 from scratch with this script. The volumes relative to the (2,2)-only search, with the
signal-consistency test, agree with the stored ones of the paper to within 0.002:

| | `dot-search` | IAS-HM |
|---|---|---|
| BBH-7 | 1.041 +- 0.043 | 1.010 +- 0.038 |
| BBH-2 | 1.100 +- 0.055 (stored: 1.102 +- 0.056) | 0.953 +- 0.030 |

We have not repeated BBH-4 with this script; its stored results come from the original scripts in `as_run/`.

The full statistic at every sample (open circles) and the whole-library statistic after the cut (light circle) are available as
`DotSearch.full`, but this script does not run them: they are 10 to 10^4 times more expensive.

## Eccentric, NSBH and two-detector runs

The original scripts are in [`as_run/`](as_run/README.md). They need the IAS pipeline and its bank.

## Collecting the data

`make_inputs.py`, `make_vt_events.py`, `make_effectualness.py` and `make_results.py` wrote the files in `data/` from the
original run directories. They document where each file comes from, and need those directories (`DOTSEARCH_RUNS`).
