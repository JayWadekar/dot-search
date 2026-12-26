"""Recompute the numbers quoted in the paper from the data in this repository, and compare them with the printed values.

Usage: python check_numbers.py          (about 1 minute)
Each line: where the number appears | paper | recomputed | ok; ROUNDING (they differ by at most one unit in
the last printed digit); or DIFFERS.  Bootstrap errors
are random; we allow a difference of one unit in their last printed digit.
"""
import csv, json, sys
from decimal import Decimal
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT / 'figures'))
from dotsearch import cost, effectualness, vt
from bbh import costs, vt_ratios
from two_detectors import results as two_detectors

DATA = ROOT / 'data'; n_checked, rounding, different = 0, [], []


def check(where, paper, value, error=None):
    """paper: '1.10' or '1.10 +- 0.06' (as printed; '~' in front: only approximate, within 10%)."""
    global n_checked
    parts = paper.lstrip('~').split(' +- '); ok = close = True
    for k, (p, v) in enumerate(zip(parts, (value, error))):
        unit = 10.0 ** Decimal(p).as_tuple().exponent
        tol = 0.1 * abs(float(p)) if paper[0] == '~' else (1.5 if k else 0.5) * unit
        ok &= abs(float(p) - v) <= tol * (1 + 1e-9); close &= abs(float(p) - v) <= max(tol, unit) * (1 + 1e-9)
    n_checked += 1; got = f'{value:.4g}' + (f' +- {error:.2g}' if error is not None else '')
    print(f'{where:78s} | {paper:>14s} | {got:>16s} | {"ok" if ok else "ROUNDING" if close else "DIFFERS"}')
    if not ok:
        (rounding if close else different).append(f'{where}: paper {paper}, recomputed {got}')


def ratio(name, search='dotsearch', select=None, **kw):
    ev = vt.load_events(DATA / 'vt_events' / f'{name}.npz')
    return vt.vt_ratio(ev, search, select=None if select is None else select(ev), **kw)


def eff(name, search, select=None):
    with np.load(DATA / 'effectualness' / f'{name}.npz') as z:
        w = z['weight'] * (1 if select is None else select(z)); return effectualness.quantile(z[f'eff_{search}'], w)


stored = json.load(open(DATA / 'results' / 'single_numbers.json')); cuts = json.load(open(DATA / 'results' / 'energy_cut_settings.json'))

print('--- Precessing BBH signals (Figs. 2b, 7, 8; Sec. IV B; App. D)')
v2 = vt_ratios('bbh2_precessing'); c2 = costs('bbh2_precessing')
check('BBH-2: VT of dot-search / (2,2)', '1.10 +- 0.06', *v2['dotsearch'])
check('BBH-2: VT, cut + marginalization over the whole library', '1.11 +- 0.06', *v2['cut_global'])
check('BBH-2: compute of cut + whole library / dot-search', '8', c2['cut_global'] / c2['dotsearch'])
check('BBH-2: dot-search is cheaper than the (2,2) search by', '13', c2['b22'] / c2['dotsearch'])
check('BBH-2, no consistency test: dot-search', '1.06 +- 0.05', *ratio('bbh2_precessing', test=False))
check('BBH-2, no consistency test: IAS-HM', '0.93 +- 0.04', *ratio('bbh2_precessing', 'iashm', test=False))
check('BBH-4: dot-search', '1.16 +- 0.05', *ratio('bbh4_precessing')); check('BBH-4: IAS-HM', '1.05 +- 0.03', *ratio('bbh4_precessing', 'iashm'))
check('BBH-7: dot-search', '1.04 +- 0.04', *ratio('bbh7_precessing'))
for s, p in [('dotsearch', '0.98'), ('iashm', '0.94'), ('b22', '0.88')]:
    check(f'BBH-7: 1% effectualness, {s}', p, eff('bbh7_precessing', s))
for n, p in [(2, '0.10'), (7, '0.04')]:
    check(f'BBH-{n}: 1% effectualness, dot-search minus IAS-HM', p, eff(f'bbh{n}_precessing', 'dotsearch') - eff(f'bbh{n}_precessing', 'iashm'))
check('BBH-7, q < 0.2, aligned spins: IAS-HM (stored result)', '1.17 +- 0.13', *stored['IAS-HM / (2,2), aligned-spin BBH-7 injections with q < 0.2'])

print('--- Eccentric BBH signals (Figs. 2c, 9; Sec. IV C; App. D)')
check('BBH-2: dot-search', '1.12 +- 0.04', *ratio('bbh2_eccentric')); check('BBH-2, e10 in [0.3, 0.5]', '1.19 +- 0.03', *ratio('bbh2_eccentric_e0.3-0.5'))
check('BBH-2, no consistency test', '1.09 +- 0.04', *ratio('bbh2_eccentric', test=False)); check('BBH-2, e10 in [0.3, 0.5], no test', '1.11 +- 0.03', *ratio('bbh2_eccentric_e0.3-0.5', test=False))
c = costs('bbh2_eccentric'); check('BBH-2: dot-search is cheaper than the (2,2) search by', '13', c['b22'] / c['dotsearch'])
check('BBH-4: dot-search', '1.13 +- 0.03', *ratio('bbh4_eccentric')); check('BBH-4, e10 in [0.3, 0.5]', '1.17 +- 0.03', *ratio('bbh4_eccentric_e0.3-0.5'))
check('BBH-4: IAS-HM', '1.02 +- 0.02', *ratio('bbh4_eccentric', 'iashm'))

print('--- Eccentric and precessing BBH signals (Fig. 2a; Sec. IV D; App. D)')
n = 'bbh2_eccentric_precessing'; high = lambda e: e['e10'] > 0.3; c = costs(n)
check('dot-search', '1.20 +- 0.04', *ratio(n)); check('dot-search, e10 > 0.3', '1.29 +- 0.11', *ratio(n, select=high)); check('IAS-HM, e10 > 0.3', '1.09 +- 0.04', *ratio(n, 'iashm', select=high))
check('dot-search, no consistency test', '1.14 +- 0.04', *ratio(n, test=False)); check('IAS-HM, no consistency test', '1.02 +- 0.02', *ratio(n, 'iashm', test=False))
check('12841-point library, no test', '1.16 +- 0.04', *ratio(n + '_12841pts_all_noise', test=False))
check('12841 points: full statistic / dot-search', '1.02 +- 0.02', *ratio(n + '_12841pts', 'full', reference='dotsearch', test=False))
check('12841 points: cut + whole library / dot-search', '1.00 +- 0.02', *ratio(n + '_12841pts', 'cut_global', reference='dotsearch', test=False))
check('dot-search is cheaper than the (2,2) search by', '7', c['b22'] / c['dotsearch']); check('compute of cut + whole library / dot-search', '~90', c['cut_global'] / c['dotsearch'])
check('compute of the full statistic / dot-search (1e4)', '9', c['full'] / c['dotsearch'] / 1e4)

print('--- NSBH signals (Fig. 3; Sec. IV E; App. D)')
for mc, a, b, no_test, cheaper in [(2.4, '1.14 +- 0.03', None, '1.05 +- 0.03', '15'), (4.0, '1.29 +- 0.05', '1.50 +- 0.11', '1.10 +- 0.04', '32')]:
    n = f'nsbh_mc{mc}_precessing'; check(f'precessing, Mc = {mc}: dot-search', a, *ratio(n)); check(f'precessing, Mc = {mc}: no consistency test', no_test, *ratio(n, test=False))
    check(f'precessing, Mc = {mc}: cheaper than the (2,2) search by', cheaper, cost.template_bank(cost.n_bank(n)) / cost.dot_search(**cost.SEARCHES[n])['total'])
strong = lambda e: e['chi1_perp'] > 0.67; n = 'nsbh_mc4.0_precessing'
check('precessing, Mc = 4.0, chi1perp > 0.67', '1.50 +- 0.11', *ratio(n, select=strong)); check('precessing, Mc = 4.0, bank effectualness < 0.8', '2.1 +- 0.2', *ratio(n, select=lambda e: e['eff_b22'] < 0.8))
check('precessing, Mc = 4.0: 36650-point library', '1.31 +- 0.05', *ratio(n, 'dotsearch_36650pts')); check('precessing, Mc = 4.0: 1% effectualness', '0.92', eff(n, 'dotsearch'))
ev = vt.load_events(DATA / 'vt_events' / f'{n}.npz'); w = ev['weight']
check('Mc = 4.0: weight of signals with chi1perp > 0.67', '0.18', w[strong(ev)].sum() / w.sum()); check('Mc = 4.0: weight of signals with bank effectualness < 0.8', '~0.33', w[ev['eff_b22'] < 0.8].sum() / w.sum())
check('Mc = 4.0, aligned draws: median effectualness of the bank (stored)', '0.95', stored['median effectualness of the (2,2) bank, NSBH at Mc = 4.0 with in-plane spins set to zero'])


def removed(name, search, select=None):
    """Fraction of the VT of one search that the consistency test removes."""
    e = vt.load_events(DATA / 'vt_events' / f'{name}.npz'); s = None if select is None else select(e)
    return 1 - vt.detected_volume(e, search, 1e-3, True, s) / vt.detected_volume(e, search, 1e-3, False, s)


for name, p, s in [('nsbh_mc2.4_precessing', '0.08', None), ('nsbh_mc4.0_precessing', '0.15', None), ('nsbh_mc4.0_precessing', '0.27', strong), ('nsbh_mc2.4_eccentric', '0.20', None)]:
    check(f'{name}{", chi1perp > 0.67" if s else ""}: VT of the (2,2) search removed by the test', p, removed(name, 'b22', s))
n = 'nsbh_mc2.4_eccentric'
check('eccentric: dot-search', '1.8 +- 0.1', *ratio(n)); check('eccentric, e10 >~ 0.2', '3.5 +- 0.4', *ratio(n, select=lambda e: e['e20'] > 0.1)); check('eccentric, e10 <~ 0.1', '0.98 +- 0.05', *ratio(n, select=lambda e: e['e20'] < 0.05))
check('eccentric, no consistency test', '1.50 +- 0.08', *ratio(n, test=False)); check('eccentric: 1% effectualness', '0.89', eff(n, 'dotsearch'))
check('eccentric: 22707-point library (stored result)', '1.81 +- 0.12', *stored['dot-search / (2,2), eccentric NSBH, library of 22707 points'])
check('eccentric: cheaper than the (2,2) search by', '9', cost.template_bank(7187) / cost.dot_search(**cost.SEARCHES[n])['total'])

print('--- Two-stage statistic (Fig. 6c; App. C)')
f = cuts['figure_6c']; x = {k: v['cost_us'] for k, v in f.items()}; y = {k: v['vt'][2] for k, v in f.items()}
check('energy cut lowers the compute of the full statistic by', '~900', x['full'] / x['0.001, global']); check('local marginalization lowers it further by', '9', x['0.001, global'] / x['0.001, local'])
check('loss of VT from local marginalization', '0.01', 1 - y['0.001, local']); check('loss at p = 1e-4, whole library', '0.05', 1 - y['0.0001, global']); check('loss at p = 1e-4, local', '0.07', 1 - y['0.0001, local'])

print('--- Two detectors (Fig. 10; App. H)')
coherent, total, bank = two_detectors(vt.load_events(DATA / 'vt_events' / 'bbh2_two_detectors.npz'))
check('coherent dot-search / coincident (2,2) search', '1.08 +- 0.05', *coherent[0][1:]); check('cheaper than the coincident search by', '6', bank / coherent[0][0])

print('--- Table I (energy cut settings, aligned spins, BBH-7): compute, and VT / full at 1e-2, 3e-3, 1e-3 per second')
for k, p in {'E5, 1e-2, full': '2.24 1.00 1.00 1.00', 'theta_star search, 1e-3, full': '1.16 1.00 1.00 1.00', 'E5, 3e-3, local': '1.06 0.99 1.00 1.00', 'E5, 1e-3, local': '0.73 0.95 0.98 0.99',
             'E5, 1e-4, local': '0.58 0.83 0.89 0.96', 'E10, 1e-3, local': '0.73 0.85 0.88 0.94'}.items():
    r = cuts['table_1'][k]
    for a, b in zip(p.split(), [r['cost_us'], *r['vt']]):
        check(f'Table I, {k}', a, b)

print('--- Table II (compute per sample in us): FFTs, cut, locating, local marginalization, total, (2,2) bank')
for k, p in {'nsbh_mc2.4_precessing': '2.35 2.15 0.99 0.26 5.75 84.1', 'nsbh_mc4.0_precessing': '3.76 3.44 1.59 0.27 9.07 291.6', 'nsbh_mc2.4_eccentric': '3.76 3.44 1.50 0.27 8.97 84.1',
             'bbh2_precessing': '0.94 0.57 0.05 0.17 1.73 22.6', 'bbh4_precessing': '0.56 0 0.03 0.17 0.76 9.6', 'bbh7_precessing': '0.56 0 0.004 0.17 0.73 4.4',
             'bbh2_eccentric': '1.41 0 0.02 0.33 1.77 22.6', 'bbh4_eccentric': '0.75 0 0.005 0.33 1.09 9.6'}.items():
    r = cost.dot_search(**cost.SEARCHES[k])
    for a, b, name in zip(p.split(), [*r.values(), cost.template_bank(cost.n_bank(k))], [*r, '(2,2) bank']):
        check(f'Table II, {k}, {name}', a, b)

print('--- Table III (full search range, core-hours per day) and App. F')
with open(DATA / 'results' / 'bbh0_library.csv') as fh:
    rows = list(csv.DictReader(l for l in fh if l[0] != '#'))
bbh0 = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}; bbh0['low'] = bbh0['low'] == 1; D = cost.CORE_HOURS_PER_DAY
for s, nsbh, bbh in [('P', ('9.5', '16'), ('1.1', '2.6')), ('E', ('37', '69'), ('3.4', '6.3')), ('EP', ('99', '1.9e2'), ('4.0', '11'))]:
    for name, p, r in [('NSBH', nsbh, cost.full_range_nsbh(s)), ('BBH', bbh, cost.full_range_bbh(s, bbh0))]:
        for end, a, b in zip(('optimistic', 'pessimistic'), p, r):
            check(f'Table III, {name}, {s}, {end}', a, b * D)
check('Table III, (2,2) bank, NSBH', '7.6e2', cost.template_bank(1.32e6) * D); check('Table III, (2,2) bank, BBH', '17.5', cost.template_bank(cost.N_BBH) * D); check('Table III, IAS-HM, BBH', '53', cost.template_bank(3 * cost.N_BBH) * D)
check('BBH-0 library: points (1e5)', '1.8', bbh0['n_points'].sum() / 1e5); check('BBH-0: points per template, lowest-mass sub-bank', '7', bbh0['n_points'][bbh0['low']].sum() / cost.N_LOW)
check('BBH-0: points per template, other sub-banks', '12', bbh0['n_points'][~bbh0['low']].sum() / cost.N_REST); check('BBH-0: lowest 1% effectualness', '0.92', bbh0['eff_1pct'].min()); check('BBH-0: highest 1% effectualness', '0.95', bbh0['eff_1pct'].max())

print(f'\n{n_checked} numbers: {n_checked - len(rounding) - len(different)} ok, {len(rounding)} differ in rounding, {len(different)} differ.')
for label, x in (('ROUNDING', rounding), ('DIFFERS ', different)):
    for d in x:
        print(' ', label, d)
