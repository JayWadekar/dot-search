"""Compute model of the searches (App. H; Tables III and IV).

Costs are microseconds per output sample of one detector, on one core.  They are modelled from the measured time of each
elementary operation, not measured end to end.
"""
import numpy as np

FFT = 9.4e-3                                 # one FFT-based filter, per sample
ABS = 2.3e-3                                 # one absolute value
ORIENTATION = 10e-3                          # one orientation draw at one library point: product of length r, and g
                                             # (statistic._marginalize: about 10 ns measured on a Xeon server, products included)
CORE_HOURS_PER_DAY = 2048 * 86400 / 1e6 / 3600     # 1 us per sample -> core-hours per day of data at 2048 samples/s


def product(n_svd):
    """One complex product of length N_SVD."""
    return 4.3e-3 * n_svd / 60


def dot_search(n_svd, r, n_library, cut_products=0, p=1e-3, m=64, n_epsilon=256, n_locate=None):
    """Two-stage statistic, Eq. (7), split as in Table III.

    cut_products: products of length N_SVD per sample in the energy cut (16 subspaces x 5 dimensions = 80; the E_5 cut
                  needs none); p: fraction of samples that pass; n_locate: products needed to find theta_star
                  (default: one per library point)
    """
    n_locate = n_library if n_locate is None else n_locate; c = product(n_svd)
    out = dict(ffts=n_svd * FFT, cut=cut_products * c, locating=p * n_locate * (c + ABS), local=p * m * (r * c + n_epsilon * ORIENTATION))
    return dict(out, total=sum(out.values()))


def full_statistic(n_svd, r, n_library, n_epsilon=256):
    """Statistic marginalized over the whole library, at every sample."""
    return n_svd * FFT + n_library * (r * product(n_svd) + n_epsilon * ORIENTATION)


def cut_then_global(n_svd, r, n_library, cut_products=0, p=1e-3, n_epsilon=256):
    """Energy cut, then marginalization over the whole library."""
    return n_svd * FFT + cut_products * product(n_svd) + p * n_library * (r * product(n_svd) + n_epsilon * ORIENTATION)


def template_bank(n_filters):
    """One FFT and one absolute value per filter.  IAS-HM needs three filters (harmonics) per template."""
    return n_filters * (FFT + ABS)


# Searches of the paper (Table III).  n_bank: (2,2) templates; ias_hm: whether we compare with IAS-HM.
# n_locate: two-level search for theta_star (App. E): 250 cells x 32 dimensions, then the points of the 32 best cells.
_NSBH = dict(cut_products=120, p=3e-3, m=32)              # 24 subspaces x 5 dimensions
SEARCHES = {
    'nsbh_mc2.4_precessing': dict(n_svd=250, r=8, n_library=16375, **_NSBH),
    'nsbh_mc4.0_precessing': dict(n_svd=400, r=8, n_library=59845, n_locate=250 * 32 + 9181, **_NSBH),
    'nsbh_mc2.4_eccentric': dict(n_svd=400, r=8, n_library=52318, n_locate=15455, **_NSBH),
    'bbh2_precessing': dict(n_svd=100, r=8, n_library=4989, cut_products=80),
    'bbh4_precessing': dict(n_svd=60, r=8, n_library=3778),
    'bbh7_precessing': dict(n_svd=60, r=5, n_library=662),
    'bbh7_aligned': dict(n_svd=60, r=5, n_library=526),
    'bbh7_only22': dict(n_svd=10, r=1, n_library=59, m=59, n_epsilon=1),        # (2,2)-only signals, one template per point
    'bbh2_eccentric': dict(n_svd=150, r=8, n_library=1691, n_epsilon=512),
    'bbh4_eccentric': dict(n_svd=80, r=10, n_library=608, n_epsilon=512),
    'bbh2_eccentric_precessing': dict(n_svd=200, r=8, n_library=51583, n_epsilon=512)}
N_BANK = {'nsbh_mc2.4_precessing': 7187, 'nsbh_mc4.0_precessing': 24922, 'nsbh_mc2.4_eccentric': 7187, 'bbh2': 1473, 'bbh4': 200, 'bbh7': 90}
N_BANK_EXT = {'bbh2': 1934, 'bbh4': 819, 'bbh7': 375}       # with the neighbouring sub-banks (searches b22_ext, iashm_ext)
# (2,2) bank with time slicing, from the measured SVD ranks of the bank in each time slice (~95% of it is the
# reconstruction of the SNR time series of every template)
TIME_SLICED_BANK = {2.4: 16.9, 4.0: 111.6}


def n_bank(search):
    return N_BANK.get(search) or N_BANK[search.split('_')[0]]


# ----------------------------------------------------------------------------------------------- full search range (App. H 2)
def _patches(n_svd, cut_products, p, m):
    """FFTs, cut and local marginalization, paid once per patch; n_svd: basis size of each patch."""
    return sum(dot_search(k, 8, 0, cut_products, p, m)['total'] for k in np.atleast_1d(n_svd))


def _locating(n_library, n_svd, p, two_level):
    """The two-level search for theta_star needs 0.47 products per library point (measured at Mc = 4.0)."""
    return p * n_library * (0.47 if two_level else 1) * (product(n_svd) + ABS)


def full_range_nsbh(signals, n_bank=1.32e6):
    """(optimistic, pessimistic) cost over Mc = 2.0-4.6 Msun, with 8 patches of width 0.33 Msun."""
    basis, density = {'P': ((1, 1), (2.3, 4.6)), 'E': ((1.6, 1.6), (7.3, 14.6)), 'EP': ((2, 2.5), (17, 35))}[signals]
    n_svd = np.interp(2.0 + 0.325 * (np.arange(8) + 0.5), [2.4, 4.0], [375, 425])      # measured for precessing signals
    return [_patches(n_svd * b, 120, 3e-3, 32) + _locating(d * n_bank, (n_svd * b).mean(), 3e-3, True) for b, d in zip(basis, density)]


# (2,2) templates of the IAS BBH bank outside BBH-0 (17 regions; the last entry merges BBH-9 to BBH-16), and the
# optimistic / pessimistic basis size for eccentric + precessing signals; precessing (eccentric) signals need 0.5 (0.75) of it
_REGIONS = {1: (4103, 250, 600), 2: (1473, 200, 200), 3: (2259, 200, 250), 4: (720, 150, 200), 5: (385, 120, 160),
            6: (239, 100, 140), 7: (90, 80, 120), 8: (46, 80, 120), 9: (47, 80, 120)}
N_LOW, N_REST = 16547, 4606                 # templates of the lowest-mass sub-bank of BBH-0, and of its other sub-banks
N_BBH = N_LOW + N_REST + sum(v[0] for v in _REGIONS.values())
_DENSITY = {'P': 4989 / 1473, 'E': 1691 / 1473, 'EP': 51583 / 1473}           # library points per template in BBH-2
_BBH2 = {'P': 'bbh2_precessing', 'E': 'bbh2_eccentric', 'EP': 'bbh2_eccentric_precessing'}


def full_range_bbh(signals, bbh0):
    """(optimistic, pessimistic) cost over the whole IAS BBH bank.  bbh0: measured precessing library of BBH-0, a dict of
    arrays n_svd, n_points, low (True for patches of the lowest-mass sub-bank); data/results/bbh0_library.csv."""
    d, f = _DENSITY[signals], {'P': 0.5, 'E': 0.75, 'EP': 1.0}[signals]; low = bbh0['low']
    dense = bbh0['n_points'][low].sum() / N_LOW / _DENSITY['P'], bbh0['n_points'][~low].sum() / N_REST / _DENSITY['P']
    out = []
    for k, two_level in ((1, True), (2, False)):
        x = 0.
        for region, v in _REGIONS.items():
            if region == 2:
                x += dot_search(**SEARCHES[_BBH2[signals]])['total']
            else:
                x += _patches(v[k] * f, 120 if (k == 2 and region == 1) else 0, 1e-3, 32) + _locating(d * v[0], v[k] * f, 1e-3, two_level)
        rest = (250, 600)[k - 1] * f                                # sub-banks of BBH-0 other than the lowest-mass one
        if signals == 'P' and k == 2:                               # the library that we built
            x += sum(_patches(n, 120, 1e-3, 32) + _locating(j, n, 1e-3, False) for n, j in zip(bbh0['n_svd'], bbh0['n_points']))
        else:
            x += _patches(rest, 0 if k == 1 else 120, 1e-3, 32) + _locating(d * N_REST * (1 if k == 1 else dense[1]), rest, 1e-3, two_level)
            if signals == 'P':                                      # one basis for the whole lowest-mass sub-bank
                n_low = np.array([700.])
            else:                                                   # 8 patches; scaled with mass as for precessing signals
                n_low = (400, 700)[k - 1] * np.interp(2.63 + 0.36 * np.arange(8), [2.63, 3.35, 4.07, 5.15], [275, 200, 175, 150]) / 200
            x += _patches(n_low, 120, 1e-3, 32) + _locating(d * N_LOW * (1 if k == 1 else dense[0]), n_low.mean(), 1e-3, two_level)
        out.append(x)
    return out
