"""Fig. 2 and Figs. 7-9: sensitivity against compute for the BBH searches.

Top: effectualness (1% quantile, weighted by rho_opt^3).  Bottom: VT relative to the (2,2)-only search, with the
signal-consistency test.  Filled circle: dot-search; light circle: energy cut, then marginalization over the whole library;
open circle: full statistic at every sample; star: IAS-HM; square: (2,2)-only bank.
"""
import numpy as np
from common import BLACK, BLUE, CPU_LABEL, DOTSEARCH, FAR, GRID, IASHM, ORANGE, PER_DAY, PERCENT, VT_LABEL
from common import cost, eff_1percent, load, note, plt, point, save, style, vt

CUT_LOCAL, CUT_GLOBAL, NO_CUT = 'SVD energy cut +\nlocal marg.', 'energy cut +\nglobal marg.', 'no cut +\nglobal marg.'


def costs(name):
    s = cost.SEARCHES[name]; full = {k: s[k] for k in ('n_svd', 'r', 'n_library', 'n_epsilon') if k in s}; n = cost.n_bank(name)
    return {'dotsearch': cost.dot_search(**s)['total'], 'full': cost.full_statistic(**full), 'b22': cost.template_bank(n),
            'cut_global': cost.cut_then_global(**full, cut_products=s.get('cut_products', 0)), 'iashm': cost.template_bank(3 * n)}


def vt_ratios(name):
    """{search: (VT ratio to the (2,2)-only search, bootstrap error)} with the signal-consistency test."""
    ev = load('vt_events', name); out = {s: vt.vt_ratio(ev, s, far=FAR) for s in vt.searches(ev) if s != 'b22'}
    if name == 'bbh2_eccentric_precessing':
        # The two reference statistics were run without the test for a smaller library (12841 points).  We apply their VT relative
        # to dot-search from that run to the full library, and combine the errors in quadrature.
        small, (r, e) = load('vt_events', name + '_12841pts'), out['dotsearch']
        for s in ('full', 'cut_global'):
            q, dq = vt.vt_ratio(small, s, reference='dotsearch', far=FAR, test=False)
            out[s] = r * q, r * q * np.hypot(e / r, dq / q)
    return out


def draw(top, bottom, name, labels=True):
    c, s, e = costs(name), cost.SEARCHES[name], load('effectualness', name)
    errors = name == 'bbh2_eccentric_precessing'; eff = {k: eff_1percent(e, k) for k in ('dotsearch', 'iashm', 'b22')}
    for k, marker, color, size, label in [('dotsearch', 'o', BLUE, 6.5, DOTSEARCH), ('iashm', '*', BLACK, 9, IASHM), ('b22', 's', ORANGE, 5.8, '$(2,2)$-only template bank')]:
        point(top, c[k], eff[k][0], eff[k][1] if errors else None, marker, color, size); top.plot([], [], marker, color=color, ms=size, mec=color if marker == '*' else 'white', mew=0.6, label=label)
    if labels:
        note(top, rf'$N_\mathrm{{SVD}}={s["n_svd"]}$, $r={s["r"]}$', c['dotsearch'], eff['dotsearch'][0])
    if errors:                                                      # the quasi-circular library of panel (b) on these signals
        x = costs('bbh2_precessing')['dotsearch']; y, dy = eff_1percent(e, 'circular_library')
        point(top, x, y, dy, 'D', size=4.2, filled=False); note(top, 'P+HM', x, y)
    v = vt_ratios(name); bottom.axhline(1, color=GRID, lw=0.8, zorder=0); point(bottom, c['b22'], 1, None, 's', ORANGE, 5.8)
    point(bottom, c['iashm'], *v['iashm'], '*', BLACK, 9); point(bottom, c['dotsearch'], *v['dotsearch'], z=6); point(bottom, c['full'], *v['full'], filled=False, z=6)
    if 'cut_global' in v and errors:                                # shown in Fig. 2(a) only
        point(bottom, c['cut_global'], *v['cut_global'], face='#A6CEE9', z=6)
    style(top); style(bottom)
    return c, v


def day_axis(ax):
    """The data are plotted in us per sample; show core-hours per day of data instead."""
    import matplotlib.ticker as mt
    ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    a = ax.secondary_xaxis('bottom', functions=(lambda x: x * PER_DAY, lambda y: y / PER_DAY)); a.tick_params(which='both', direction='out', length=3)
    a.xaxis.set_major_locator(mt.LogLocator(base=10, numticks=12)); a.xaxis.set_major_formatter(mt.LogFormatterMathtext())
    a.xaxis.set_minor_locator(mt.LogLocator(base=10, subs=np.arange(2, 10), numticks=12)); a.xaxis.set_minor_formatter(mt.NullFormatter())
    return a


def figure_2():
    fig, A = plt.subplots(2, 3, figsize=(7.0, 3.3), sharex=True, sharey='row', gridspec_kw={'height_ratios': [1.45, 1], 'width_ratios': [1.6, 1, 1], 'hspace': 0.08, 'wspace': 0.07})
    for j, (name, title) in enumerate([('bbh2_eccentric_precessing', '(a) P+E+HM'), ('bbh2_precessing', '(b) P+HM'), ('bbh2_eccentric', '(c) E+HM')]):
        c, v = draw(A[0, j], A[1, j], name, labels=j == 0); A[0, j].set_title(title, fontsize=9, loc='left')
        if j == 0:
            note(A[1, 0], CUT_LOCAL, c['dotsearch'], sum(v['dotsearch']), -22, 3, va='bottom')
            note(A[1, 0], CUT_GLOBAL, c['cut_global'], v['cut_global'][0] - v['cut_global'][1], -5, -3, va='top')
            note(A[1, 0], NO_CUT, c['full'], sum(v['full']), 8, 3, ha='right', va='bottom')
        day_axis(A[1, j]).set_xticks([1e-2, 1, 1e2] if j else [1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4])
    A[0, 0].set_xlim(0.15, 8e5); A[1, 0].set_ylim(0.88, 1.38)
    A[0, 0].set_ylabel(f'1{PERCENT} effectualness'); A[1, 0].set_ylabel(VT_LABEL); fig.align_ylabels(A[:, 0]); fig.supxlabel(CPU_LABEL, fontsize=9.5, y=0.0)
    fig.legend(*A[0, 1].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.5, borderaxespad=0)
    save(fig, 'fig02_bbh')


def other_region(name, out):
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.3), sharex=True, gridspec_kw={'height_ratios': [1.45, 1], 'hspace': 0.08}); c, v = draw(a, b, name)
    low = name == 'bbh7_precessing'                                 # label below the point, where there is more space
    note(b, CUT_LOCAL, c['dotsearch'], v['dotsearch'][0] - (v['dotsearch'][1] if low else 0), 0 if low else 7, -3 if low else 0, 'center' if low else 'left', 'top' if low else 'center')
    note(b, NO_CUT, c['full'], v['full'][0], -7, 0, ha='right'); y = [r - e for r, e in v.values()], [r + e for r, e in v.values()]
    b.set_ylim(min(0.9, min(y[0]) - 0.03), max(1.1, max(y[1]) + 0.08)); a.set_xlim(c['dotsearch'] / 8, c['full'] * 3)
    a.set_ylabel(f'1{PERCENT} effectualness'); b.set_ylabel(VT_LABEL); day_axis(b).set_xlabel(CPU_LABEL); fig.align_ylabels([a, b])
    a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2, borderaxespad=0); save(fig, out)


if __name__ == '__main__':
    figure_2()
    for name, out in [('bbh4_precessing', 'fig07_precessing_bbh4'), ('bbh7_precessing', 'fig08_precessing_bbh7'), ('bbh4_eccentric', 'fig09_eccentric_bbh4')]:
        other_region(name, out)
