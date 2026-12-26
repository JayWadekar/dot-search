"""Fig. 3: sensitivity against compute for the NSBH searches, split into sub-populations.

Triangles: strongly precessing (chi_1perp > 0.67) or eccentric (e_10 >~ 0.2, i.e. e_20 > 0.1 at 20 Hz) signals.  Open blue
symbols: upper bound on the VT without the energy cut (App. D).  Open squares: (2,2) bank with time slicing, for which we
assume the sensitivity of the (2,2) bank.
"""
from bbh import day_axis
from common import BLUE, CPU_LABEL, DOTSEARCH, FAR, GRID, ORANGE, PERCENT, VT_LABEL, cost, eff_1percent, load, note, plt, point, save, style, vt


def costs(name, mc):
    s = cost.SEARCHES[name]
    return cost.dot_search(**s)['total'], cost.template_bank(cost.n_bank(name)), cost.TIME_SLICED_BANK[mc]


def precessing(top, bottom):
    bottom.axhline(1, color=GRID, lw=0.8, zorder=0); OPEN = {2.4: 16375, 4.0: 36650}    # library of the upper bound
    for mc in (2.4, 4.0):
        name = f'nsbh_mc{mc}_precessing'; ours, bank, sliced = costs(name, mc); s = cost.SEARCHES[name]
        bound = cost.full_statistic(s['n_svd'], s['r'], OPEN[mc]); eff, ev = load('effectualness', name), load('vt_events', name)
        label = rf'$\mathcal{{M}} = {mc:.1f}\,M_\odot$'
        # triangles are shifted sideways by a factor 1.3 for clarity; they have the same cost as the circles
        for strong, marker, shift in [(False, 'o', 1), (True, '^', 1.3)]:
            if strong and mc < 3:
                continue                                            # shown only where precession matters most
            text = label + (r', $\chi_{1\perp} > 0.67$' if strong else ''); cut_e, cut_v = (eff['chi1_perp'] > 0.67, ev['chi1_perp'] > 0.67) if strong else (None, None)
            y, y22 = (eff_1percent(eff, k, cut_e)[0] for k in ('dotsearch', 'b22')); m22 = marker if strong else 's'
            point(top, ours / shift, y, None, marker, size=6.5); point(top, bank / shift, y22, None, m22, ORANGE, 5.8); point(top, sliced / shift, y22, None, m22, ORANGE, 5.5, filled=False)
            note(top, text, ours / shift, y, 7, -7 if strong else (8 if mc < 3 else 0))
            if not strong:
                note(top, label, bank, y22, color=ORANGE)
            v, b = vt.vt_ratio(ev, 'dotsearch', far=FAR, select=cut_v), vt.vt_ratio(ev, 'upper_bound', far=FAR, select=cut_v)
            point(bottom, ours / shift, *v, marker, z=6); point(bottom, bound * shift, *b, marker, filled=False, z=6); note(bottom, text, ours / shift, v[0])
            if not strong:
                point(bottom, bank, 1, None, 's', ORANGE, 5.8); point(bottom, sliced, 1, None, 's', ORANGE, 5.5, filled=False); note(bottom, label, bound, b[0], -7, ha='right')
    bottom.set_ylim(0.88, 1.87); top.set_xlim(2, 4e5)


def eccentric(top, bottom):
    name = 'nsbh_mc2.4_eccentric'; ours, bank, sliced = costs(name, 2.4); eff, ev = load('effectualness', name), load('vt_events', name)
    bottom.axhline(1, color=GRID, lw=0.8, zorder=0); point(bottom, bank, 1, None, 's', ORANGE, 5.8); point(bottom, sliced, 1, None, 's', ORANGE, 5.5, filled=False)
    for strong, marker, shift, text in [(False, 'o', 1, r'$e_{10} \lesssim 0.35$'), (True, '^', 1.18, r'$e_{10} \gtrsim 0.2$')]:
        cut_e, cut_v = (eff['e20'] > 0.1, ev['e20'] > 0.1) if strong else (None, None); m22 = marker if strong else 's'; y22 = eff_1percent(eff, 'b22', cut_e)
        point(top, ours * shift, *eff_1percent(eff, 'dotsearch', cut_e), marker); point(top, bank * shift, *y22, m22, ORANGE, 5.5); point(top, sliced * shift, *y22, m22, ORANGE, 5.5, filled=False)
        v = vt.vt_ratio(ev, 'dotsearch', far=FAR, select=cut_v); point(bottom, ours, *v, marker, z=6); note(bottom, text, ours, v[0])
    bottom.set_ylim(0.85, 4.1); top.set_xlim(2, 4e2)


if __name__ == '__main__':
    fig, A = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex='col', gridspec_kw={'height_ratios': [1.0, 1.35], 'hspace': 0.08, 'wspace': 0.22})
    precessing(*A[:, 0]); eccentric(*A[:, 1])
    for a in A.flat:
        style(a)
    for a in A[0]:
        a.set_ylim(0.5, 1.0)
    for a in A[1]:
        day_axis(a)
    for kw in [dict(marker='o', color=BLUE, mec='white', label=DOTSEARCH), dict(marker='s', color=ORANGE, mec='white', label=r'$(2,2)$-only template bank'),
               dict(marker='s', color=ORANGE, mfc='white', label=r'$(2,2)$ bank + time slicing'), dict(marker='o', color=BLUE, mfc='white', label='no cut + global marg.')]:
        A[0, 0].plot([], [], ls='', ms=6, **kw)
    A[0, 0].set_ylabel(f'1{PERCENT} effectualness'); A[1, 0].set_ylabel(VT_LABEL); fig.align_ylabels(A[:, 0]); fig.supxlabel(CPU_LABEL, fontsize=9.5, y=0.022)
    A[0, 0].set_title('(a) precessing NSBH', fontsize=9, loc='left'); A[0, 1].set_title(r'(b) eccentric NSBH, $\mathcal{M} = 2.4\,M_\odot$', fontsize=9, loc='left')
    fig.legend(*A[0, 0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.93), ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.4)
    save(fig, 'fig03_nsbh')
