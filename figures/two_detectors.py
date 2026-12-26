"""Fig. 10: idealized search with two detectors (App. H), precessing signals in BBH-2, without the signal-consistency test.

The coherent statistic, Eq. (H1), is evaluated only for candidates whose sum of the two single-detector dot-search
statistics exceeds a cut; raising the cut lowers the compute.
"""
import numpy as np
from common import BLUE, DOTSEARCH, FAR, GRID, ORANGE, VT_LABEL, cost, load, note, plt, point, save, vt

# Each candidate is evaluated at 17 time samples, at up to 128 library points and 4096 orientation draws
SAMPLES, POINTS, DRAWS, SAMPLE_RATE = 17, 128, 4096, 2048
CUTS = (None, 10.0, 12.0, 14.0)              # None: the lowest cut that we ran (statistic of about 8)


def results(ev):
    """[(cost in us per sample, VT ratio, error)] for the coherent statistic at each cut, and for the incoherent sum."""
    T = float(ev['T_noise']); one = cost.dot_search(**cost.SEARCHES['bbh2_precessing'])['total']; coherent = []
    base = {k: ev[k] for k in ('weight', 'nseg', 'noise_b22', 'noise_b22_seg', 'inj_b22')}; base['T_seg'] = T / int(ev['nseg'])
    for c in CUTS:
        keep = np.isfinite(ev['noise_coherent']) if c is None else ev['noise_sum'] >= c; c = ev['noise_sum'][keep].min() if c is None else c
        e = dict(base, noise_x=np.where(keep, ev['noise_coherent'], -np.inf), noise_x_seg=ev['noise_seg'], inj_x=np.where(ev['inj_sum'] >= c, ev['inj_coherent'], -np.inf))
        second = keep.sum() / T * SAMPLES * POINTS * DRAWS * cost.ORIENTATION / SAMPLE_RATE; coherent.append((2 * one + second, *vt.vt_ratio(e, 'x', far=FAR, test=False)))
    e = dict(base, noise_x=ev['noise_sum'], noise_x_seg=ev['noise_seg'], inj_x=ev['inj_sum'])
    return coherent, (2 * one, *vt.vt_ratio(e, 'x', far=FAR, test=False)), 2 * cost.template_bank(cost.N_BANK['bbh2'])


if __name__ == '__main__':
    coherent, total, bank = results(load('vt_events', 'bbh2_two_detectors')); fig, ax = plt.subplots(figsize=(3.4, 2.35)); x, y, err = np.array(coherent).T
    ax.plot(x, y, '-', color=BLUE, lw=1.0, zorder=3)
    for k in range(len(x)):
        point(ax, x[k], y[k], err[k], size=6.5 if k == 0 else 4)
    note(ax, 'coherent ' + DOTSEARCH, x[0], y[0], 8, 4, va='bottom', size=8); note(ax, 'higher\ncandidate cut', x[-1], y[-1] + err[-1], 0, 3, 'center', 'bottom', 7)
    point(ax, *total, filled=False); note(ax, 'sum of single-detector\n' + DOTSEARCH + ' statistics', total[0], total[1], 8)
    point(ax, bank, 1, None, 's', ORANGE, 5.8); note(ax, 'coincident $(2,2)$-only\ntemplate bank', bank, 1, 4, 8, 'right', 'bottom', color=ORANGE)
    ax.set(xscale='log', xlim=(2.5, 70), ylim=(0.88, 1.19), ylabel=VT_LABEL, xlabel=r'compute per output sample [$\mu$s, 1 core]'); ax.grid(axis='y', color=GRID, lw=0.4)
    ax.set_xticks([3, 10, 30], ['3', '10', '30']); ax.spines[['top', 'right']].set_visible(False); ax.set_title('Two detectors, precessing + higher harmonics, BBH-2', fontsize=8.5, pad=4)
    for r in (coherent[0], total):
        print('cost %.2f us, VT ratio %.3f +- %.3f' % r)
    save(fig, 'fig10_two_detectors')
