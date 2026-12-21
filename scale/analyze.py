"""Summary and figure (Fig. 4) of the large-n local-record experiment (validate_small.py + run_scale.py outputs).

Usage: python analyze.py [out_dir] [figure.pdf]
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import gauss as ga

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'out')
FIG = sys.argv[2] if len(sys.argv) > 2 else str(OUT / 'fig_local_record_scale.pdf')
NS_LIST = [16, 64, 256, 1024]
COLORS = ['#9ecae1', '#6baed6', '#2171b5', '#08306b']          # light -> dark with n

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def validation():
    p = OUT / 'validate_n10_D2.json'
    if not p.exists():
        print('validation: missing')
        return
    v = json.load(open(p))
    res, Ns = v['results'], v['Nlist']
    am = np.array([np.mean(r['acc_mult'], 0) for r in res])
    ac = np.array([np.mean(r['acc_cdf'], 0) for r in res])
    asm = np.array([np.mean(r['acc_smp'], 0) for r in res])
    se = np.sqrt(np.clip(am * (1 - am), 1e-12, None) / (3 * v['reps']))
    print(f"validation n={v['n']} D={v['D']}: {len(res)} circuits, {v['reps']} repetitions per segment and N")
    print(f"  light cone vs exact: max |m| err {max(r['err_m'] for r in res):.1e}, "
          f"max |ZZ| err {max(r['err_pc'] for r in res):.1e}")
    print('  N:                ' + ' '.join(f'{N:>6}' for N in Ns))
    print('  multinomial mean: ' + ' '.join(f'{x:6.3f}' for x in am.mean(0)))
    print('  Gaussian CDF:     ' + ' '.join(f'{x:6.3f}' for x in ac.mean(0)))
    print('  Gaussian draws:   ' + ' '.join(f'{x:6.3f}' for x in asm.mean(0)))
    z = (am - ac) / se
    print(f'  per circuit and N: max |mult - CDF| {np.abs(am - ac).max():.3f}, '
          f'max |z| {np.abs(z).max():.1f}, mean |mult - CDF| {np.abs(am - ac).mean():.4f}')
    print(f'  circuit-mean |mult - CDF| per N: ' + ' '.join(f'{x:.3f}' for x in np.abs(am.mean(0) - ac.mean(0))))
    n90m = [ga.n_at(a, Ns) for a in am]
    n90c = [ga.n_at(a, Ns) for a in ac]
    print(f'  N at 90%: multinomial median {np.median(n90m):.0f}, CDF median {np.median(n90c):.0f}; '
          f'Prop. 3 median {np.median([r["n_suff"] for r in res]):.0f}')


def scale():
    rows = []
    for n in NS_LIST:
        p = OUT / f'scale_n{n}_D2.npz'
        if not p.exists():
            print(f'n={n}: missing')
            continue
        z = np.load(p)
        acc = z['acc'].mean(1)                                    # (C, len(Ns)), mean over true segments
        Ns = z['Ns']
        n90 = np.array([ga.n_at(a, Ns) or np.nan for a in acc])
        S = z['d2'].shape[1]
        off = ~np.eye(S, dtype=bool)
        d2min = np.array([d[off].min() for d in z['d2']]) / n
        rows.append(dict(n=n, Ns=Ns, acc=acc, n90=n90, nsuff=z['n_suff'], tfp=z['t_fp'], tpc=z['t_pc'],
                         d2min=d2min, C=len(acc)))
        print(f"n={n:5d} ({len(acc)} circuits): N90 median {np.nanmedian(n90):7.1f} "
              f"[min {np.nanmin(n90):.1f}, max {np.nanmax(n90):.1f}, missing {np.isnan(n90).sum()}]; "
              f"Prop. 3 median {np.median(z['n_suff']):.0f} max {z['n_suff'].max():.0f}; "
              f"min Delta^2/n median {np.median(d2min):.2e}; "
              f"fingerprints {np.median(z['t_fp']):.3f} s, shot covariance {np.median(z['t_pc']):.1f} s")
    if len(rows) >= 2:
        x = np.log([r['n'] for r in rows])
        y = np.log([np.nanmedian(r['n90']) for r in rows])
        print(f'  slope of log N90 against log n: {np.polyfit(x, y, 1)[0]:.2f}')
        t = np.log([np.median(r['tfp']) for r in rows])
        print(f'  slope of log fingerprint time against log n: {np.polyfit(x, t, 1)[0]:.2f}')
    return rows


def figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.6), gridspec_kw=dict(wspace=0.45))
    ax = axes[0]
    for r, c in zip(rows, COLORS):
        med = np.median(r['acc'], 0)
        lo, hi = np.percentile(r['acc'], [10, 90], axis=0)
        ax.fill_between(r['Ns'], lo, hi, color=c, alpha=0.25, lw=0)
        ax.plot(r['Ns'], med, color=c, lw=1.0)
    ax.axhline(1 / 3, color='0.5', lw=0.6, ls=':', zorder=0)
    ax.set_xscale('log')
    ax.set_xlim(1, 4096)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Shots per grid point')
    ax.set_ylabel('Accuracy')
    ax.set_title('(a)', loc='left', fontweight='bold')
    ax = axes[1]
    ns = np.array([r['n'] for r in rows])
    med = np.array([np.nanmedian(r['n90']) for r in rows])
    lo = np.array([np.nanmin(r['n90']) for r in rows])
    hi = np.array([np.nanmax(r['n90']) for r in rows])
    ax.errorbar(ns, med, yerr=[med - lo, hi - med], color='#08519c', marker='o', ms=3, lw=1.0, capsize=2,
                capthick=0.6, elinewidth=0.6)
    gm = np.array([np.median(r['nsuff']) for r in rows])
    ax.plot(ns, gm, color='0.5', ls='--', marker='s', ms=3, lw=1.0)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(ns)
    ax.set_xticklabels([str(v) for v in ns])
    ax.set_xlabel('Number of qubits $n$')
    ax.set_ylabel('Shots per grid point')
    ax.set_title('(b)', loc='left', fontweight='bold')
    for a in axes:
        a.spines[['top', 'right']].set_visible(False)
    handles = [plt.Line2D([], [], color=c, lw=1.0, label=f'$n={r["n"]}$') for r, c in zip(rows, COLORS)]
    handles += [plt.Line2D([], [], color='#08519c', marker='o', ms=3, lw=1.0, label='90% accuracy'),
                plt.Line2D([], [], color='0.5', ls='--', marker='s', ms=3, lw=1.0, label='Proposition 3')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.22),
               handlelength=1.6, columnspacing=1.0)
    fig.savefig(FIG, bbox_inches='tight')
    fig.savefig(Path(FIG).with_suffix('.png'), dpi=200, bbox_inches='tight')
    print(f'figure -> {FIG}')


if __name__ == '__main__':
    validation()
    rows = scale()
    if rows:
        figure(rows)
