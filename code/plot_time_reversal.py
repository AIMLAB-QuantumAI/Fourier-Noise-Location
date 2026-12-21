#!/usr/bin/env python
"""Fig. 5 of the paper (Sec. 7, "Time Reversal and Non-Unital Noise"), ibm_fez median model with twirled readout,
n = 4, 10 seeds, 16 grid points, N shots per grid point and input.
(a), (b) accuracy of locating a delay (thermal relaxation during t_d) on one qubit at one cut from the odd part, qubit
and group of cuts counted, for the single-encoding circuits and the two-layer ansatz. Dotted line, chance
(uniform guess among all cut-qubit pairs: 1/18 and 1/14).
Line styles: t_d = 5 us (dashed), 20 us (solid)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import plot_location_sweep  # noqa: F401  (shared rcParams)

DARK = "#08519c"
# (family, chance level): a uniform guess among all (cut, qubit) pairs, 9 x 4 and 7 x 4, hits the right qubit and
# group with probability |group| / pairs, averaged over the delay positions: 2/36 and (2 + 1 + 3) / 3 / 28
FAMS = [("single_enc_D3", 2 / 36), ("two_layer", 2 / 28)]
DELAY = {5e-6: dict(ls="--", marker="o"), 20e-6: dict(ls="-", marker="s")}


def curve(ax, s, color, st):
    ax.plot(s.index, s.values, color=color, ms=3.0, lw=1.0, mfc=color, mec=color, **st)


def frame(ax):
    ax.set_xscale("log")
    ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="../figures/fig_time_reversal.pdf")
    args = ap.parse_args()
    d = pd.read_csv(Path(args.results) / "time_reversal_delay_n4.csv")
    d = d[d.N > 0]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.65), sharex=True, sharey=True)
    for col, (fam, chance) in enumerate(FAMS):
        ax = axes[col]
        for td, st in DELAY.items():
            dd = d[(d.family == fam) & (d.delay == td)]
            curve(ax, dd.groupby("N").acc.mean(), DARK, st)
        ax.axhline(chance, color="0.5", lw=0.6, ls=":", zorder=0)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Shots per grid point")
        frame(ax)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel("Accuracy")
    for ax, lab in zip(axes, ["(a)", "(b)"]):
        ax.set_title(lab, loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=DARK, lw=1.0, ms=3.0, mfc=DARK, mec=DARK,
                          label=rf"$t_d={td * 1e6:.0f}\,\mu$s", **st) for td, st in DELAY.items()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
