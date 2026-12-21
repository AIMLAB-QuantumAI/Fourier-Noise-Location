#!/usr/bin/env python
"""Fig. 3 of the paper (Sec. 6, "Locating Noise from the Spectrum"): accuracy of locating an injected depolarizing
channel against the number of shots per grid point, n = 4, 10 seeds. Columns: single-encoding circuits (four segments)
and two-layer ansatz (two segments). Top row: trained output (signed fingerprint with a noiseless background, signed
fingerprint under the ibm_fez model with the background correction, unsigned weight-energy control with a noiseless
background). Bottom row: full measurement record, all Z strings (noiseless background, ibm_fez model).
Markers/line styles: p = 0.05 / 0.2. The dotted line is the chance level."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import plot_location_sweep  # noqa: F401  (shared rcParams)

DARK, LIGHT, GREY = "#08519c", "#6baed6", "0.6"
TOP = [("ideal", "signed", DARK), ("fez", "signed", LIGHT), ("ideal", "energy", GREY)]
BOTTOM = [("ideal", DARK), ("fez", LIGHT)]
STYLE = {0.05: dict(ls="--", marker="o"), 0.2: dict(ls="-", marker="s")}


def curve(ax, s, color, st):
    ax.plot(s.index, s.values, color=color, ms=3.0, lw=1.0, mfc=color, mec=color, **st)


def frame(ax, chance):
    ax.axhline(chance, color="0.5", lw=0.6, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="../figures/fig_noise_location.pdf")
    args = ap.parse_args()
    out_df = pd.read_csv(Path(args.results) / "noise_location_n4.csv")
    rec_df = pd.read_csv(Path(args.results) / "noise_location_record_n4.csv")
    out_df, rec_df = out_df[out_df.N > 0], rec_df[rec_df.N > 0]
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.75), sharex=True, sharey=True)
    for col, (fam, chance) in enumerate([("single_enc_D3", 0.25), ("two_layer", 0.5)]):
        for bg, method, color in TOP:
            for p, st in STYLE.items():
                d = out_df[(out_df.family == fam) & (out_df.background == bg) & (out_df.method == method) & (out_df.p == p)]
                curve(axes[0, col], d.groupby("N").accuracy.mean(), color, st)
        for bg, color in BOTTOM:
            for p, st in STYLE.items():
                d = rec_df[(rec_df.family == fam) & (rec_df.background == bg) & (rec_df.p == p)]
                curve(axes[1, col], d.groupby("N").accuracy.mean(), color, st)
        frame(axes[0, col], chance)
        frame(axes[1, col], chance)
        axes[1, col].set_xlabel("Shots per grid point")
    axes[0, 0].set_ylabel("Accuracy\n(trained output)")
    axes[1, 0].set_ylabel("Accuracy\n(full record)")
    for ax, lab in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.set_title(lab, loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=DARK, lw=1.0, label="Signed, noiseless background"),
               plt.Line2D([], [], color=LIGHT, lw=1.0, label="Signed, ibm_fez model"),
               plt.Line2D([], [], color=GREY, lw=1.0, label="Unsigned weight energy")]
    handles += [plt.Line2D([], [], color="0.2", lw=1.0, ms=3.0, label=f"$p={p}$", **st) for p, st in STYLE.items()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
