#!/usr/bin/env python
"""Panels of the location-sweep figure (Sec. 5): response and mean weight versus noise location.

Top row: R_omega (p = 0.05) at every cut. Lines = cut-response lemma prediction (mean over seeds),
open markers = channel applied to the state (mean), thin translucent vertical lines = one std over seeds.
Bottom row: location-resolved mean weight wbar_omega.
Columns: single-encoding circuit (one E, three CZ blocks) and the two-layer ansatz.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728"}  # one color per omega
MARKERS = {1: "o", 2: "s", 3: "^", 4: "D"}
OFFSET = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}  # no horizontal dodge (kept for the companion scripts)
SPREAD = dict(alpha=0.35, lw=1.2, zorder=1)  # style of the one-std spread lines


def spread(ax, x, mean, std, color):
    ax.vlines(x, mean - std, mean + std, color=color, **SPREAD)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(results, circuit, n):
    df = pd.read_csv(Path(results) / f"sweep_{circuit}_n{n}.csv")
    return df[df.omega > 0]


def panel_R(ax, df, p):
    cuts = sorted(df.cut.unique())
    labels = [df[df.cut == c].cut_label.iloc[0].replace(" (out)", "") for c in cuts]
    for om in [1, 2, 3, 4]:
        d = df[df.omega == om]
        pred = d.groupby("cut")[f"R_pred_p{p}"].agg(["mean", "std"])
        obs = d.groupby("cut")[f"R_obs_p{p}"].agg(["mean", "std"])
        spread(ax, obs.index, obs["mean"], obs["std"], COLORS[om])
        ax.plot(pred.index, pred["mean"], color=COLORS[om], lw=1.0, zorder=2)
        ax.plot(obs.index, obs["mean"], MARKERS[om], ms=3.5, mfc="white", mec=COLORS[om], lw=0, zorder=3)
    ax.set_xticks(cuts)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(r"Spectral response $R_\omega$")
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)


def panel_w(ax, df):
    cuts = sorted(df.cut.unique())
    labels = [df[df.cut == c].cut_label.iloc[0].replace(" (out)", "") for c in cuts]
    for om in [1, 2, 3, 4]:
        d = df[df.omega == om]
        wb = d.groupby("cut")["wbar"].agg(["mean", "std"])
        spread(ax, wb.index, wb["mean"], wb["std"], COLORS[om])
        ax.plot(wb.index, wb["mean"], "-" + MARKERS[om], color=COLORS[om], ms=3.5, mfc="white", mec=COLORS[om], lw=1.0, zorder=3)
    ax.set_xticks(cuts)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(r"Mean Pauli weight $\bar w_\omega^{\,c}$")
    ax.set_xlabel("Noise location (cut after gate)")
    ax.spines[["top", "right"]].set_visible(False)


def make_figure(results, n, p, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex="col")
    for j, circuit in enumerate(["single_enc_D3", "two_layer"]):
        df = load(results, circuit, n)
        panel_R(axes[0, j], df, p)
        panel_w(axes[1, j], df)
    for ax, lab in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.set_title(lab, loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=COLORS[om], marker=MARKERS[om], mfc="white", mec=COLORS[om],
                          ms=3.5, lw=1.0, label=rf"$\omega={om}$") for om in [1, 2, 3, 4]]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--p", default="0.05")
    ap.add_argument("--out_dir", default="../figures")
    args = ap.parse_args()
    for n in [4, 8]:
        try:
            make_figure(args.results, n, args.p, Path(args.out_dir) / f"fig_location_sweep_n{n}.pdf")
        except FileNotFoundError as e:
            print("skip n =", n, e)
