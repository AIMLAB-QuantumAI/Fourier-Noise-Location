#!/usr/bin/env python
"""Figure: Z-dephasing location sweep (companion of the depolarizing sweep figure).
Top row: R_omega at every cut (lines = string-level prediction of the cut-response lemma, open markers = channel applied to the state,
thin translucent vertical lines = one std over seeds). Bottom row: mean transverse weight wperp (number of X/Y sites, energy weighted).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_location_sweep import COLORS, MARKERS, spread


def load(results, circuit, n):
    df = pd.read_csv(Path(results) / f"dephasing_{circuit}_n{n}.csv")
    return df[df.omega > 0]


def panel_R(ax, df, g):
    cuts = sorted(df.cut.unique())
    labels = [df[df.cut == c].cut_label.iloc[0].replace(" (out)", "") for c in cuts]
    for om in [1, 2, 3, 4]:
        d = df[df.omega == om]
        pred = d.groupby("cut")[f"R_pred_g{g}"].agg(["mean", "std"])
        obs = d.groupby("cut")[f"R_obs_g{g}"].agg(["mean", "std"])
        spread(ax, obs.index, obs["mean"], obs["std"], COLORS[om])
        ax.plot(pred.index, pred["mean"], color=COLORS[om], lw=1.0, zorder=2)
        ax.plot(obs.index, obs["mean"], MARKERS[om], ms=3.5, mfc="white", mec=COLORS[om], lw=0, zorder=3)
    ax.axhline(1.0, color="0.6", lw=0.5, ls=":", zorder=1)
    ax.set_xticks(cuts)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(r"Spectral response $R_\omega$")
    ax.spines[["top", "right"]].set_visible(False)


def panel_w(ax, df):
    cuts = sorted(df.cut.unique())
    labels = [df[df.cut == c].cut_label.iloc[0].replace(" (out)", "") for c in cuts]
    for om in [1, 2, 3, 4]:
        d = df[df.omega == om]
        wb = d.groupby("cut")["wperp"].agg(["mean", "std"])
        spread(ax, wb.index, wb["mean"], wb["std"], COLORS[om])
        ax.plot(wb.index, wb["mean"], "-" + MARKERS[om], color=COLORS[om], ms=3.5, mfc="white", mec=COLORS[om], lw=1.0, zorder=3)
    ax.set_xticks(cuts)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(r"Mean transverse weight $\bar w^{\,c}_{\omega,\perp}$")
    ax.set_xlabel("Noise location (cut after gate)")
    ax.spines[["top", "right"]].set_visible(False)


def make_figure(results, n, g, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex="col")
    for j, circuit in enumerate(["single_enc_D3", "two_layer"]):
        df = load(results, circuit, n)
        panel_R(axes[0, j], df, g)
        panel_w(axes[1, j], df)
    for ax, lab in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.set_title(lab, loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=COLORS[om], marker=MARKERS[om], mfc="white", mec=COLORS[om], ms=3.5, lw=1.0,
                          label=rf"$\omega={om}$") for om in [1, 2, 3, 4]]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--gamma", default="0.025")
    ap.add_argument("--out_dir", default="../figures")
    args = ap.parse_args()
    for n in [4, 8]:
        try:
            make_figure(args.results, n, args.gamma, Path(args.out_dir) / f"fig_dephasing_sweep_n{n}.pdf")
        except FileNotFoundError as e:
            print("skip n =", n, e)
