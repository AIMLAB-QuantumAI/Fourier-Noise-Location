"""Noise-location sweeps, responses only (Fig. 2).

(a),(b) local depolarizing noise (p = 0.05) and (c),(d) Z-dephasing (gamma = 0.025) at one cut at a time, for the
single-encoding circuits (left) and the two-layer ansatz (right), four qubits. Lines = cut-response lemma, open
markers = channel applied to the state, thin vertical lines = one std over the 10 seeds."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_dephasing_sweep as pds
import plot_location_sweep as pls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="../figures/fig_location_sweeps.pdf")
    args = ap.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.3), sharex="col")
    for j, circuit in enumerate(["single_enc_D3", "two_layer"]):
        pls.panel_R(axes[0, j], pls.load(args.results, circuit, 4), "0.05")
        pds.panel_R(axes[1, j], pds.load(args.results, circuit, 4), "0.025")
        axes[1, j].set_xlabel("Noise location (cut after gate)")
        axes[0, j].set_xlabel("")
    for ax in axes.flat:  # the paper calls R_omega the amplitude response
        ax.set_ylabel(r"Amplitude response $R_\omega$")
    for ax in axes[0]:  # the longer label would touch the one below it, so move the pair apart a little
        ax.yaxis.label.set_y(0.55)
    for ax in axes[1]:
        ax.yaxis.label.set_y(0.45)
    for ax, lab in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.set_title(lab, loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], color=pls.COLORS[om], marker=pls.MARKERS[om], mfc="white", mec=pls.COLORS[om],
                          ms=3.5, lw=1.0, label=rf"$\omega={om}$") for om in [1, 2, 3, 4]]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(args.out)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
