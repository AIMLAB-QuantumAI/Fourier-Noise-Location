#!/usr/bin/env python
"""Summary of the device-model tests with and without coherent errors (coherent_background.py).

For each folder (the stored results of the paper and results/coherent_s<scale>) the script prints the quantities that
the paper quotes for the ibm_fez background, computed the way the figures aggregate them (accuracy averaged over seeds
and true segments or positions, errors as medians):
  Sec. 5     largest |R_hw - R_ideal| per channel, native attenuation, pinned values and the amplification of omega = 1
  Sec. 6     accuracy against shots (trained output and full record), exact-coefficient accuracy, strength error,
             top-mode response after E1, error of the background-corrected prediction
  Sec. 7     native T1 error, delay location accuracy, T1 and T2 errors at a known position
Usage: python coherent_summary.py [folders...]   (default: results results/coherent_s0 results/coherent_s0.25
                                                 results/coherent_s1)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def first_pass(series, level=0.9):
    s = series[series.index > 0].sort_index()
    hit = s[s >= level]
    return int(hit.index[0]) if len(hit) else None


def sec4(d):
    f = d / "fakefez_sweep_n4.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    df["dev"] = (df.R_hw - df.R_ideal).abs()
    print("  Sec. 5   max |R_hw - R_ideal|:", df.groupby("channel").dev.max().round(4).to_dict(),
          " mean:", df.groupby("channel").dev.mean().round(5).to_dict())
    nat = df.drop_duplicates(["seed", "omega"])
    att = 1 - nat.c_native_abs / nat.c_clean_abs
    by_om = (1 - nat.groupby("omega").apply(lambda g: (g.c_native_abs / g.c_clean_abs).mean()))
    print(f"           native attenuation per (seed, omega) {att.min():.3f}..{att.max():.3f}, seed mean per omega "
          f"{by_om.min():.3f}..{by_om.max():.3f}")
    for lab in ["E1", "R1"]:
        dep = df[(df.channel == "depolarizing") & (df.cut_label == lab)]
        print(f"           depolarizing at {lab}: " + ", ".join(
            f"R{om} {g.R_hw.mean():.4f}+-{g.R_hw.std():.4f} (ideal {g.R_ideal.mean():.4f})" for om, g in dep.groupby("omega")))
    deph = df[(df.channel == "dephasing") & (df.cut_label == "E1") & (df.omega == 1)]
    print(f"           dephasing after E1, omega 1: R_hw {deph.R_hw.mean():.4f}+-{deph.R_hw.std():.4f}, "
          f"amplified in {int((deph.R_hw > 1).sum())}/{len(deph)} seeds (ideal {deph.R_ideal.mean():.4f})")


def sec5(d):
    f, fr = d / "noise_location_n4.csv", d / "noise_location_record_n4.csv"
    if not f.exists():
        return
    out = pd.read_csv(f)
    out = out[(out.background == "fez") & (out.method == "signed")]
    print("  Sec. 6   trained output, fez background: accuracy (mean over seeds and segments)")
    for (fam, p), g in out.groupby(["family", "p"]):
        acc = g.groupby("N").accuracy.mean()
        big = g[g.N >= 1e5].groupby("N").p_err_median.median()
        print(f"           {fam:14s} p={p:<5} exact {acc.loc[0]:.3f}  N=1e5 {acc.loc[100000]:.3f}  N=1e6 "
              f"{acc.loc[1000000]:.3f}  first N>=90%: {first_pass(acc)}  strength err (N>=1e5, max of medians) "
              f"{big.max():.1e}")
    if fr.exists():
        rec = pd.read_csv(fr)
        rec = rec[rec.background == "fez"]
        print("           full record, fez background")
        for (fam, p), g in rec.groupby(["family", "p"]):
            acc = g.groupby("N").accuracy.mean()
            big = g[g.N >= 1e5].groupby("N").p_err_median.median()
            print(f"           {fam:14s} p={p:<5} exact {acc.loc[0]:.3f}  N=1e3 {acc.loc[1000]:.3f}  N=1e4 "
                  f"{acc.loc[10000]:.3f}  first N>=90%: {first_pass(acc)}  strength err (N>=1e5) {big.max():.1e}")
    ft = d / "noise_location_topmode_n4.csv"
    if ft.exists():
        top = pd.read_csv(ft)
        s0 = top[(top.family == "single_enc_D3") & (top.segment == 0)]
        dev = (s0.R4 - (1 - s0.p) ** 4).abs()
        later = top[(top.family == "single_enc_D3") & (top.segment > 0)]
        rng = later.groupby("p").R4.agg(["min", "max"]).round(3).to_dict("index")
        print(f"           top mode after E1: max |R4 - (1-p)^4| = {dev.max():.1e}; later segments R4 range {rng}")
    fs = d / "noise_location_shots_n4.csv"
    if fs.exists():
        sh = pd.read_csv(fs).drop_duplicates(["family", "seed", "segment", "p"])
        rel = sh.e_fez / sh.clean_norm
        sub = sh[(sh.family == "single_enc_D3") & sh.seed.isin([0, 8])]
        rs = sub.e_fez / sub.clean_norm
        print(f"           corrected-prediction error e_fez/|c|: all {rel.min():.4f}..{rel.max():.4f}, single-encoding "
              f"seeds 0 and 8 {rs.min():.4f}..{rs.max():.4f}; exact fez fit correct in "
              f"{int(sh.fez_exact_correct.sum())}/{len(sh)}")


def sec8(d):
    fn, fd = d / "time_reversal_native_n4.csv", d / "time_reversal_delay_n4.csv"
    if not fn.exists():
        return
    nat = pd.read_csv(fn)
    print("  Sec. 7   native T1 from the odd part: median relative error (exact / 1e5 / 1e6 shots)")
    for fam, g in nat.groupby("family"):
        m = g.groupby("N").rel_err_median.median()
        ex = g[g.N == 0]
        bias = (ex.T1_median / ex.T1_true - 1)
        print(f"           {fam:14s} exact bias {bias.min():+.3f}..{bias.max():+.3f}  1e5 {m.loc[100000]:.3f}  "
              f"1e6 {m.loc[1000000]:.3f}")
    if fd.exists():
        dl = pd.read_csv(fd)
        print("           delay location (qubit and group): accuracy, exact cut, T1 and T2 errors at a known position")
        for (fam, td), g in dl.groupby(["family", "delay"]):
            acc = g.groupby("N").acc.mean()
            ex = g[g.N == 0]
            t1 = g.groupby("N").T1_rel_err_median.median()
            t2 = g.groupby("N").T2_rel_err_median.median()
            print(f"           {fam:14s} t_d={td * 1e6:>4.0f}us exact {acc.loc[0]:.3f} (cut {ex.acc_cut.mean():.3f})  "
                  f"1e4 {acc.loc[10000]:.3f}  1e5 {acc.loc[100000]:.3f}  first N>=90%: {first_pass(acc)}  "
                  f"T1 err exact {t1.loc[0]:.4f} / 1e5 {t1.loc[100000]:.4f}  T2 err exact {t2.loc[0]:.4f} / 1e5 "
                  f"{t2.loc[100000]:.4f}")


def main():
    folders = sys.argv[1:] or ["results", "results/coherent_s0", "results/coherent_s0.25", "results/coherent_s1"]
    for f in folders:
        d = Path(f)
        if not d.exists():
            continue
        info = d / "coherent_model.json"
        print(f"== {f}" + (f"  {info.read_text().strip().replace(chr(10), ' ')}" if info.exists() else "  (paper)"))
        sec4(d)
        sec5(d)
        sec8(d)


if __name__ == "__main__":
    main()
