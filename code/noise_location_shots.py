#!/usr/bin/env python
"""Shots needed to locate a channel (Proposition 3, "Shots needed to separate segments").

For each trained four-qubit circuit, true segment s and strength p of the experiment in noise_location.py, the
competing hypotheses are the fingerprints F^{s'}(p') of the other segments on the strength grid. With the readout
values g(b) of the bit strings spanning a range R, the least-squares choice is wrong with probability at most
  sum_{s' != s, p'} exp(-K N (Delta - 2 e)^2 / R^2),   Delta = |F^{s'}(p') - c|,
where c are the expected coefficients and e the error of the model that predicts them (e = 0 for the noiseless
background). The script evaluates the bound against the accuracies of results/noise_location_n4.csv and, for the
ibm_fez background with exact coefficients, compares the nearest separation with twice the error of the
background-corrected prediction.

Writes results/noise_location_shots_n4.csv (one row per family, seed, segment, strength and shot number).
Usage: python noise_location_shots.py --results results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import location_sweep as ls
import noise_location as nl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", default="0-9")
    args = ap.parse_args()
    acc = pd.read_csv(Path(args.results) / "noise_location_n4.csv")
    ideal = acc[(acc.background == "ideal") & (acc.method == "signed")].set_index(["family", "seed", "segment", "p", "N"])
    fez_exact = acc[(acc.background == "fez") & (acc.N == 0)].set_index(["family", "seed", "segment", "p"])
    eta = (1 - nl.P_GRID)[None, :] ** np.arange(nl.N_QUBITS + 1)[:, None]
    rows = []
    for fam in nl.FAMILIES:
        for seed in ls.parse_seeds(args.seeds):
            model = nl.load_model(args.results, fam, seed)
            comp, E, c_clean, states, after, mdiag = nl.fingerprints(model)
            reps, lab = nl.segments(comp)
            inject = [c if c > 0 else 1 for c in reps]
            F = [comp[c] @ eta for c in reps]
            R = float(mdiag.max() - mdiag.min())
            B0 = float(np.abs(model["w"]).sum())
            fez = nl.fez_distributions(model, [(0, None)] + [(c, p) for p in nl.P_TRUE for c in inject])
            scale = nl.exact_coefficients(fez[0], mdiag) / c_clean
            i = 1
            for p in nl.P_TRUE:
                ip = int(np.argmin(np.abs(nl.P_GRID - p)))
                for s in range(len(reps)):
                    c = F[s][:, ip]
                    direct = nl.exact_coefficients(nl.ideal_distributions(states, after, inject[s], p), mdiag)
                    assert np.max(np.abs(direct - c)) < 1e-12
                    others = [t for t in range(len(reps)) if t != s]
                    d = np.concatenate([np.linalg.norm(F[t] - c[:, None], axis=0) for t in others])
                    c_in = nl.exact_coefficients(fez[i], mdiag)
                    i += 1
                    e = float(np.linalg.norm(c_in - scale * c))
                    d_fez = np.concatenate([np.linalg.norm(scale[:, None] * (F[t] - c[:, None]), axis=0) for t in others])
                    res = [np.min(np.sum(np.abs(c_in[:, None] - scale[:, None] * F[t]) ** 2, axis=0)) for t in range(len(reps))]
                    pick = int(np.argmin(res))
                    assert (pick == s) == bool(fez_exact.loc[(fam, seed, s, p)].accuracy == 1.0)
                    for N in nl.SHOTS:
                        rows.append({"family": fam, "seed": seed, "segment": s, "p": p, "N": N,
                                     "R": R, "B0": B0, "clean_norm": float(np.linalg.norm(c_clean)),
                                     "delta": float(d.min()),
                                     "bound": float(min(1.0, np.exp(-nl.K * N * d ** 2 / R ** 2).sum())),
                                     "bound_B0": float(min(1.0, np.exp(-nl.K * N * d ** 2 / (4 * B0 ** 2)).sum())),
                                     "err_obs": float(1 - ideal.loc[(fam, seed, s, p, N)].accuracy),
                                     "e_fez": e, "delta_fez": float(d_fez.min()), "fez_exact_correct": pick == s})
            print(fam, seed, "R %.3f B0 %.3f" % (R, B0), flush=True)
    out = Path(args.results) / "noise_location_shots_n4.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
