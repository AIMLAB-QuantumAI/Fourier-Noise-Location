#!/usr/bin/env python
"""Locating a channel from the full measurement record (Sec. 6, "Locating Noise from the Spectrum").

Every shot gives a bit string, so the Fourier coefficients of every Z string Z_S follow from the same data as the
trained output. Each Z_S is a readout to which the lemma "Pauli-diagonal channel at a cut" applies, and the stacked
fingerprints F^c_{S,omega}(p) = sum_w (1-p)^w c^c_{S,omega,w} replace those of the trained readout in the least-squares
choice of segment and strength. Entries whose clean coefficient is smaller than THR in magnitude are left out, since
the background correction divides by them. Backgrounds and injection points are those of noise_location.py:
  ideal : noiseless background, prediction F_S(p);
  fez   : ibm_fez median model, prediction F_S(p) * c_hat^bg_S / c_S with the background measured with the same shots.
Proposition 3 ("Shots needed to separate segments") with n_S strings bounds the error by
  sum_h exp(-K N Delta_h^2 / (4 n_S)),
evaluated here for the noiseless background.

Writes results/noise_location_record_n4.csv.
Usage: python noise_location_record.py --results results
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd

import location_sweep as ls
import noise_location as nl

THR = 0.01
REPS = 200


def string_fingerprints(model):
    """Weight-resolved components comp[S, cut, k, w] and clean coefficients c[S, k] of every Z string as readout."""
    nsub = len(model["subs"])
    comps, cleans = [], []
    for j in range(nsub):
        mj = copy.deepcopy(model)
        mj["w"], mj["bias"] = np.eye(nsub)[j], 0.0
        comp, _, c_clean, _, _, _ = nl.fingerprints(mj)
        comps.append(comp)
        cleans.append(c_clean)
    return np.stack(comps), np.stack(cleans)


def record_coefficients(P, tab, N, reps, rng):
    """Coefficients (reps, n_strings, k) of all Z strings from N shots at each grid point (N = 0: exact)."""
    if N == 0:
        return ((np.fft.fft(P @ tab.T, axis=0) / nl.K)[nl.OMEGAS].T)[None]
    counts = np.stack([rng.multinomial(N, P[ix], size=reps) for ix in range(nl.K)], 1) / N
    return (np.fft.fft(counts @ tab.T, axis=1) / nl.K)[:, nl.OMEGAS, :].transpose(0, 2, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", default="0-9")
    args = ap.parse_args()
    n = nl.N_QUBITS
    eta = (1 - nl.P_GRID)[None, :] ** np.arange(n + 1)[:, None]
    rows = []
    t0 = time.time()
    for fam in nl.FAMILIES:
        for seed in ls.parse_seeds(args.seeds):
            rng = np.random.default_rng(3000 + 1000 * nl.FAMILIES.index(fam) + seed)
            model = nl.load_model(args.results, fam, seed)
            comp, E, c_clean, states, after, mdiag = nl.fingerprints(model)
            reps, lab = nl.segments(comp)
            inject = [c if c > 0 else 1 for c in reps]
            tab = ls.z_eig_table(n, model["subs"])
            comp_S, c_S = string_fingerprints(model)
            for c in range(comp.shape[0]):            # every string has the segments of the trained readout
                for r in reps:
                    if lab[c] == lab[r]:
                        assert np.max(np.abs(comp_S[:, c] - comp_S[:, r])) < 1e-10
            mask = np.abs(c_S) >= THR                   # (n_strings, k)
            n_strings = int(mask.any(1).sum())
            F = [comp_S[:, r][mask] @ eta for r in reps]        # (entries, nP) per segment
            fez = nl.fez_distributions(model, [(0, None)] + [(c, p) for p in nl.P_TRUE for c in inject])
            i = 1
            for p in nl.P_TRUE:
                ip = int(np.argmin(np.abs(nl.P_GRID - p)))
                for s, cut in enumerate(inject):
                    P_ideal = nl.ideal_distributions(states, after, cut, p)
                    P_fez = fez[i]
                    i += 1
                    c_true = F[s][:, ip]
                    assert np.max(np.abs(record_coefficients(P_ideal, tab, 0, 1, rng)[0][mask] - c_true)) < 1e-12
                    d = np.concatenate([np.linalg.norm(F[t] - c_true[:, None], axis=0) for t in range(len(reps)) if t != s])
                    for N in nl.SHOTS + [0]:
                        for bg in ["ideal", "fez"]:
                            if bg == "ideal":
                                c_in = record_coefficients(P_ideal, tab, N, REPS, rng)[:, mask]
                                pred = [Fs[None] for Fs in F]
                            else:
                                c_bg = record_coefficients(fez[0], tab, N, REPS, rng)[:, mask]
                                c_in = record_coefficients(P_fez, tab, N, REPS, rng)[:, mask]
                                scale = (c_bg / c_S[mask][None])[:, :, None]
                                pred = [scale * Fs[None] for Fs in F]
                            res, ph = [], []
                            for Fp in pred:
                                r2 = np.sum(np.abs(c_in[:, :, None] - Fp) ** 2, axis=1)
                                j = r2.argmin(1)
                                res.append(r2[np.arange(len(j)), j])
                                ph.append(nl.P_GRID[j])
                            res, ph = np.stack(res, 1), np.stack(ph, 1)
                            guess = res.argmin(1)
                            rows.append({"family": fam, "background": bg, "p": p, "N": N, "seed": seed, "segment": s,
                                         "accuracy": float(np.mean(guess == s)),
                                         "p_err_median": float(np.median(np.abs(ph[:, s] - p))),
                                         "n_strings": n_strings, "n_entries": int(mask.sum()),
                                         "delta": float(d.min()),
                                         "bound": float(min(1.0, np.exp(-nl.K * N * d ** 2 / (4 * n_strings)).sum())) if bg == "ideal" and N > 0 else np.nan})
            print(f"{fam} seed {seed}: entries {int(mask.sum())}/{mask.size} ({time.time() - t0:.0f}s)", flush=True)
    out = Path(args.results) / "noise_location_record_n4.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
