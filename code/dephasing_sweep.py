#!/usr/bin/env python
"""Z-dephasing location sweep on the trained models of Sec. 5 (Fig. 2).

Dephasing is not invariant under single-qubit rotations, so the cut-response lemma must be applied at the
string level: eta_Q = (1 - 2 gamma)^{#X + #Y sites of Q}. We record for every cut and omega
  R_obs, R_pred (string-level cut-response lemma), the transverse-weight energies E_perp_k = sum_{#XY = k} |G_Q(omega)|^2
  and the mean transverse weight wperp = sum_k k E_perp_k / sum_k E_perp_k.
Usage: python dephasing_sweep.py --n_qubits 4 --circuit single_enc_D3 --seeds 0-9 --gamma 0.025
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from location_sweep import (circuit_ops, cut_labels, z_subsets, readout_matrix, op_unitary, pauli_coeffs, kron_all,
                            parse_seeds)

Z2 = np.array([[1, 0], [0, -1]], dtype=complex)


def local_dephase(rho, gamma, n):
    out = rho.copy()
    for j in range(n):
        T = out.reshape([2] * (2 * n))
        # Z_j rho Z_j flips the sign of entries with r_j != c_j
        sign = np.ones((2, 2)); sign[0, 1] = sign[1, 0] = -1
        shape = [1] * (2 * n); shape[j] = 2; shape[n + j] = 2
        T = (1 - gamma) * T + gamma * T * sign.reshape(shape)
        out = T.reshape(2 ** n, 2 ** n)
    return out


def load_model(results, circuit, n, seed):
    d = np.load(Path(results) / f"model_{circuit}_n{n}_seed{seed}.npz")
    ops, _ = circuit_ops(circuit, n)
    return {"theta": d["theta"], "w": d["w"], "bias": float(d["bias"]), "subs": z_subsets(n), "ops": ops}


def analyze(model, n, gamma_list, K=64, max_omega=4):
    ops, theta = model["ops"], model["theta"]
    M = readout_matrix(model, n)
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    n_cuts = len(ops) + 1
    labels = cut_labels(ops)
    dim = 2 ** n
    rho0 = np.zeros((dim, dim), dtype=complex); rho0[0, 0] = 1.0
    G = np.zeros((n_cuts, K, 4 ** n), dtype=complex)
    f_clean = np.zeros((n_cuts, K))
    f_noisy = {g: np.zeros((n_cuts, K)) for g in gamma_list}
    for ix, x in enumerate(xs):
        Us = [op_unitary(op, x, theta, n) for op in ops]
        rhos = [rho0]
        for U in Us:
            rhos.append(U @ rhos[-1] @ U.conj().T)
        Os = [None] * n_cuts
        Os[-1] = M
        for c in range(n_cuts - 2, -1, -1):
            Os[c] = Us[c].conj().T @ Os[c + 1] @ Us[c]
        for c in range(n_cuts):
            G[c, ix] = pauli_coeffs(Os[c], n) * (dim * pauli_coeffs(rhos[c], n))
            f_clean[c, ix] = np.real(np.trace(Os[c] @ rhos[c]))
            for g in gamma_list:
                f_noisy[g][c, ix] = np.real(np.trace(Os[c] @ local_dephase(rhos[c], g, n)))
    Ghat = np.fft.fft(G, axis=1) / K
    c_clean = np.fft.fft(f_clean, axis=1) / K
    idx = np.arange(4 ** n)
    digits = (idx[:, None] // (4 ** (n - 1 - np.arange(n)))[None, :]) % 4
    n_xy = ((digits == 1) | (digits == 2)).sum(axis=1)
    rows = []
    for c in range(n_cuts):
        for omega in range(0, max_omega + 1):
            gq = Ghat[c, omega]
            cc = c_clean[c, omega]
            en = np.abs(gq) ** 2
            e_perp = np.array([en[n_xy == k].sum() for k in range(n + 1)])
            comp = np.array([gq[n_xy == k].sum() for k in range(n + 1)])
            row = {"cut": c, "cut_label": labels[c], "omega": omega, "c_clean_abs": abs(cc),
                   "identity_err": abs(gq.sum() - cc),
                   "wperp": float((np.arange(n + 1) * e_perp).sum() / e_perp.sum()) if e_perp.sum() > 0 else np.nan}
            for k in range(n + 1):
                row[f"Eperp_{k}"] = e_perp[k]
                row[f"comp_perp{k}_abs"] = abs(comp[k])
            for g in gamma_list:
                pred = np.sum((1 - 2 * g) ** np.arange(n + 1) * comp)
                obs = np.fft.fft(f_noisy[g][c])[omega] / K
                row[f"R_pred_g{g}"] = abs(pred) / abs(cc) if abs(cc) > 0 else np.nan
                row[f"R_obs_g{g}"] = abs(obs) / abs(cc) if abs(cc) > 0 else np.nan
                row[f"abs_err_g{g}"] = abs(pred - obs)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_qubits", type=int, default=4)
    ap.add_argument("--circuit", default="single_enc_D3")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--gamma", default="0.025")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    gamma_list = [float(v) for v in args.gamma.split(",")]
    tag = f"{args.circuit}_n{args.n_qubits}"
    rows = []
    for seed in parse_seeds(args.seeds):
        model = load_model(args.results, args.circuit, args.n_qubits, seed)
        df = analyze(model, args.n_qubits, gamma_list, K=args.K)
        df.insert(0, "seed", seed); df.insert(0, "circuit", args.circuit); df.insert(0, "n_qubits", args.n_qubits)
        rows.append(df)
        print(f"seed {seed}: identity {df.identity_err.max():.1e} pred-obs {max(df[f'abs_err_g{g}'].max() for g in gamma_list):.1e}", flush=True)
        pd.concat(rows).to_csv(Path(args.results) / f"dephasing_{tag}.csv", index=False)
    print("done dephasing", tag)


if __name__ == "__main__":
    main()
