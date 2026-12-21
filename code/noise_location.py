#!/usr/bin/env python
"""Locating a noise channel from the finite-shot spectrum (Sec. 6, "Locating Noise from the Spectrum").

A local depolarizing channel of unknown strength p acts at one cut of a trained circuit, directly after the layer that
opens a segment (E1 for the first segment, the CZ ring for the others). The cuts fall into segments between
entangling layers (lemma "Only entangling gates move the components"), and within a segment every cut has the same
fingerprint F^c_omega(p) = sum_w (1-p)^w c^c_{omega,w} (lemma "Pauli-diagonal channel at a cut"). From the spectrum
measured with N shots at each of K grid points we choose the segment and strength that minimize
sum_omega |c_hat_omega - F^c_omega(p)|^2 over omega = 1..4.

Backgrounds
  ideal : the rest of the circuit is noiseless; the measured coefficients are compared with F^c directly.
  fez   : the circuit runs under the ibm_fez median noise model of fakefez_sweep.py (Qiskit Aer, density matrix, readout
          confusion included). The prediction is corrected by the background spectrum measured without the inserted
          channel, c_hat^{bg}_omega / c_omega, each with its own shots.
Control (ideal background): the unsigned weight energy with the same classical input,
  c_omega * sqrt(sum_w (1-p)^{2w} E^c_{omega,w} / sum_w E^c_{omega,w}), E^c_{omega,w} = sum_{|S|=w} |c^c_{omega,S}|^2.

Outputs results/noise_location_n4.csv (accuracy and strength error per family, background, method, p, N, seed and
true segment) and results/noise_location_topmode_n4.csv (exact top-mode responses under the fez background).

Usage: python noise_location.py --results results
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import location_sweep as ls

N_QUBITS, K, OMEGAS = 4, 16, [1, 2, 3, 4]
FAMILIES = ["single_enc_D3", "two_layer"]
P_TRUE = [0.05, 0.2]
SHOTS = [int(round(10 ** e)) for e in np.arange(2.0, 6.01, 0.5)]
P_GRID = np.linspace(0.0, 0.6, 1201)
REPS = 200


def load_model(results, circuit, seed, n=N_QUBITS):
    d = np.load(Path(results) / f"model_{circuit}_n{n}_seed{seed}.npz")
    ops, _ = ls.circuit_ops(circuit, n)
    return {"theta": d["theta"], "w": d["w"], "bias": float(d["bias"]), "subs": ls.z_subsets(n), "ops": ops}


def fingerprints(model, n=N_QUBITS):
    """Weight-resolved components comp[cut, k, w] and energies E[cut, k, w] for omega = OMEGAS[k], the clean
    coefficients, and the states and unitaries needed to sample the noisy output with a channel at any cut."""
    ops, theta = model["ops"], model["theta"]
    M = ls.readout_matrix(model, n)
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    wts = ls.pauli_weights(n)
    nc, dim = len(ops) + 1, 2 ** n
    rho0 = np.zeros((dim, dim), complex)
    rho0[0, 0] = 1
    G = np.zeros((nc, K, 4 ** n), complex)
    states = np.zeros((nc, K, dim, dim), complex)
    after = np.zeros((nc, K, dim, dim), complex)
    f = np.zeros(K)
    for ix, x in enumerate(xs):
        Us = [ls.op_unitary(op, x, theta, n) for op in ops]
        rhos = [rho0]
        for U in Us:
            rhos.append(U @ rhos[-1] @ U.conj().T)
        Os, Ua = [None] * nc, [None] * nc
        Os[-1], Ua[-1] = M, np.eye(dim)
        for c in range(nc - 2, -1, -1):
            Os[c] = Us[c].conj().T @ Os[c + 1] @ Us[c]
            Ua[c] = Ua[c + 1] @ Us[c]
        for c in range(nc):
            G[c, ix] = ls.pauli_coeffs(Os[c], n) * (dim * ls.pauli_coeffs(rhos[c], n))
            states[c, ix], after[c, ix] = rhos[c], Ua[c]
        f[ix] = np.real(np.trace(M @ rhos[-1]))
    Gh = np.fft.fft(G, axis=1) / K
    # support-resolved components c_{omega,S} (Definition 1), then grouped by weight
    idx = np.arange(4 ** n)
    digits = (idx[:, None] // (4 ** (n - 1 - np.arange(n)))[None, :]) % 4
    supp = ((digits != 0) * (2 ** (n - 1 - np.arange(n)))[None, :]).sum(axis=1)
    supp_w = np.array([bin(s).count("1") for s in range(2 ** n)])
    C = np.stack([Gh[:, OMEGAS][:, :, supp == s].sum(-1) for s in range(2 ** n)], -1)        # (cut, k, S)
    comp = np.stack([C[:, :, supp_w == w].sum(-1) for w in range(n + 1)], -1)
    E = np.stack([(np.abs(C[:, :, supp_w == w]) ** 2).sum(-1) for w in range(n + 1)], -1)
    assert np.allclose(comp, np.stack([np.stack([Gh[:, om, wts == w].sum(-1) for w in range(n + 1)], -1)
                                       for om in OMEGAS], 1), atol=1e-14)
    c_clean = (np.fft.fft(f) / K)[OMEGAS]
    return comp, E, c_clean, states, after, np.real(np.diag(M))


def segments(comp, tol=1e-10):
    """Group cuts with identical components (they form the segments); returns one representative cut per segment and the labels."""
    reps, lab = [], []
    for c in range(comp.shape[0]):
        for i, r in enumerate(reps):
            if np.max(np.abs(comp[c] - comp[r])) < tol:
                lab.append(i)
                break
        else:
            reps.append(c)
            lab.append(len(reps) - 1)
    return reps, lab


def ideal_distributions(states, after, cut, p, n=N_QUBITS):
    out = []
    for ix in range(K):
        rho = ls.local_depolarize(states[cut, ix], p, n)
        U = after[cut, ix]
        out.append(np.clip(np.real(np.diag(U @ rho @ U.conj().T)), 0, None))
    P = np.array(out)
    return P / P.sum(1, keepdims=True)


def fez_distributions(model, cuts_and_p, n=N_QUBITS):
    """Outcome distributions under the ibm_fez median model; cuts_and_p = [(cut, p or None), ...]."""
    import fakefez_sweep as fz
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import depolarizing_error
    from qiskit_ibm_runtime.fake_provider import FakeFez
    cal = fz.median_calibration(FakeFez())
    conf = fz.readout_confusion(n, cal["p_meas1_prep0"], cal["p_meas0_prep1"])
    sims = {}
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    out = []
    for cut, p in cuts_and_p:
        if p not in sims:
            nm = fz.native_noise_model(cal)
            if p is not None:
                nm.add_all_qubit_quantum_error(depolarizing_error(p, 1), "id")
            sims[p] = AerSimulator(method="density_matrix", noise_model=nm)
        rows = []
        for x in xs:
            qc = fz.build_circuit(float(x), model["theta"], model["ops"], n, cut, p is not None)
            tqc = transpile(qc, basis_gates=["rz", "sx", "x", "cz", "id"], optimization_level=0)
            tqc.save_density_matrix()
            rho = np.asarray(sims[p].run(tqc).result().data(0)["density_matrix"])
            d = np.real(np.diag(rho)).reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
            d = np.clip(conf @ d, 0, None)
            rows.append(d / d.sum())
        out.append(np.array(rows))
    return out


def sample_coefficients(P, mdiag, N, reps, rng):
    """Fourier coefficients (omega in OMEGAS) of the readout estimator from N shots at each grid point."""
    f = np.empty((reps, K))
    for ix in range(K):
        f[:, ix] = rng.multinomial(N, P[ix], size=reps) @ mdiag / N
    return (np.fft.fft(f, axis=1) / K)[:, OMEGAS]


def exact_coefficients(P, mdiag):
    return (np.fft.fft(P @ mdiag) / K)[OMEGAS]


def fit(c_hat, F):
    """c_hat (reps, k); F (k, nP) or (reps, k, nP). Least-squares residual and strength per replicate."""
    res = np.sum(np.abs(c_hat[:, :, None] - (F[None] if F.ndim == 2 else F)) ** 2, axis=1)
    j = res.argmin(1)
    return res[np.arange(len(j)), j], P_GRID[j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", default="0-9")
    args = ap.parse_args()
    n = N_QUBITS
    eta_pows = (1 - P_GRID)[None, :] ** np.arange(n + 1)[:, None]            # (w, nP)
    rows, top = [], []
    t0 = time.time()
    for fam in FAMILIES:
        for seed in ls.parse_seeds(args.seeds):
            rng = np.random.default_rng(1000 * FAMILIES.index(fam) + seed)
            model = load_model(args.results, fam, seed)
            comp, E, c_clean, states, after, mdiag = fingerprints(model)
            assert np.max(np.abs(comp.sum(-1) - c_clean[None])) < 1e-12
            reps, lab = segments(comp)
            # the channel is inserted directly after the layer that opens each segment (E1 for the first segment)
            inject = [c if c > 0 else 1 for c in reps]
            assert all(lab[i] == s for s, i in enumerate(inject))
            F_signed = [comp[c] @ eta_pows for c in reps]                     # (k, nP) per segment
            F_energy = [c_clean[:, None] * np.sqrt((E[c] @ (eta_pows ** 2)) / E[c].sum(1, keepdims=True)) for c in reps]
            fez = fez_distributions(model, [(0, None)] + [(c, p) for p in P_TRUE for c in inject])
            P_fez_bg, P_fez = fez[0], {}
            i = 1
            for p in P_TRUE:
                for s in range(len(reps)):
                    P_fez[(p, s)] = fez[i]
                    i += 1
            # exact top-mode responses relative to the fez background (no shots)
            c_bg = exact_coefficients(P_fez_bg, mdiag)
            for p in P_TRUE:
                for s in range(len(reps)):
                    c_in = exact_coefficients(P_fez[(p, s)], mdiag)
                    top.append({"family": fam, "seed": seed, "p": p, "segment": s,
                                **{f"R{om}": abs(c_in[k]) / abs(c_bg[k]) for k, om in enumerate(OMEGAS)},
                                **{f"R{om}_ideal": abs(F_signed[s][k, np.argmin(abs(P_GRID - p))]) / abs(c_clean[k])
                                   for k, om in enumerate(OMEGAS)}})
            for p in P_TRUE:
                for s_true, cut in enumerate(inject):
                    P_ideal = ideal_distributions(states, after, cut, p)
                    for N in SHOTS + [0]:
                        # ideal background: signed fingerprints and the unsigned-energy control
                        c_hat = exact_coefficients(P_ideal, mdiag)[None] if N == 0 else sample_coefficients(P_ideal, mdiag, N, REPS, rng)
                        for method, Fs in [("signed", F_signed), ("energy", F_energy)]:
                            fits = [fit(c_hat, F) for F in Fs]
                            res = np.stack([f[0] for f in fits], 1)
                            ph = np.stack([f[1] for f in fits], 1)
                            guess = res.argmin(1)
                            rows.append({"family": fam, "n_segments": len(reps), "background": "ideal", "method": method,
                                         "p": p, "N": N, "seed": seed, "segment": s_true,
                                         "accuracy": float(np.mean(guess == s_true)),
                                         "p_err_median": float(np.median(np.abs(ph[:, s_true] - p))),
                                         "p_bias_median": float(np.median(ph[:, s_true] - p)),
                                         **{f"guess{g}": int(np.sum(guess == g)) for g in range(len(reps))}})
                        # fez background: signed fingerprints corrected by the measured background spectrum
                        if N == 0:
                            c_bg_hat = exact_coefficients(P_fez_bg, mdiag)[None]
                            c_in_hat = exact_coefficients(P_fez[(p, s_true)], mdiag)[None]
                        else:
                            c_bg_hat = sample_coefficients(P_fez_bg, mdiag, N, REPS, rng)
                            c_in_hat = sample_coefficients(P_fez[(p, s_true)], mdiag, N, REPS, rng)
                        scale = (c_bg_hat / c_clean[None])[:, :, None]
                        fits = [fit(c_in_hat, scale * F[None]) for F in F_signed]
                        res = np.stack([f[0] for f in fits], 1)
                        ph = np.stack([f[1] for f in fits], 1)
                        guess = res.argmin(1)
                        rows.append({"family": fam, "n_segments": len(reps), "background": "fez", "method": "signed",
                                     "p": p, "N": N, "seed": seed, "segment": s_true,
                                     "accuracy": float(np.mean(guess == s_true)),
                                     "p_err_median": float(np.median(np.abs(ph[:, s_true] - p))),
                                     "p_bias_median": float(np.median(ph[:, s_true] - p)),
                                     **{f"guess{g}": int(np.sum(guess == g)) for g in range(len(reps))}})
            print(f"{fam} seed {seed}: segments {lab} ({time.time() - t0:.0f}s)", flush=True)
    out = Path(args.results)
    pd.DataFrame(rows).to_csv(out / "noise_location_n4.csv", index=False)
    pd.DataFrame(top).to_csv(out / "noise_location_topmode_n4.csv", index=False)
    print("wrote", out / "noise_location_n4.csv", out / "noise_location_topmode_n4.csv")


if __name__ == "__main__":
    main()
