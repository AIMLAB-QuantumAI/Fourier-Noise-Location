#!/usr/bin/env python
"""Response behind a scrambling layer (Sec. 5, Theorem 1 "Ensemble response behind a 2-design").

Trained single-encoding circuits (single_enc_D3, n = 4, 10 seeds). A layer V is inserted directly after E1,
the channel acts after V, and the trained tail R1 CZ1 ... R4 with the trained readout is the observable at the cut.
  A: V Haar-random on n qubits (200 draws per seed)
  B: V = k layers of Haar-random single-qubit unitaries followed by the CZ ring, k = 0..12 (300 draws per seed and k)
  C: V Haar-random and the tail replaced by a Haar-random unitary (30 draws per seed), observable scrambled as well
Channels: local depolarizing (p) and Z-dephasing (gamma); eta_Q = (1-p)^wt(Q) and (1-2 gamma)^{#XY sites}.
Per (setting, seed, k, omega, channel): ensemble ratio sum_d cN conj(c) / sum_d |c|^2, prediction eta_bar(O_c),
the parity-resolved predictions (odd/even Pauli-weight sectors of the observable; the CZ ring conserves weight parity,
so setting B can only reach a 2-design within each parity sector), and the mean/std over draws of |cN/c|.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import location_sweep as ls

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.diag([1.0, -1.0]).astype(complex)


def haar(d, rng):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def pauli_mats(n):
    """(4^n, 2^n, 2^n), index = base-4 digits with qubit 0 most significant (same order as pauli_coeffs)."""
    idx = np.arange(4 ** n)
    digits = (idx[:, None] // (4 ** (n - 1 - np.arange(n)))[None, :]) % 4
    one = [I2, X2, Y2, Z2]
    return np.array([ls.kron_all([one[d] for d in row]) for row in digits]), digits


def load_model(results, seed, n):
    d = np.load(Path(results) / f"model_single_enc_D3_n{n}_seed{seed}.npz")
    ops, _ = ls.circuit_ops("single_enc_D3", n)
    return {"theta": d["theta"], "w": d["w"], "bias": float(d["bias"]), "subs": ls.z_subsets(n), "ops": ops}


def tail_unitary(model, n):
    U = np.eye(2 ** n, dtype=complex)
    for op in model["ops"][1:]:  # everything after E1 is x-independent
        U = ls.op_unitary(op, 0.0, model["theta"], n) @ U
    return U


def random_layer(n, rng, cz):
    return cz @ ls.kron_all([haar(2, rng) for _ in range(n)])


def response(psi_grid, V, o, etas, P, K):
    """psi_grid: (K, 2^n) states after E1; returns c[omega] and cN[channel][omega] for omega = 0..K-1."""
    phi = psi_grid @ V.T  # (K, d): V psi for every x
    r = np.einsum("ka,qab,kb->kq", phi.conj(), P, phi).real  # (K, 4^n) Pauli coordinates r_Q(x)
    f = r @ o
    c = np.fft.fft(f) / K
    cN = {name: np.fft.fft(r @ (eta * o)) / K for name, eta in etas.items()}
    return c, cN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.025)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--draws_A", type=int, default=200)
    ap.add_argument("--draws_B", type=int, default=300)
    ap.add_argument("--draws_C", type=int, default=30)
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--max_omega", type=int, default=4)
    ap.add_argument("--entangler", default="ring", choices=["ring", "chain"],
                    help="two-qubit layer of the random layers in setting B: CZ ring (every vertex degree 2) or open CZ chain")
    ap.add_argument("--settings", default="ABC")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    n, K = args.n, args.K
    d = 2 ** n
    P, digits = pauli_mats(n)
    wt = (digits != 0).sum(axis=1)
    nxy = ((digits == 1) | (digits == 2)).sum(axis=1)
    etas = {"depolarizing": (1 - args.p) ** wt, "dephasing": (1 - 2 * args.gamma) ** nxy}
    params = {"depolarizing": args.p, "dephasing": args.gamma}
    nonid = wt > 0
    consts = {name: eta[nonid].sum() / (4 ** n - 1) for name, eta in etas.items()}  # fully scrambled values
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    e0 = np.array([1.0, 0.0], dtype=complex)
    psi_grid = np.array([ls.kron_all([ls.rx_np(x) @ e0.reshape(2, 1)] * n).ravel() for x in xs])  # (K, d)
    cz = ls.op_unitary(("cz",), 0.0, None, n)
    if args.entangler == "chain":  # open chain: drop the closing pair (n-1, 0)
        idx = np.arange(d)
        dd = np.ones(d)
        for q1, q2 in [(q, q + 1) for q in range(n - 1)]:
            b1 = (idx >> (n - 1 - q1)) & 1
            b2 = (idx >> (n - 1 - q2)) & 1
            dd *= np.where((b1 == 1) & (b2 == 1), -1.0, 1.0)
        cz = np.diag(dd).astype(complex)
    rng = np.random.default_rng(2026)
    rows = []
    t0 = time.time()

    def record(setting, seed, k, draws, o, Vs, Ts=None):
        """Accumulate over draws; Ts (optional) replaces the observable per draw."""
        sl = slice(1, args.max_omega + 1)
        numd = {name: [] for name in etas}
        dend, absr, cabs = [], {name: [] for name in etas}, []
        for i, V in enumerate(Vs):
            oi = o if Ts is None else Ts[i]
            c, cN = response(psi_grid, V, oi, etas, P, K)
            dend.append(np.abs(c[sl]) ** 2)
            cabs.append(np.abs(c[sl]))
            for name in etas:
                numd[name].append(cN[name][sl] * np.conj(c[sl]))
                absr[name].append(np.abs(cN[name][sl] / c[sl]))
        dend, cabs = np.array(dend), np.array(cabs)
        boot = rng.integers(0, len(Vs), size=(200, len(Vs))) if len(Vs) > 1 else None
        for name in etas:
            numa = np.array(numd[name])
            ens = np.real(numa.sum(axis=0) / dend.sum(axis=0))
            if boot is not None:
                ens_b = np.real(numa[boot].sum(axis=1) / dend[boot].sum(axis=1))
                se = ens_b.std(axis=0)
            else:
                se = np.zeros_like(ens)
            if Ts is None:
                pred = (etas[name][nonid] * o[nonid] ** 2).sum() / (o[nonid] ** 2).sum()
                pred_par = {par: (etas[name][sec] * o[sec] ** 2).sum() / (o[sec] ** 2).sum()
                            for par, sec in (("odd", wt % 2 == 1), ("even", (wt % 2 == 0) & nonid))}
            else:
                pred = consts[name]
                pred_par = {par: etas[name][sec].sum() / sec.sum()
                            for par, sec in (("odd", wt % 2 == 1), ("even", (wt % 2 == 0) & nonid))}
            ar = np.array(absr[name])
            for j, om in enumerate(range(1, args.max_omega + 1)):
                rows.append({
                    "setting": setting, "seed": seed, "k": k, "draws": draws, "omega": om,
                    "channel": name, "param": params[name], "pred": pred, "const_scrambled": consts[name],
                    "pred_parity": pred_par["odd" if om % 2 else "even"], "pred_odd": pred_par["odd"], "pred_even": pred_par["even"],
                    "ens_ratio": float(ens[j]), "ens_ratio_se": float(se[j]),
                    "absratio_mean": float(ar[:, j].mean()), "absratio_std": float(ar[:, j].std()),
                    "c_abs_mean": float(cabs[:, j].mean()), "c_abs_min": float(cabs[:, j].min()),
                })

    for seed in ls.parse_seeds(args.seeds):
        model = load_model(args.results, seed, n)
        M = ls.readout_matrix(model, n)
        T = tail_unitary(model, n)
        Oc = T.conj().T @ M @ T
        o = np.einsum("qab,ba->q", P, Oc).real / d
        # A: Haar layer, trained tail
        if "A" in args.settings:
            record("A", seed, -1, args.draws_A, o, [haar(d, rng) for _ in range(args.draws_A)])
        # B: k random layers of the circuit's own type
        for k in (range(0, args.kmax + 1) if "B" in args.settings else []):
            if k == 0:
                record("B", seed, 0, 1, o, [np.eye(d, dtype=complex)])
                continue
            Vs = []
            for _ in range(args.draws_B):
                V = np.eye(d, dtype=complex)
                for _ in range(k):
                    V = random_layer(n, rng, cz) @ V
                Vs.append(V)
            record("B", seed, k, args.draws_B, o, Vs)
        # C: Haar layer and Haar tail (observable scrambled as well)
        if "C" in args.settings:
            Vs, Ts = [], []
            for _ in range(args.draws_C):
                Vs.append(haar(d, rng))
                Th = haar(d, rng)
                Ts.append(np.einsum("qab,ba->q", P, Th.conj().T @ M @ Th).real / d)
            record("C", seed, -1, args.draws_C, o, Vs, Ts)
        print(f"seed {seed} done, {time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    out = Path(args.results) / f"two_design_n{n}{args.tag}.csv"
    df.to_csv(out, index=False)
    print("wrote", out)
    # summary
    for setting in [x for x in ["A", "C"] if x in args.settings]:
        s = df[df.setting == setting]
        err = (s.ens_ratio - s.pred).abs()
        print(f"setting {setting}: |ens_ratio - pred| max {err.max():.2e} mean {err.mean():.2e}; "
              f"per-draw |R| std mean {s.absratio_std.mean():.3f} max {s.absratio_std.max():.3f}")
    b = df[df.setting == "B"]
    for name in (etas if "B" in args.settings else {}):
        bb = b[b.channel == name]
        print(f"setting B, {name}: max |ens_ratio - pred| over seeds and omega by k:",
              " ".join(f"k{k}:{(bb[bb.k == k].ens_ratio - bb[bb.k == k].pred).abs().max():.3f}" for k in range(args.kmax + 1)))
        print(f"   spread of ens_ratio across omega (max-min, mean over seeds) by k:",
              " ".join(f"k{k}:{bb[bb.k == k].groupby('seed').ens_ratio.agg(lambda v: v.max() - v.min()).mean():.3f}" for k in range(args.kmax + 1)))


if __name__ == "__main__":
    main()
