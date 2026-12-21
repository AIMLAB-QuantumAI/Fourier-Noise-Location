#!/usr/bin/env python
"""
Noise-location sweep of Sec. 5 (Fig. 2).

For each trained circuit, insert a single local depolarizing layer at every cut
of the gate sequence and record

  * R_omega(cut)      observed response  |c^N_omega| / |c_omega|, channel applied
                      explicitly to the density matrix at the cut,
  * R_pred(cut)       prediction from the cut-response lemma, sum_w (1-p)^w c_{omega,w}^cut,
  * E_{omega,w}(cut)  location-resolved weight energy sum_{wt Q = w} |g_Q(omega)|^2,
  * wbar_omega(cut)   energy-weighted mean Pauli weight at the cut.

Circuits
  single_enc_D3 : E(x) -> [rot, CZ ring] x 3 -> rot -> readout   (one encoding layer)
  two_layer     : [E(x), rot, CZ ring] x 2 -> readout            (two-layer ansatz)

Training follows ~/qmi/experiment2_to5.py (R_X(x) encoding, Rz-Ry-Rz rotations,
CZ ring, trainable Z-string readout, Adam, 4000 steps, 128 training points).

Usage
  python location_sweep.py --n_qubits 4 --circuit two_layer --seeds 0-9 --out results
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DTYPE = torch.float64
CDTYPE = torch.complex128

# ----------------------------------------------------------------------------
# target
# ----------------------------------------------------------------------------
TARGET_COEFFS = {1: 0.25, 2: 0.20, 3: 0.15, 4: 0.10}


def target_np(x):
    return sum(a * np.cos(k * x) for k, a in TARGET_COEFFS.items())


def target_torch(x):
    return sum(a * torch.cos(k * x) for k, a in TARGET_COEFFS.items())


# ----------------------------------------------------------------------------
# torch statevector simulator (training)
# ----------------------------------------------------------------------------
def rx(theta):
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    return torch.stack([torch.stack([c, -1j * s], -1), torch.stack([-1j * s, c], -1)], -2)


def ry(theta):
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rz(theta):
    t = theta.to(CDTYPE)
    e0, e1 = torch.exp(-0.5j * t), torch.exp(0.5j * t)
    z = torch.zeros_like(e0)
    return torch.stack([torch.stack([e0, z], -1), torch.stack([z, e1], -1)], -2)


def apply_1q(state, gate, q, n):
    b = state.shape[0]
    t = state.reshape(b, *([2] * n))
    t = torch.movedim(t, q + 1, -1).reshape(b, -1, 2)
    if gate.ndim == 2:
        t = torch.einsum("ij,bkj->bki", gate, t)
    else:
        t = torch.einsum("bij,bkj->bki", gate, t)
    t = t.reshape(b, *([2] * (n - 1)), 2)
    t = torch.movedim(t, -1, q + 1)
    return t.reshape(b, 2 ** n)


def cz_diag(n, q1, q2):
    idx = torch.arange(2 ** n)
    b1 = (idx >> (n - 1 - q1)) & 1
    b2 = (idx >> (n - 1 - q2)) & 1
    return torch.where((b1 == 1) & (b2 == 1), -1.0, 1.0).to(CDTYPE)


def ring_pairs(n):
    return [(i, (i + 1) % n) for i in range(n)]


def circuit_ops(circuit, n):
    """Return the op list. Each op is ('enc',), ('rot', k) or ('cz',)."""
    if circuit == "two_layer":
        ops = []
        for layer in range(2):
            ops += [("enc",), ("rot", layer), ("cz",)]
        n_rot = 2
    elif circuit == "single_enc_D3":
        ops = [("enc",)]
        for k in range(3):
            ops += [("rot", k), ("cz",)]
        ops += [("rot", 3)]
        n_rot = 4
    else:
        raise ValueError(circuit)
    return ops, n_rot


def cut_labels(ops):
    labels = ["in"]
    counters = {"enc": 0, "rot": 0, "cz": 0}
    for op in ops:
        counters[op[0]] += 1
        labels.append({"enc": "E", "rot": "R", "cz": "CZ"}[op[0]] + str(counters[op[0]]))
    labels[-1] = labels[-1] + " (out)"
    return labels


def run_state(x, theta, ops, n):
    b = x.shape[0]
    state = torch.zeros(b, 2 ** n, dtype=CDTYPE)
    state[:, 0] = 1.0
    cz = {pair: cz_diag(n, *pair) for pair in ring_pairs(n)}
    for op in ops:
        if op[0] == "enc":
            g = rx(x)
            for q in range(n):
                state = apply_1q(state, g, q, n)
        elif op[0] == "rot":
            k = op[1]
            for q in range(n):
                state = apply_1q(state, rz(theta[k, q, 0]), q, n)
                state = apply_1q(state, ry(theta[k, q, 1]), q, n)
                state = apply_1q(state, rz(theta[k, q, 2]), q, n)
        elif op[0] == "cz":
            for pair in ring_pairs(n):
                state = state * cz[pair]
    return state


def z_subsets(n):
    subs = []
    for r in range(1, n + 1):
        subs += list(itertools.combinations(range(n), r))
    return subs


def z_eig_table(n, subs):
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1  # (2^n, n)
    tab = np.ones((len(subs), 2 ** n))
    for i, s in enumerate(subs):
        for q in s:
            tab[i] *= 1 - 2 * bits[:, q]
    return tab  # (n_sub, 2^n)


def train(circuit, n, seed, steps, lr=1e-2, n_train=128, log_every=500):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ops, n_rot = circuit_ops(circuit, n)
    subs = z_subsets(n)
    tab = torch.tensor(z_eig_table(n, subs), dtype=DTYPE)
    x = torch.tensor(np.linspace(0, 2 * np.pi, n_train, endpoint=False), dtype=DTYPE)
    y = target_torch(x)
    theta = torch.nn.Parameter(0.2 * torch.randn(n_rot, n, 3, dtype=DTYPE))
    w = torch.nn.Parameter(0.01 * torch.randn(len(subs), dtype=DTYPE))
    bias = torch.nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
    opt = torch.optim.Adam([theta, w, bias], lr=lr)
    t0 = time.time()
    for step in range(steps + 1):
        opt.zero_grad()
        st = run_state(x, theta, ops, n)
        probs = (st.conj() * st).real
        pred = bias + probs @ tab.T @ w
        mse = torch.mean((pred - y) ** 2)
        loss = mse + 1e-5 * torch.sum(w ** 2)
        loss.backward()
        opt.step()
        if step % log_every == 0:
            print(f"  [{circuit} n={n} seed={seed}] step {step:5d} mse {mse.item():.3e} ({time.time()-t0:.0f}s)", flush=True)
    return {
        "theta": theta.detach().numpy(),
        "w": w.detach().numpy(),
        "bias": float(bias.detach()),
        "subs": subs,
        "ops": ops,
        "final_mse": float(mse.detach()),
    }


# ----------------------------------------------------------------------------
# numpy density-matrix analysis
# ----------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = [I2, X2, Y2, Z2]
# map[k, 2r+c] = P_k[c, r] / 2  so that coefficient = sum_{r,c} A[r,c] P_k[c,r] / 2
PMAP = np.array([[PAULIS[k][c, r] / 2 for r in range(2) for c in range(2)] for k in range(4)])


def pauli_coeffs(A, n):
    """Coefficients o_Q with A = sum_Q o_Q Q. Returns shape (4^n,), index = base-4 digits (qubit 0 most significant)."""
    T = A.reshape([2] * (2 * n))
    perm = []
    for j in range(n):
        perm += [j, n + j]
    T = T.transpose(perm).reshape([4] * n)
    for j in range(n):
        T = np.tensordot(PMAP, T, axes=([1], [j]))
        T = np.moveaxis(T, 0, j)
    return T.reshape(-1)


def pauli_weights(n):
    idx = np.arange(4 ** n)
    digits = (idx[:, None] // (4 ** (n - 1 - np.arange(n)))[None, :]) % 4
    return (digits != 0).sum(axis=1)


def rx_np(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def ry_np(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz_np(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def kron_all(mats):
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def op_unitary(op, x, theta, n):
    if op[0] == "enc":
        return kron_all([rx_np(x)] * n)
    if op[0] == "rot":
        k = op[1]
        return kron_all([rz_np(theta[k, q, 2]) @ ry_np(theta[k, q, 1]) @ rz_np(theta[k, q, 0]) for q in range(n)])
    if op[0] == "cz":
        idx = np.arange(2 ** n)
        d = np.ones(2 ** n)
        for q1, q2 in ring_pairs(n):
            b1 = (idx >> (n - 1 - q1)) & 1
            b2 = (idx >> (n - 1 - q2)) & 1
            d *= np.where((b1 == 1) & (b2 == 1), -1.0, 1.0)
        return np.diag(d).astype(complex)
    raise ValueError(op)


def readout_matrix(model, n):
    subs, w, bias = model["subs"], model["w"], model["bias"]
    tab = z_eig_table(n, subs)  # (n_sub, 2^n)
    diag = bias + w @ tab
    return np.diag(diag).astype(complex)


def local_depolarize(rho, p, n):
    """Apply D_p = (1-p) rho + p (I/2 x Tr_j rho) on every qubit j."""
    out = rho.copy()
    for j in range(n):
        T = out.reshape([2] * (2 * n))
        tr = np.trace(T, axis1=j, axis2=n + j)  # partial trace over qubit j
        # re-insert identity/2 on qubit j
        tr = tr.reshape([2] * (2 * (n - 1)))
        rep = np.tensordot(np.eye(2) / 2, tr, axes=0)  # axes (r_j, c_j, rest...)
        # rep axes: 0=r_j, 1=c_j, then r_others (n-1), c_others (n-1)
        rest_r = list(range(2, 2 + (n - 1)))
        rest_c = list(range(2 + (n - 1), 2 + 2 * (n - 1)))
        order_r = rest_r[:j] + [0] + rest_r[j:]
        order_c = rest_c[:j] + [1] + rest_c[j:]
        rep = rep.transpose(order_r + order_c)
        out = (1 - p) * out + p * rep.reshape(2 ** n, 2 ** n)
    return out


def analyze(model, n, p_list, K=64, max_omega=4):
    ops = model["ops"]
    theta = model["theta"]
    M = readout_matrix(model, n)
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    wts = pauli_weights(n)
    n_cuts = len(ops) + 1
    labels = cut_labels(ops)
    dim = 2 ** n
    rho0 = np.zeros((dim, dim), dtype=complex)
    rho0[0, 0] = 1.0

    # G[cut, x, Q] = o_Q^c(x) r_Q^c(x);  f_noisy[p][cut, x]
    G = np.zeros((n_cuts, K, 4 ** n), dtype=complex)
    f_clean = np.zeros((n_cuts, K))
    f_noisy = {p: np.zeros((n_cuts, K)) for p in p_list}
    for ix, x in enumerate(xs):
        Us = [op_unitary(op, x, theta, n) for op in ops]
        # states at every cut
        rhos = [rho0]
        for U in Us:
            rhos.append(U @ rhos[-1] @ U.conj().T)
        # Heisenberg observables at every cut (backwards)
        Os = [None] * n_cuts
        Os[-1] = M
        for c in range(n_cuts - 2, -1, -1):
            U = Us[c]
            Os[c] = U.conj().T @ Os[c + 1] @ U
        for c in range(n_cuts):
            r = (2 ** n) * pauli_coeffs(rhos[c], n)
            o = pauli_coeffs(Os[c], n)
            G[c, ix] = o * r
            f_clean[c, ix] = np.real(np.trace(Os[c] @ rhos[c]))
            for p in p_list:
                f_noisy[p][c, ix] = np.real(np.trace(Os[c] @ local_depolarize(rhos[c], p, n)))

    # Fourier coefficients (complex, e^{i omega x} convention): c_omega = (1/K) sum f e^{-i omega x}
    Ghat = np.fft.fft(G, axis=1) / K  # (cut, omega index, Q)
    c_clean = np.fft.fft(f_clean, axis=1) / K
    # support-resolved components c_{omega,S} = sum_{supp Q = S} g_Q(omega); invariant under product unitaries
    idx = np.arange(4 ** n)
    digits = (idx[:, None] // (4 ** (n - 1 - np.arange(n)))[None, :]) % 4
    supp = ((digits != 0) * (2 ** (n - 1 - np.arange(n)))[None, :]).sum(axis=1)  # bitmask of non-identity sites
    supp_w = np.array([bin(s).count("1") for s in range(2 ** n)])
    C = np.zeros((n_cuts, K, 2 ** n), dtype=complex)
    for s in range(2 ** n):
        C[:, :, s] = Ghat[:, :, supp == s].sum(axis=2)
    rows = []
    for c in range(n_cuts):
        for omega in range(0, max_omega + 1):
            comp = np.array([C[c, omega, supp_w == w].sum() for w in range(n + 1)])  # c_{omega,w}
            energy = np.array([np.sum(np.abs(C[c, omega, supp_w == w]) ** 2) for w in range(n + 1)])
            c_om = comp.sum()
            row = {
                "cut": c,
                "cut_label": labels[c],
                "omega": omega,
                "c_clean_abs": abs(c_clean[c, omega]),
                "c_sum_abs": abs(c_om),
                "identity_err": abs(c_om - c_clean[c, omega]),
                "wbar": float((np.arange(n + 1) * energy).sum() / energy.sum()) if energy.sum() > 0 else np.nan,
                "min_weight_nonzero": int(np.min(np.where(np.abs(comp) > 1e-10 * max(1e-300, abs(c_om)) + 1e-14)[0])) if np.any(np.abs(comp) > 1e-12) else -1,
            }
            for w in range(n + 1):
                row[f"E_w{w}"] = energy[w]
                row[f"comp_w{w}_abs"] = abs(comp[w])
            for p in p_list:
                pred = np.sum((1 - p) ** np.arange(n + 1) * comp)
                obs = np.fft.fft(f_noisy[p][c]) [omega] / K
                row[f"R_pred_p{p}"] = abs(pred) / abs(c_om) if abs(c_om) > 0 else np.nan
                row[f"R_obs_p{p}"] = abs(obs) / abs(c_clean[c, omega]) if abs(c_clean[c, omega]) > 0 else np.nan
                row[f"abs_err_p{p}"] = abs(pred - obs)
            rows.append(row)
    return pd.DataFrame(rows)


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_qubits", type=int, default=4)
    ap.add_argument("--circuit", default="two_layer")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--p", default="0.01,0.02,0.05")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(4)
    p_list = [float(v) for v in args.p.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.circuit}_n{args.n_qubits}"
    all_rows = []
    summary = []
    for seed in parse_seeds(args.seeds):
        model = train(args.circuit, args.n_qubits, seed, args.steps)
        np.savez(out / f"model_{tag}_seed{seed}.npz", theta=model["theta"], w=model["w"], bias=model["bias"])
        df = analyze(model, args.n_qubits, p_list, K=args.K)
        df.insert(0, "seed", seed)
        df.insert(0, "circuit", args.circuit)
        df.insert(0, "n_qubits", args.n_qubits)
        all_rows.append(df)
        summary.append({"seed": seed, "final_mse": model["final_mse"],
                        "max_identity_err": float(df["identity_err"].max()),
                        "max_pred_obs_err": float(max(df[f"abs_err_p{p}"].max() for p in p_list))})
        print(f"seed {seed}: mse {model['final_mse']:.3e}, identity err {summary[-1]['max_identity_err']:.2e}, pred-obs err {summary[-1]['max_pred_obs_err']:.2e}", flush=True)
        pd.concat(all_rows).to_csv(out / f"sweep_{tag}.csv", index=False)
        pd.DataFrame(summary).to_csv(out / f"summary_{tag}.csv", index=False)
    print("done", tag)


if __name__ == "__main__":
    main()
