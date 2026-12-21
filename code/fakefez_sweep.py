#!/usr/bin/env python
"""Noise-location sweep under a hardware-calibrated noise model (Sec. 5, fake-backend noise).

The trained single-encoding circuits (n = 4, 10 seeds) are simulated with Qiskit Aer (density matrix) under a native
noise model built from the median calibration of the ibm_fez fake backend: depolarizing + thermal relaxation on sx/x,
depolarizing + thermal relaxation on cz, and the readout confusion matrix applied to the final diagonal. A controlled
channel (local depolarizing p or Z-dephasing gamma) is inserted at one cut at a time through labelled identity gates.
R_hw = |c^{native+inserted}_omega| / |c^{native}_omega| is compared with the ideal prediction of the sweep CSVs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import DensityMatrix
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, depolarizing_error, pauli_error, thermal_relaxation_error)
from qiskit_ibm_runtime.fake_provider import FakeFez

import location_sweep as ls


def median_calibration(backend):
    t = backend.target
    def errs(name):
        return np.array([v.error for v in t[name].values() if v is not None and v.error is not None])
    def durs(name):
        return np.array([v.duration for v in t[name].values() if v is not None and v.duration is not None])
    qp = t.qubit_properties
    T1 = np.median([q.t1 for q in qp if q.t1 is not None])
    T2 = np.median([q.t2 for q in qp if q.t2 is not None])
    cal = {
        "e_sx": float(np.median(errs("sx"))), "e_x": float(np.median(errs("x"))), "e_cz": float(np.median(errs("cz"))),
        "t_sx": float(np.median(durs("sx"))), "t_cz": float(np.median(durs("cz"))),
        "T1": float(T1), "T2": float(min(T2, 2 * T1)),
        "e_meas": float(np.median(errs("measure"))),
    }
    # readout asymmetry if available
    p01, p10 = [], []
    for q in range(backend.num_qubits):
        props = backend.properties()
        try:
            p01.append(props.qubit_property(q)["prob_meas1_prep0"][0])
            p10.append(props.qubit_property(q)["prob_meas0_prep1"][0])
        except Exception:
            pass
    cal["p_meas1_prep0"] = float(np.median(p01)) if p01 else cal["e_meas"]
    cal["p_meas0_prep1"] = float(np.median(p10)) if p10 else cal["e_meas"]
    return cal


def native_noise_model(cal):
    """Median-calibration model: thermal relaxation during each gate plus a depolarizing part chosen so that the
    average gate infidelity equals the calibrated error (1q: r = lambda/2, 2q: r = 3 lambda/4)."""
    from qiskit.quantum_info import average_gate_fidelity
    nm = NoiseModel(basis_gates=["rz", "sx", "x", "cz", "id"])
    th1 = thermal_relaxation_error(cal["T1"], cal["T2"], cal["t_sx"])
    r_th1 = 1 - average_gate_fidelity(th1.to_quantumchannel())
    for g, e in [("sx", cal["e_sx"]), ("x", cal["e_x"])]:
        lam = max(0.0, 2 * (e - r_th1))
        nm.add_all_qubit_quantum_error(th1.compose(depolarizing_error(lam, 1)), g)
    th2 = thermal_relaxation_error(cal["T1"], cal["T2"], cal["t_cz"]).expand(
        thermal_relaxation_error(cal["T1"], cal["T2"], cal["t_cz"]))
    r_th2 = 1 - average_gate_fidelity(th2.to_quantumchannel())
    lam2 = max(0.0, 4 * (cal["e_cz"] - r_th2) / 3)
    nm.add_all_qubit_quantum_error(th2.compose(depolarizing_error(lam2, 2)), "cz")
    return nm


def inserted_errors(p, gamma):
    return {"depolarizing": depolarizing_error(p, 1),  # (1-p) rho + p I/2: every non-identity Pauli shrinks by 1-p
            "dephasing": pauli_error([("Z", gamma), ("I", 1 - gamma)])}


def build_circuit(x, theta, ops, n, cut, marker):
    """Circuit with the labelled marker gate inserted at the given cut (0 = input)."""
    qc = QuantumCircuit(n)
    def mark():
        if marker:
            for q in range(n):
                qc.id(q)
    if cut == 0:
        mark()
    for i, op in enumerate(ops):
        if op[0] == "enc":
            for q in range(n):
                qc.rx(x, q)
        elif op[0] == "rot":
            k = op[1]
            for q in range(n):
                qc.rz(float(theta[k, q, 0]), q); qc.ry(float(theta[k, q, 1]), q); qc.rz(float(theta[k, q, 2]), q)
        elif op[0] == "cz":
            for q1, q2 in ls.ring_pairs(n):
                qc.cz(q1, q2)
        if i + 1 == cut:
            mark()
    return qc


def readout_confusion(n, p10, p01):
    E = np.array([[1 - p10, p01], [p10, 1 - p01]])  # columns: prepared 0 / 1 -> rows measured 0 / 1
    return ls.kron_all([E] * n).real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.025)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--max_omega", type=int, default=4)
    ap.add_argument("--no_native", action="store_true", help="switch the native noise off (sanity check against the sweep CSV)")
    args = ap.parse_args()
    n, K = args.n, args.K
    backend = FakeFez()
    cal = median_calibration(backend)
    print("median calibration:", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in cal.items()})
    def base_model():
        return native_noise_model(cal) if not args.no_native else NoiseModel(basis_gates=["rz", "sx", "x", "cz", "id"])
    ins = inserted_errors(args.p, args.gamma)
    sims = {"none": AerSimulator(method="density_matrix", noise_model=base_model())}
    for name, err in ins.items():
        nm = base_model()
        nm.add_all_qubit_quantum_error(err, "id")
        sims[name] = AerSimulator(method="density_matrix", noise_model=nm)
    conf = readout_confusion(n, cal["p_meas1_prep0"], cal["p_meas0_prep1"]) if not args.no_native else np.eye(2 ** n)
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    sweep = {"depolarizing": pd.read_csv(Path(args.results) / f"sweep_single_enc_D3_n{n}.csv"),
             "dephasing": pd.read_csv(Path(args.results) / f"dephasing_single_enc_D3_n{n}.csv")}
    pred_col = {"depolarizing": f"R_pred_p{args.p}", "dephasing": f"R_pred_g{args.gamma}"}
    rows = []
    for seed in ls.parse_seeds(args.seeds):
        d = np.load(Path(args.results) / f"model_single_enc_D3_n{n}_seed{seed}.npz")
        ops, _ = ls.circuit_ops("single_enc_D3", n)
        model = {"theta": d["theta"], "w": d["w"], "bias": float(d["bias"]), "subs": ls.z_subsets(n), "ops": ops}
        mdiag = np.real(np.diag(ls.readout_matrix(model, n)))
        labels = ls.cut_labels(ops)
        n_cuts = len(ops) + 1

        def f_grid(cut, channel):
            vals = []
            for x in xs:
                qc = build_circuit(float(x), model["theta"], ops, n, cut, channel != "none")
                tqc = transpile(qc, basis_gates=["rz", "sx", "x", "cz", "id"], optimization_level=0)
                tqc.save_density_matrix()
                res = sims[channel].run(tqc).result()
                rho = np.asarray(res.data(0)["density_matrix"])
                # Aer uses little-endian qubit order; our readout table uses qubit 0 as the most significant bit
                diag = np.real(np.diag(rho))
                diag = diag.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
                vals.append(float(mdiag @ (conf @ diag)))
            return np.array(vals)

        f_nat = f_grid(0, "none")  # native noise only
        c_nat = np.fft.fft(f_nat) / K
        for name in ins:
            for cut in range(n_cuts):
                f_ins = f_grid(cut, name)
                c_ins = np.fft.fft(f_ins) / K
                sw = sweep[name]
                for om in range(1, args.max_omega + 1):
                    ideal = sw[(sw.cut == cut) & (sw.omega == om)]
                    if "seed" in sw.columns:
                        ideal = ideal[ideal.seed == seed]
                    rows.append({"seed": seed, "cut": cut, "cut_label": labels[cut], "omega": om, "channel": name,
                                 "R_hw": abs(c_ins[om]) / abs(c_nat[om]), "R_ideal": float(ideal[pred_col[name]].iloc[0]),
                                 "c_native_abs": abs(c_nat[om]), "c_clean_abs": float(ideal["c_clean_abs"].iloc[0])})
        print(f"seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    out = Path(args.results) / (f"fakefez_sweep_n{n}.csv" if not args.no_native else f"fakefez_sweep_n{n}_nonative.csv")
    df.to_csv(out, index=False)
    pd.Series(cal).to_csv(Path(args.results) / "fakefez_calibration.csv")
    print("wrote", out)
    df["dev"] = df.R_hw - df.R_ideal
    print("|R_hw - R_ideal|: max", df.dev.abs().max().round(4), "mean", df.dev.abs().mean().round(4))
    print(df.groupby("channel").dev.agg(["mean", "std", lambda v: v.abs().max()]).round(4))
    print("native attenuation |c_native|/|c_clean| by omega:",
          df.groupby("omega").apply(lambda g: (g.c_native_abs / g.c_clean_abs).mean()).round(3).to_dict())


if __name__ == "__main__":
    main()
