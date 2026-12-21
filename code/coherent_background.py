#!/usr/bin/env python
"""Device-model tests of Secs. 5, 6 and 7 with coherent errors added to the ibm_fez background.

The ibm_fez median model of fakefez_sweep.py (thermal relaxation and a depolarizing error on every sx, x and cz gate,
asymmetric readout confusion) gets three coherent errors, all multiplied by the scale s:
  over-rotation    RX(0.03 s) after every sx and x gate,
  CZ phase error   CPhase(0.02 s) after every cz gate, so that each CZ becomes CPhase(pi + 0.02 s),
  ZZ crosstalk     RZZ(0.02 s) = exp(-i 0.01 s Z_a Z_b) on every ring pair after every layer and after the input
                   preparation (on |0..0> it is a phase only).
At s = 1 these are the magnitudes of Table III (rotation about X by 0.03, ZZ rotation by 0.02, CZ phase 0.02).
The incoherent part of the model is unchanged, so the gate errors grow by the coherent part.

The analysis is untouched: the scripts below run their own main routines, and their fingerprints, predictions and the
native-T1 fingerprint come from the ideal circuit, which knows nothing of the coherent errors. Only three functions are
replaced: fakefez_sweep.native_noise_model (adds the coherent errors), fakefez_sweep.build_circuit (adds a barrier
after the preparation and after every layer) and qiskit.transpile (turns each barrier into the RZZ gates, which Aer
applies without noise). time_reversal.gate_unitary treats the RZZ gates as identities, so the gate-level native
fingerprint stays that of the ideal circuit. With s = 0 the barriers are dropped and the pipeline must reproduce the
stored CSVs of the paper.

Parts, each run on its own results folder that links the trained four-qubit models and the sweep CSVs:
  sweep   fakefez_sweep.py                       relative response of an inserted channel (Sec. 5)
  locate  noise_location.py, noise_location_record.py, noise_location_shots.py               (Sec. 6)
  tr      time_reversal.py, part fez             native T1 and delay location (Sec. 7)
Usage: python coherent_background.py --scale 1 --part all [--seeds 0-9] [--out results/coherent_s1]
       [--types over,cz,zz]  (a subset switches on only those coherent errors, for attributing an effect)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import CPhaseGate, RXGate, RZZGate

import location_sweep as ls

OVER, CZPH, ZZ = 0.03, 0.02, 0.02
TYPES = {"over": 1.0, "cz": 1.0, "zz": 1.0}   # switched by --types
BASIS = ["rz", "sx", "x", "cz", "id"]
_TRANSPILE = qiskit.transpile
STATE = {"scale": 0.0, "n": 4}


def coherent_noise_model(cal, s=None):
    """native_noise_model of fakefez_sweep.py with the coherent errors composed in front of the incoherent ones."""
    from qiskit.quantum_info import average_gate_fidelity
    from qiskit_aer.noise import (NoiseModel, coherent_unitary_error, depolarizing_error,
                                  thermal_relaxation_error)
    s = STATE["scale"] if s is None else s
    nm = NoiseModel(basis_gates=BASIS)
    th1 = thermal_relaxation_error(cal["T1"], cal["T2"], cal["t_sx"])
    r_th1 = 1 - average_gate_fidelity(th1.to_quantumchannel())
    errs = {}
    for g, e in [("sx", cal["e_sx"]), ("x", cal["e_x"])]:
        lam = max(0.0, 2 * (e - r_th1))
        err = th1.compose(depolarizing_error(lam, 1))
        if s * TYPES["over"] > 0:
            err = coherent_unitary_error(RXGate(OVER * s * TYPES["over"]).to_matrix()).compose(err)
        nm.add_all_qubit_quantum_error(err, g)
        errs[g] = err
    th2 = thermal_relaxation_error(cal["T1"], cal["T2"], cal["t_cz"]).expand(
        thermal_relaxation_error(cal["T1"], cal["T2"], cal["t_cz"]))
    r_th2 = 1 - average_gate_fidelity(th2.to_quantumchannel())
    lam2 = max(0.0, 4 * (cal["e_cz"] - r_th2) / 3)
    err2 = th2.compose(depolarizing_error(lam2, 2))
    if s * TYPES["cz"] > 0:
        err2 = coherent_unitary_error(CPhaseGate(CZPH * s * TYPES["cz"]).to_matrix()).compose(err2)
    nm.add_all_qubit_quantum_error(err2, "cz")
    errs["cz"] = err2
    coherent_noise_model.last = errs
    return nm


def build_circuit_slots(x, theta, ops, n, cut, marker):
    """fakefez_sweep.build_circuit with a barrier after the preparation and after every layer."""
    qc = QuantumCircuit(n)

    def mark():
        if marker:
            for q in range(n):
                qc.id(q)
    qc.barrier()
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
        else:
            raise ValueError(op)
        qc.barrier()
        if i + 1 == cut:
            mark()
    return qc


def transpile_slots(circuits, *args, **kwargs):
    """qiskit.transpile, then every barrier becomes RZZ(0.02 s) on each ring pair (dropped for s = 0)."""
    t = _TRANSPILE(circuits, *args, **kwargs)
    zeta = ZZ * STATE["scale"] * TYPES["zz"]
    out = t.copy_empty_like()
    for ins in t.data:
        if ins.operation.name == "barrier":
            if zeta > 0:
                for a, b in ls.ring_pairs(t.num_qubits):
                    out.append(RZZGate(zeta), [t.qubits[a], t.qubits[b]])
        else:
            out.append(ins)
    return out


def install(scale):
    import fakefez_sweep as fz
    import time_reversal as tr
    STATE["scale"] = float(scale)
    fz.native_noise_model = coherent_noise_model
    fz.build_circuit = build_circuit_slots
    fz.transpile = transpile_slots
    qiskit.transpile = transpile_slots
    orig = tr.gate_unitary

    def gate_unitary_ideal(name, qs, ps):
        if name == "rzz":                      # coherent crosstalk, unknown to the analysis
            return np.eye(tr.DIM, dtype=complex)
        return orig(name, qs, ps)
    tr.gate_unitary = gate_unitary_ideal


def describe(out, scale):
    """Average gate infidelities of the gate errors of this model, for the record."""
    import fakefez_sweep as fz
    from qiskit.quantum_info import average_gate_fidelity
    from qiskit_ibm_runtime.fake_provider import FakeFez
    cal = fz.median_calibration(FakeFez())
    coherent_noise_model(cal, scale)
    errs = coherent_noise_model.last
    n = STATE["n"]
    zeta = ZZ * scale * TYPES["zz"]
    idx = np.arange(2 ** n)
    z = 1 - 2 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)
    phase = sum(z[:, a] * z[:, b] for a, b in ls.ring_pairs(n))
    tr_u = np.exp(-0.5j * zeta * phase).sum()
    d = 2 ** n
    info = {"scale": scale, "over_rotation": OVER * scale * TYPES["over"], "cz_phase": CZPH * scale * TYPES["cz"],
            "zz_rotation": zeta,
            "infidelity_sx": 1 - average_gate_fidelity(errs["sx"].to_quantumchannel()),
            "infidelity_x": 1 - average_gate_fidelity(errs["x"].to_quantumchannel()),
            "infidelity_cz": 1 - average_gate_fidelity(errs["cz"].to_quantumchannel()),
            "infidelity_zz_per_layer_all_pairs": 1 - (abs(tr_u) ** 2 / d + 1) / (d + 1),
            "calibrated_e_sx": cal["e_sx"], "calibrated_e_cz": cal["e_cz"]}
    (Path(out) / "coherent_model.json").write_text(json.dumps(info, indent=1))
    print("model:", json.dumps(info), flush=True)


def link_inputs(src, out):
    out.mkdir(parents=True, exist_ok=True)
    names = [f"model_{fam}_n4_seed{s}.npz" for fam in ["single_enc_D3", "two_layer"] for s in range(10)]
    names += ["sweep_single_enc_D3_n4.csv", "dephasing_single_enc_D3_n4.csv"]
    for nm in names:
        dst = out / nm
        if not dst.exists():
            dst.symlink_to((src / nm).resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--part", default="all", choices=["sweep", "locate", "tr", "all"])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--types", default="over,cz,zz", help="coherent errors to switch on")
    args = ap.parse_args()
    on = set(args.types.split(","))
    assert on <= set(TYPES), on
    for k in TYPES:
        TYPES[k] = 1.0 if k in on else 0.0
    out = Path(args.out or f"{args.results}/coherent_s{args.scale:g}")
    link_inputs(Path(args.results), out)
    install(args.scale)
    describe(out, args.scale)
    t0 = time.time()
    if args.part in ("sweep", "all"):
        import fakefez_sweep as fz
        sys.argv = ["fakefez_sweep.py", "--results", str(out), "--seeds", args.seeds]
        fz.main()
        print(f"== sweep done ({time.time() - t0:.0f} s)", flush=True)
    if args.part in ("locate", "all"):
        import noise_location as nl
        import noise_location_record as nlr
        import noise_location_shots as nls
        for mod, name in [(nl, "noise_location.py"), (nlr, "noise_location_record.py"), (nls, "noise_location_shots.py")]:
            sys.argv = [name, "--results", str(out), "--seeds", args.seeds]
            mod.main()
            print(f"== {name} done ({time.time() - t0:.0f} s)", flush=True)
    if args.part in ("tr", "all"):
        import time_reversal as tr
        tr.OUT = str(out)
        tr.part_fez(str(out), ls.parse_seeds(args.seeds))
        print(f"== time_reversal fez done ({time.time() - t0:.0f} s)", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
