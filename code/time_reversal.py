#!/usr/bin/env python
"""Time reversal of rotation and CZ-ring circuits (Sec. 7, "Time Reversal and Non-Unital Noise"; Table 3).

The antiunitary map Theta = Y^{(x)n} K commutes with single-qubit gates and with CZ layers on graphs of even degree,
and maps every Pauli string P to (-1)^{wt P} P. For the circuits of the paper this gives the flip relation
    <Z_S>(x) from |0..0>  =  (-1)^{|S|} <Z_S>(x) from |1..1>,
which every Pauli channel preserves, at any cut and with any correlations. A single-qubit channel on qubit j splits
into its unital part, which commutes with Theta, and its non-unital part N(rho) = (t . sigma)_j (x) Tr_j rho / 2,
which changes sign. With f^0, f^1 the outputs from the two inputs, the even part
    f_+ = [f^0 + (-1)^{|S|} f^1] / 2
collects the terms with an even number of non-unital insertions and the odd part f_- = [f^0 - (-1)^{|S|} f^1] / 2
those with an odd number. For damping of rate gamma (or thermal relaxation with 1 - gamma = exp(-t/T1)) on qubit j at
the cut c,
    f_- = gamma G^c_j  exactly,   G^c_j(x) = Tr[Z_S U_{>c} (Z_j (x) Tr_j rho_c) U_{>c}^dag] / 2,
and f_+ is the output with the channel replaced by its Pauli-diagonal part.

Parts
  flip   results/time_reversal_flip_n4.csv    largest violation of the flip relation for several noise types (exact)
  split  results/time_reversal_split_n4.csv   exact checks of the split at every cut and qubit
  fez    results/time_reversal_native_n4.csv  ibm_fez median model with twirled readout (symmetrized confusion matrix):
         results/time_reversal_delay_n4.csv   native T1 from the odd part of the reference run with the gate-level
         results/time_reversal_resolution_n4.csv first-order fingerprint, and a delay (thermal relaxation T1, T2
                                              during t_d) on one qubit at one cut, located among all cuts and qubits
                                              from the difference of the odd parts of test and reference runs. With the
                                              position known, T1 of the delay follows from the odd part and T2 from the
                                              even part (background-corrected Pauli-diagonal fingerprint). Exact and from
                                              N shots per grid point and input. The resolution file lists the relative
                                              distances between the odd fingerprints of all (cut, qubit) pairs.
Usage: python time_reversal.py --results results --part flip|split|fez|all [--seeds 0-9] [--out folder]
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

import location_sweep as ls

N_QUBITS, K = 4, 16
OMEGAS = [1, 2, 3, 4]
FAMILIES = ["single_enc_D3", "two_layer"]
# cuts between which the odd fingerprint changes appreciably (encoding layers and CZ rings); cut 0 = input
GROUPS = {"single_enc_D3": [[0], [1, 2], [3, 4], [5, 6], [7, 8]], "two_layer": [[0], [1, 2], [3], [4, 5, 6]]}
INJECT = {"single_enc_D3": [1, 3, 5, 7], "two_layer": [1, 3, 4]}
DELAYS = [5e-6, 20e-6]
SHOTS = [int(round(10 ** e)) for e in np.arange(2.0, 6.01, 0.5)]
REPS = 200
THR = 0.01
OUT = "results"

n = N_QUBITS
DIM = 2 ** n
I2 = np.eye(2, dtype=complex)
XP = np.array([[0, 1], [1, 0]], complex)
YP = np.array([[0, -1j], [1j, 0]])
ZP = np.diag([1.0, -1.0]).astype(complex)
PAULI = [I2, XP, YP, ZP]
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
SUBS = ls.z_subsets(n)
TAB = ls.z_eig_table(n, SUBS)
SIGN = np.array([(-1) ** len(s) for s in SUBS])
SLEN = np.array([len(s) for s in SUBS])
XS = np.linspace(0, 2 * np.pi, K, endpoint=False)
R0 = np.zeros((DIM, DIM), complex); R0[0, 0] = 1
R1 = np.zeros((DIM, DIM), complex); R1[-1, -1] = 1


# ----------------------------------------------------------------------------------------------------------- channels
def emb(d):
    return ls.kron_all([d.get(q, I2) for q in range(n)])


def embed_tr(rho, j, p_out, p_in):
    """p_out_j (x) Tr_j[(p_in_j (x) I) rho]."""
    t = np.moveaxis(rho.reshape([2] * (2 * n)), [j, n + j], [0, 1])
    red = np.tensordot(p_in.T, t, axes=([0, 1], [0, 1]))
    return np.moveaxis(np.multiply.outer(p_out, red), [0, 1], [j, n + j]).reshape(DIM, DIM)


def pauli_diag(eta_perp, eta_z, j):
    """Linear map with eta_X = eta_Y = eta_perp, eta_Z = eta_z on qubit j (identity elsewhere)."""
    return lambda r: 0.5 * (embed_tr(r, j, I2, I2) + eta_perp * (embed_tr(r, j, XP, XP) + embed_tr(r, j, YP, YP))
                            + eta_z * embed_tr(r, j, ZP, ZP))


def nonunital_z(gamma, j):
    return lambda r: 0.5 * gamma * embed_tr(r, j, ZP, I2)


def thermal(t, T1, T2, j):
    """Thermal relaxation (zero temperature) during t on qubit j: unital part + non-unital part."""
    unital, shift = pauli_diag(np.exp(-t / T2), np.exp(-t / T1), j), nonunital_z(1 - np.exp(-t / T1), j)
    return lambda r: unital(r) + shift(r)


def amp_damp(g, qubits):
    k0 = np.array([[1, 0], [0, np.sqrt(1 - g)]], complex)
    k1 = np.array([[0, np.sqrt(g)], [0, 0]], complex)
    mats = [(emb({q: k0}), emb({q: k1})) for q in qubits]

    def f(r):
        for A, B in mats:
            r = A @ r @ A.conj().T + B @ r @ B.conj().T
        return r
    return f


def pauli1(probs):
    """Independent single-qubit Pauli channels, probs[q] = (pI, pX, pY, pZ)."""
    mats = [[emb({q: P}) for P in PAULI] for q in range(n)]

    def f(r):
        for q in range(n):
            r = sum(probs[q][k] * mats[q][k] @ r @ mats[q][k].conj().T for k in range(4))
        return r
    return f


def pauli2(qs, probs):
    mats = [emb({qs[0]: PAULI[a], qs[1]: PAULI[b]}) for a, b in itertools.product(range(4), repeat=2)]
    return lambda r: sum(p * P @ r @ P.conj().T for p, P in zip(probs, mats))


def depol(p):
    return lambda r: ls.local_depolarize(r, p, n)


def unitary(U):
    return lambda r: U @ r @ U.conj().T


def cz_layer(pairs, phase=np.pi):
    idx = np.arange(DIM)
    d = np.ones(DIM, complex)
    for q1, q2 in pairs:
        b1 = (idx >> (n - 1 - q1)) & 1
        b2 = (idx >> (n - 1 - q2)) & 1
        d *= np.where((b1 == 1) & (b2 == 1), np.exp(1j * phase), 1.0)
    return np.diag(d)


def confusion(p10, p01):
    E = np.array([[1 - p10, p01], [p10, 1 - p01]])
    return ls.kron_all([E] * n).real


# ------------------------------------------------------------------------------------------------------------ circuits
def load_theta(results, fam, seed):
    return np.load(Path(results) / f"model_{fam}_n{n}_seed{seed}.npz")["theta"]


def layer_unitaries(theta, ops, x, pairs=None, cz_phase=np.pi):
    pairs = ls.ring_pairs(n) if pairs is None else pairs
    return [cz_layer(pairs, cz_phase) if op[0] == "cz" else ls.op_unitary(op, x, theta, n) for op in ops]


def run(Us, rho0, noise=None, extra=None):
    """noise: dict cut -> channel functions; extra: dict cut -> list of (unitary, channel or None) applied in order."""
    noise, extra = noise or {}, extra or {}
    r = rho0
    for c in range(len(Us) + 1):
        if c > 0:
            r = Us[c - 1] @ r @ Us[c - 1].conj().T
        for U, ch in extra.get(c, []):
            r = U @ r @ U.conj().T
            if ch is not None:
                r = ch(r)
        for f in noise.get(c, []):
            r = f(r)
    return r


def zvals(r, conf=None):
    d = np.real(np.diag(r))
    return TAB @ (d if conf is None else conf @ d)


def coeffs(fx):
    """(K, nsub) samples -> (len(OMEGAS), nsub) Fourier coefficients."""
    return (np.fft.fft(fx, axis=0) / K)[OMEGAS]


def spectra(theta, ops, noise=None, extra=None, conf=None, pairs=None, cz_phase=np.pi):
    f = []
    for rho0 in (R0, R1):
        f.append(np.array([zvals(run(layer_unitaries(theta, ops, x, pairs, cz_phase), rho0, noise, extra), conf)
                           for x in XS]))
    return f[0], f[1]


def odd_fingerprints(theta, ops):
    """G[c, j, x, S] = Tr[Z_S U_>c (Z_j (x) Tr_j rho_c) U_>c^dag] / 2 and the even-part components
    A[c, j, k, x, S] (k = I, perp, Z) of the Pauli-diagonal map on qubit j at cut c."""
    nc = len(ops) + 1
    G = np.zeros((nc, n, K, len(SUBS)))
    A = np.zeros((nc, n, 3, K, len(SUBS)))
    for ix, x in enumerate(XS):
        Us = layer_unitaries(theta, ops, x)
        states = [R0]
        for U in Us:
            states.append(U @ states[-1] @ U.conj().T)
        after = [np.eye(DIM, dtype=complex)]
        for U in reversed(Us):
            after.insert(0, after[0] @ U)
        for c in range(nc):
            Ua, rc = after[c], states[c]
            for j in range(n):
                prop = lambda M: zvals(Ua @ M @ Ua.conj().T)
                G[c, j, ix] = 0.5 * prop(embed_tr(rc, j, ZP, I2))
                A[c, j, 0, ix] = 0.5 * prop(embed_tr(rc, j, I2, I2))
                A[c, j, 1, ix] = 0.5 * prop(embed_tr(rc, j, XP, XP) + embed_tr(rc, j, YP, YP))
                A[c, j, 2, ix] = 0.5 * prop(embed_tr(rc, j, ZP, ZP))
    return G, A


# ---------------------------------------------------------------------------------------------------------- part flip
def swap_block(a, b, chans):
    """SWAP(a, b) as three CNOTs, each H CZ H, with a channel after every elementary gate."""
    H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
    seq = []
    for c, t in [(a, b), (b, a), (a, b)]:
        seq += [emb({t: H}), cz_layer([(c, t)]), emb({t: H})]
    return [(U, next(chans)) for U in seq]


def part_flip(results, seeds):
    rows = []
    for fam in FAMILIES:
        ops, _ = ls.circuit_ops(fam, n)
        nc = len(ops) + 1
        first_cz = ops.index(("cz",)) + 1
        for seed in seeds:
            rng = np.random.default_rng(100 + 1000 * FAMILIES.index(fam) + seed)
            th = load_theta(results, fam, seed)
            probs1 = [rng.dirichlet([20, 1, 1, 1]) for _ in range(n)]
            probs2 = rng.dirichlet(np.r_[40, np.ones(15)])
            pauli_all = {c: [depol(0.05), pauli1(probs1), pauli2((0, 1), probs2)] for c in range(nc)}
            route_chans = iter([pauli1([rng.dirichlet([30, 1, 1, 1]) for _ in range(n)]) for _ in range(36)])
            route = {first_cz: swap_block(1, 2, route_chans) + swap_block(2, 3, route_chans)
                     + swap_block(2, 3, route_chans) + swap_block(1, 2, route_chans)}
            # channels inside the first ring, after its CZ(0,1) gate: CZ01, channel, CZ01 at the cut before the ring
            # (the second CZ01 cancels the ring's own CZ01, so the ring runs CZ01, channel, CZ12 CZ23 CZ30)
            cz01 = cz_layer([(0, 1)])
            probs_in = [rng.dirichlet([20, 1, 1, 1]) for _ in range(n)]
            inside_pauli = {first_cz - 1: [(cz01, pauli1(probs_in)), (cz01, None)]}
            inside_rx = {first_cz - 1: [(cz01, None), (emb({1: ls.rx_np(0.03)}), None), (cz01, None)]}
            scen = {
                "clean": {},
                "Pauli noise at every cut": dict(noise=pauli_all),
                "single-qubit coherent error at every cut": dict(
                    noise={c: [unitary(ls.kron_all([ls.rx_np(0.03)] * n))] for c in range(nc)}),
                "Pauli noise inside the first ring": dict(extra=inside_pauli),
                "X rotation 0.03 inside the first ring": dict(extra=inside_rx),
                "symmetric readout error 0.02": dict(conf=confusion(0.02, 0.02)),
                "SWAP routing with Pauli noise after every gate": dict(extra=route),
                "amplitude damping 0.01 after E1": dict(noise={1: [amp_damp(0.01, range(n))]}),
                "amplitude damping 0.01 at the output": dict(noise={nc - 1: [amp_damp(0.01, range(n))]}),
                "ZZ rotation 0.01 after E1": dict(noise={1: [unitary(np.cos(0.01) * np.eye(DIM)
                                                                     - 1j * np.sin(0.01) * emb({0: ZP, 1: ZP}))]}),
                "CPhase(pi+0.02) in place of CZ": dict(cz_phase=np.pi + 0.02),
                "asymmetric readout error 0.01/0.03": dict(conf=confusion(0.01, 0.03)),
                "open chain in place of the ring": dict(pairs=[(i, i + 1) for i in range(n - 1)]),
            }
            c_clean = None
            for name, kw in scen.items():
                f0, f1 = spectra(th, ops, **kw)
                c0, c1 = coeffs(f0), coeffs(f1)
                if name == "clean":
                    c_clean = np.abs(c0).max()
                v = np.abs(c0 - SIGN[None, :] * c1).max()
                rows.append(dict(family=fam, seed=seed, scenario=name, max_violation=v, rel_violation=v / c_clean))
            print(f"flip {fam} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(OUT) / f"time_reversal_flip_n{n}.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["family", "scenario"], sort=False)[["max_violation", "rel_violation"]]
          .agg(["min", "max"]).to_string(float_format=lambda v: f"{v:.2e}"))


# --------------------------------------------------------------------------------------------------------- part split
def part_split(results, seeds, gamma=0.05, t_th=20e-6, T1=144.86e-6, T2=87.95e-6):
    rows = []
    for fam in FAMILIES:
        ops, _ = ls.circuit_ops(fam, n)
        nc = len(ops) + 1
        for seed in seeds:
            th = load_theta(results, fam, seed)
            G, _ = odd_fingerprints(th, ops)
            for c in range(nc):
                e = dict(odd_ad=0.0, even_ad=0.0, odd_th=0.0, even_th=0.0)
                for j in range(n):
                    for kind, ch, unit, g in [
                        ("ad", amp_damp(gamma, [j]), pauli_diag(np.sqrt(1 - gamma), 1 - gamma, j), gamma),
                        ("th", thermal(t_th, T1, T2, j), pauli_diag(np.exp(-t_th / T2), np.exp(-t_th / T1), j),
                         1 - np.exp(-t_th / T1))]:
                        f0, f1 = spectra(th, ops, noise={c: [ch]})
                        fu = np.array([zvals(run(layer_unitaries(th, ops, x), R0, {c: [unit]})) for x in XS])
                        e["odd_" + kind] = max(e["odd_" + kind], np.abs((f0 - SIGN * f1) / 2 - g * G[c, j]).max())
                        e["even_" + kind] = max(e["even_" + kind], np.abs((f0 + SIGN * f1) / 2 - fu).max())
                # damping on every qubit at the cut: first-order odd part
                f0, f1 = spectra(th, ops, noise={c: [amp_damp(gamma, range(n))]})
                odd = (f0 - SIGN * f1) / 2
                res = np.abs(odd - gamma * G[c].sum(0)).max()
                rows.append(dict(family=fam, seed=seed, cut=c, **e, all_qubits_first_order_residual=res,
                                 all_qubits_odd_max=np.abs(odd).max()))
            print(f"split {fam} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(OUT) / f"time_reversal_split_n{n}.csv", index=False)
    print(df.groupby("family")[["odd_ad", "even_ad", "odd_th", "even_th", "all_qubits_first_order_residual",
                                "all_qubits_odd_max"]].max().to_string(float_format=lambda v: f"{v:.2e}"))


# ----------------------------------------------------------------------------------------------------------- part fez
def gate_unitary(name, qs, ps):
    if name == "rz":
        return emb({qs[0]: ls.rz_np(ps[0])})
    if name == "sx":
        return emb({qs[0]: SX})
    if name == "x":
        return emb({qs[0]: XP})
    if name == "id":
        return np.eye(DIM, dtype=complex)
    if name == "cz":
        return cz_layer([tuple(qs)])
    raise ValueError(name)


def native_fingerprint(glist, dur):
    """Sum over gates g with duration tau_g and over their qubits j of tau_g * Tr[Z_S U_>g (Z_j (x) Tr_j rho_g) ...]/2,
    and the insertion at the input summed over qubits (the decay after the X gates that prepare |1..1>)."""
    Us = [gate_unitary(*g) for g in glist]
    after = [np.eye(DIM, dtype=complex)]
    for U in reversed(Us):
        after.insert(0, after[0] @ U)
    H = np.zeros(len(SUBS))
    G_in = sum(0.5 * zvals(after[0] @ embed_tr(R0, j, ZP, I2) @ after[0].conj().T) for j in range(n))
    r = R0
    for g, U in enumerate(Us):
        r = U @ r @ U.conj().T
        tau = dur.get(glist[g][0], 0.0)
        if tau > 0:
            Ua = after[g + 1]
            for j in glist[g][1]:
                H += tau * 0.5 * zvals(Ua @ embed_tr(r, j, ZP, I2) @ Ua.conj().T)
    return H, G_in, zvals(r)


def sample_coeffs(P, N, reps, rng):
    """P (K, 2^n) outcome distributions -> (reps, len(OMEGAS), nsub) coefficients from N shots (N = 0: exact)."""
    if N == 0:
        return coeffs(P @ TAB.T)[None]
    counts = np.stack([rng.multinomial(N, P[ix], size=reps) for ix in range(K)], 1) / N   # (reps, K, 2^n)
    return (np.fft.fft(counts @ TAB.T, axis=1) / K)[:, OMEGAS, :]


def realvec(c):
    """(..., k, nsub) complex -> (..., 2 k nsub) real."""
    c = c.reshape(c.shape[:-2] + (-1,))
    return np.concatenate([c.real, c.imag], -1)


def resolution_rows(fam, seed, Gc, nc, grp):
    """Relative distance of the odd fingerprint of (cut a, qubit j) from the ray of (cut b, qubit j') for all pairs."""
    rows = []
    for a in range(nc):
        for j in range(n):
            Ga = Gc[a * n + j]
            for b in range(nc):
                for j2 in range(n):
                    if (b, j2) == (a, j):
                        continue
                    Gb = Gc[b * n + j2]
                    t = max(0.0, (Ga @ Gb) / (Gb @ Gb))
                    rows.append(dict(family=fam, seed=seed, cut_a=a, qubit_a=j, cut_b=b, qubit_b=j2,
                                     same_group=grp[a] == grp[b], rel_dist=np.linalg.norm(Ga - t * Gb) / np.linalg.norm(Ga)))
    return rows


def part_fez(results, seeds):
    import fakefez_sweep as fz
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import thermal_relaxation_error
    from qiskit_ibm_runtime.fake_provider import FakeFez
    cal = fz.median_calibration(FakeFez())
    T1, T2 = cal["T1"], cal["T2"]
    eps = 0.5 * (cal["p_meas1_prep0"] + cal["p_meas0_prep1"])
    conf = confusion(eps, eps)                                   # twirled readout
    rf = (1 - 2 * eps) ** SLEN                                   # its factor on Z_S
    dur = {"sx": cal["t_sx"], "x": cal["t_sx"], "cz": cal["t_cz"]}
    print(f"T1 {T1 * 1e6:.2f} us, T2 {T2 * 1e6:.2f} us, t_sx {cal['t_sx'] * 1e9:.0f} ns, t_cz {cal['t_cz'] * 1e9:.0f} ns,"
          f" twirled readout eps {eps:.3e}", flush=True)
    basis = ["rz", "sx", "x", "cz", "id"]
    sim_ref = AerSimulator(method="density_matrix", noise_model=fz.native_noise_model(cal))
    sims = {}
    for td in DELAYS:
        for j in range(n):
            nm = fz.native_noise_model(cal)
            nm.add_quantum_error(thermal_relaxation_error(T1, T2, td), "id", [j])
            sims[(td, j)] = AerSimulator(method="density_matrix", noise_model=nm)

    def circuit(x, th, ops, cut, flip):
        qc = QuantumCircuit(n)
        if flip:
            qc.x(range(n))
        qc.compose(fz.build_circuit(float(x), th, ops, n, cut, cut >= 0), inplace=True)
        return transpile(qc, basis_gates=basis, optimization_level=0)

    def distribution(sim, tqc):
        tqc = tqc.copy()
        tqc.save_density_matrix()
        rho = np.asarray(sim.run(tqc).result().data(0)["density_matrix"])
        d = np.real(np.diag(rho)).reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
        d = np.clip(conf @ d, 0, None)
        return d / d.sum()

    nat_rows, del_rows, res_rows = [], [], []
    t0 = time.time()
    for fam in FAMILIES:
        ops, _ = ls.circuit_ops(fam, n)
        nc = len(ops) + 1
        grp = {c: gi for gi, g in enumerate(GROUPS[fam]) for c in g}
        cand = [(c, j) for c in range(nc) for j in range(n)]
        for seed in seeds:
            rng = np.random.default_rng(5000 + 1000 * FAMILIES.index(fam) + seed)
            th = load_theta(results, fam, seed)
            # layer-level fingerprints (noiseless) with the twirled-readout factor
            G, A = odd_fingerprints(th, ops)
            Gh = (np.fft.fft(G, axis=2) / K)[:, :, OMEGAS, :]                            # (nc, n, k, S)
            Ah = (np.fft.fft(A, axis=3) / K)[:, :, :, OMEGAS, :]                       # (nc, n, 3, k, S)
            G0 = realvec(Gh.reshape(nc * n, len(OMEGAS), len(SUBS)))                   # noiseless, (ncand, m)
            Gc = realvec((Gh * rf).reshape(nc * n, len(OMEGAS), len(SUBS)))            # with the readout factor only
            # reference circuits, gate-level native fingerprint, clean coefficients
            ref0, ref1, H = [], [], []
            for x in XS:
                t_0, t_1 = circuit(x, th, ops, -1, False), circuit(x, th, ops, -1, True)
                glist = [(ins.operation.name, [t_0.find_bit(q).index for q in ins.qubits],
                          [float(p) for p in ins.operation.params]) for ins in t_0.data]
                h, g_in, zclean = native_fingerprint(glist, dur)
                assert np.allclose(zclean, zvals(run(layer_unitaries(th, ops, x), R0)), atol=1e-10)
                H.append(h + dur["x"] * g_in)
                ref0.append(distribution(sim_ref, t_0))
                ref1.append(distribution(sim_ref, t_1))
            ref0, ref1 = np.array(ref0), np.array(ref1)
            Hv0 = realvec(coeffs(np.array(H)))                                         # noiseless
            Hv = realvec(coeffs(np.array(H)) * rf)                                     # readout factor only
            c_clean = coeffs(np.array([zvals(run(layer_unitaries(th, ops, x), R0)) for x in XS]))
            mask = np.abs(c_clean) > THR
            res_rows.extend(resolution_rows(fam, seed, G0, nc, grp))
            tests = {}
            for td in DELAYS:
                for c in INJECT[fam]:
                    for j in range(n):
                        tests[(td, c, j)] = (np.array([distribution(sims[(td, j)], circuit(x, th, ops, c, False)) for x in XS]),
                                             np.array([distribution(sims[(td, j)], circuit(x, th, ops, c, True)) for x in XS]))
            print(f"fez {fam} seed {seed}: simulations done ({time.time() - t0:.0f} s)", flush=True)
            # cuts whose odd fingerprints are exactly collinear for every qubit count as one cut
            same = {}
            for c in range(nc):
                for c2 in range(c):
                    Ga, Gb = G0[c * n:(c + 1) * n], G0[c2 * n:(c2 + 1) * n]
                    t = (Ga * Gb).sum(1) / np.maximum((Gb ** 2).sum(1), 1e-300)
                    if np.all(np.linalg.norm(Ga - t[:, None] * Gb, axis=1) <= 1e-9 * np.linalg.norm(Ga, axis=1)):
                        same[c] = same.get(c2, c2)
                        break
            cls = np.array([same.get(c, c) for c in range(nc)])
            S_of_m = np.tile(np.repeat(np.arange(len(SUBS))[None, :], len(OMEGAS), 0).reshape(-1), 2)   # string of entry m
            den_S = (np.abs(c_clean) ** 2).sum(0)

            def attenuation(even):
                """Per-string attenuation alpha_S = Re sum_w e_{S,w} conj(c_{S,w}) / sum_w |c_{S,w}|^2, (reps, nsub)."""
                return np.real((even * c_clean.conj()).sum(-2)) / den_S

            for N in [0] + SHOTS:
                reps = 1 if N == 0 else REPS
                # native T1 from the reference run, fingerprint scaled by the attenuation from its own even part
                a0, a1 = sample_coeffs(ref0, N, reps, rng), sample_coeffs(ref1, N, reps, rng)
                odd_ref = realvec((a0 - SIGN * a1) / 2)
                al = attenuation((a0 + SIGN * a1) / 2)[:, S_of_m]                               # (reps, m)
                T1_hat = ((Hv0 * al) ** 2).sum(1) / (odd_ref * Hv0 * al).sum(1)
                T1_raw = (Hv @ Hv) / (odd_ref @ Hv)
                nat_rows.append(dict(family=fam, seed=seed, N=N, T1_true=T1, T1_median=np.median(T1_hat),
                                     T1_q25=np.quantile(T1_hat, 0.25), T1_q75=np.quantile(T1_hat, 0.75),
                                     rel_err_median=np.median(np.abs(T1_hat / T1 - 1)),
                                     T1_uncorrected_median=np.median(T1_raw),
                                     rel_err_uncorrected_median=np.median(np.abs(T1_raw / T1 - 1))))
                for (td, c, j), (P0, P1) in tests.items():
                    b0, b1 = sample_coeffs(ref0, N, reps, rng), sample_coeffs(ref1, N, reps, rng)
                    t0c, t1c = sample_coeffs(P0, N, reps, rng), sample_coeffs(P1, N, reps, rng)
                    D = realvec((t0c - SIGN * t1c) / 2) - realvec((b0 - SIGN * b1) / 2)   # (reps, m)
                    even_b = (b0 + SIGN * b1) / 2
                    alS = attenuation(even_b)                                               # (reps, nsub)
                    al = alS[:, S_of_m]
                    # location among all cuts and qubits, fingerprints scaled by the attenuation of the reference run
                    proj = (D * al) @ G0.T
                    nrm2 = (al ** 2) @ (G0 ** 2).T
                    gam = np.clip(proj / nrm2, 0, None)
                    res = (D ** 2).sum(1)[:, None] - 2 * gam * proj + gam ** 2 * nrm2
                    k = res.argmin(1)
                    c_hat = np.array([cand[i][0] for i in k])
                    j_hat = np.array([cand[i][1] for i in k])
                    ok_q = j_hat == j
                    ok = (np.array([grp[v] for v in c_hat]) == grp[c]) & ok_q
                    ok_cut = (cls[c_hat] == cls[c]) & ok_q
                    # rehearsal with the delay position known: T1 from the odd part, T2 from the even part
                    g_true = 1 - np.exp(-td / T1)
                    kt = c * n + j
                    g_hat = np.clip(proj[:, kt] / nrm2[:, kt], 0, 1 - 1e-12)
                    g_raw = np.clip((D @ Gc[kt]) / (Gc[kt] @ Gc[kt]), 0, 1 - 1e-12)
                    T1_d = -td / np.log(1 - g_hat)
                    even_t = (t0c + SIGN * t1c) / 2
                    A0, Ap, Az = Ah[c, j]                                                  # (k, nsub) each
                    # even part: entry-by-entry background ratio as for the depolarizing fingerprints, small entries left out
                    att = np.where(mask, even_b / np.where(mask, c_clean, 1), 0)
                    y = np.where(mask, even_t - att * (A0 + (1 - g_hat)[:, None, None] * Az), 0)
                    X = att * Ap
                    a_hat = np.real((X.conj() * y).sum((1, 2))) / np.maximum((np.abs(X) ** 2).sum((1, 2)), 1e-300)
                    valid = (a_hat > 0) & (a_hat < 1)
                    T2_d = np.where(valid, -td / np.log(np.where(valid, a_hat, 0.5)), np.nan)
                    del_rows.append(dict(family=fam, seed=seed, delay=td, cut=c, qubit=j, N=N, gamma_true=g_true,
                                         acc=ok.mean(), acc_qubit=ok_q.mean(), acc_cut=ok_cut.mean(),
                                         gamma_rel_err_median=np.median(np.abs(g_hat / g_true - 1)),
                                         gamma_uncorrected_rel_err_median=np.median(np.abs(g_raw / g_true - 1)),
                                         T1_median=np.median(T1_d), T1_rel_err_median=np.median(np.abs(T1_d / T1 - 1)),
                                         T2_median=np.nanmedian(T2_d) if valid.any() else np.nan,
                                         T2_rel_err_median=np.nanmedian(np.abs(T2_d / T2 - 1)) if valid.any() else np.nan,
                                         T2_valid=valid.mean()))
            print(f"fez {fam} seed {seed}: analysis done ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(nat_rows).to_csv(Path(OUT) / f"time_reversal_native_n{n}.csv", index=False)
            pd.DataFrame(del_rows).to_csv(Path(OUT) / f"time_reversal_delay_n{n}.csv", index=False)
            pd.DataFrame(res_rows).to_csv(Path(OUT) / f"time_reversal_resolution_n{n}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--part", default="all", choices=["flip", "split", "fez", "all"])
    ap.add_argument("--out", default=None, help="output folder (default: --results)")
    args = ap.parse_args()
    global OUT
    OUT = args.out or args.results
    Path(OUT).mkdir(parents=True, exist_ok=True)
    seeds = ls.parse_seeds(args.seeds)
    if args.part in ("flip", "all"):
        part_flip(args.results, seeds)
    if args.part in ("split", "all"):
        part_split(args.results, seeds)
    if args.part in ("fez", "all"):
        part_fez(args.results, seeds)


if __name__ == "__main__":
    main()
