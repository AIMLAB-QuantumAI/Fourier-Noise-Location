"""Light-cone simulation for the local-record experiment at large n (Sec. 6 of the paper, 'Local record').

Family of Theorems 3 and 4: R_X(x) on every qubit of |0...0>, then D layers of independent Haar single-qubit gates, each
followed by the CZ ring, a final Haar layer, readout in the Z basis. Segment s: local depolarizing noise of strength
p on every qubit at the cut directly after ring s (s = 0: directly after the encoding). Noiseless background.

For every segment s and grid point x_i this module returns
    m[s, i, q]          = <Z_q>
    pc[s, i, q, d - 1]  = <Z_q Z_{q+d}>   for d = 1, ..., 2D (ring indices).
Outcomes of qubits more than 2D apart are independent, because their backward light cones do not meet.
Each value is computed on the backward light cone of its observable, a chain of d + 2D + 1 qubits, with the gates
of one global random circuit (Heisenberg picture down to the cut, state vector up to it), as in
theory/local_record/local_mc.py. Gates are drawn in the same order as local_mc.py and shots_sim.py.
"""
import numpy as np


def haar2(rng):
    z = (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def draw_gates(n, D, seed):
    """gates[l, j]: Haar gate on qubit j in layer l (l < D: before ring l + 1; l = D: final layer)."""
    rng = np.random.default_rng(seed)
    return np.array([[haar2(rng) for _ in range(n)] for _ in range(D + 1)])


def cz_chain_diag(L):
    idx = np.arange(2 ** L)
    bits = [(idx >> (L - 1 - j)) & 1 for j in range(L)]
    s = np.zeros(2 ** L, int)
    for j in range(L - 1):
        s += bits[j] & bits[j + 1]
    return (-1.0) ** s


def op_conj(O, U, j, L):
    """O -> U^dag O U on qubit j, batched: O (B, 2^L, 2^L), U (B, 2, 2)."""
    B = O.shape[0]
    t = O.reshape(B, 2 ** j, 2, 2 ** (L - j - 1), 2 ** j, 2, 2 ** (L - j - 1))
    t = np.einsum('xibkjcl,xcd->xibkjdl', t, U)
    t = np.einsum('xba,xibkjdl->xiakjdl', U.conj(), t)
    return t.reshape(B, 2 ** L, 2 ** L)


def st_apply(psi, U, j, L):
    """psi -> U psi on qubit j, batched: psi (B, K, 2^L), U (B, 2, 2)."""
    B, K = psi.shape[:2]
    t = psi.reshape(B, K, 2 ** j, 2, 2 ** (L - j - 1))
    return np.einsum('xab,xkibm->xkiam', U, t).reshape(B, K, 2 ** L)


def dep_op(O, p, L):
    """Heisenberg local depolarizing on every qubit: O -> (1-p) O + p (Tr_j O / 2) x I_j."""
    B = O.shape[0]
    for j in range(L):
        t = O.reshape(B, 2 ** j, 2, 2 ** (L - j - 1), 2 ** j, 2, 2 ** (L - j - 1))
        tr = 0.5 * (t[:, :, 0, :, :, 0, :] + t[:, :, 1, :, :, 1, :])
        new = (1 - p) * t
        new[:, :, 0, :, :, 0, :] += p * tr
        new[:, :, 1, :, :, 1, :] += p * tr
        O = new.reshape(B, 2 ** L, 2 ** L)
    return O


def zz_block(gates, n, D, d, xs, p, qs):
    """<Z_q Z_{q+d}> (d >= 1) or <Z_q> (d = 0) for the qubits qs, all segments and grid points: (B, D+1, K)."""
    L = d + 2 * D + 1
    B, K = len(qs), len(xs)
    reg = (qs[:, None] + np.arange(-D, d + D + 1)[None, :]) % n           # (B, L), qubit q sits at index D
    bits = (np.arange(2 ** L)[:, None] >> (L - 1 - np.arange(L))[None, :]) & 1
    diag = 1.0 - 2.0 * bits[:, D]
    if d > 0:
        diag = diag * (1.0 - 2.0 * bits[:, D + d])
    O = np.broadcast_to(np.diag(diag).astype(complex), (B, 2 ** L, 2 ** L)).copy()
    O = op_conj(O, gates[D, reg[:, D]], D, L)
    if d > 0:
        O = op_conj(O, gates[D, reg[:, D + d]], D + d, L)
    cz = cz_chain_diag(L)
    Os = [None] * (D + 1)
    Os[D] = O
    for s in range(D, 0, -1):
        O = cz[None, :, None] * O * cz[None, None, :]
        for t in range(L):
            O = op_conj(O, gates[s - 1, reg[:, t]], t, L)
        Os[s - 1] = O
    single = np.stack([np.cos(xs / 2), -1j * np.sin(xs / 2)], axis=1)     # R_X(x)|0>
    psi0 = single
    for _ in range(L - 1):
        psi0 = np.einsum('ka,kb->kab', psi0, single).reshape(K, -1)
    psi = np.broadcast_to(psi0, (B, K, 2 ** L)).copy()
    out = np.zeros((B, D + 1, K))
    for s in range(D + 1):
        if s > 0:
            for t in range(L):
                psi = st_apply(psi, gates[s - 1, reg[:, t]], t, L)
            psi = psi * cz[None, None, :]
        Od = dep_op(Os[s], p, L)
        out[:, s, :] = np.einsum('bka,bac,bkc->bk', psi.conj(), Od, psi).real
    return out


def zz_all(gates, n, D, d, xs, p, mem_entries=2 ** 21):
    """zz_block over all qubits in chunks; returns (D+1, K, n)."""
    L = d + 2 * D + 1
    chunk = max(1, mem_entries // 4 ** L)
    out = np.zeros((n, D + 1, len(xs)))
    for q0 in range(0, n, chunk):
        qs = np.arange(q0, min(n, q0 + chunk))
        out[qs] = zz_block(gates, n, D, d, xs, p, qs)
    return out.transpose(1, 2, 0)


def means(gates, n, D, xs, p):
    """m[s, i, q] = <Z_q>: everything the fingerprints need."""
    return zz_all(gates, n, D, 0, xs, p)


def pair_corr(gates, n, D, xs, p):
    """pc[s, i, q, d-1] = <Z_q Z_{q+d}>, d = 1..2D."""
    return np.stack([zz_all(gates, n, D, d, xs, p) for d in range(1, 2 * D + 1)], axis=-1)
