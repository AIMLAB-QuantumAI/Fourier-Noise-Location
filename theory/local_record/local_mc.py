"""Monte Carlo over random circuits of the local-record separation, by light-cone simulation.

For every qubit q the fingerprint entries F^s_{q,omega}(p) (readout Z_q, depolarizing p on all qubits in segment s)
depend only on the 2D+1 qubits within distance D of q, so each is simulated on that region with the gates of
one global random circuit (overlapping regions share gates).  Output per circuit: c[q, s, omega].

Usage: python local_mc.py n D draws seed0 nproc out.npz
"""
import sys
import time
import numpy as np
from multiprocessing import Pool

OMEGA = np.array([1, 2, 3, 4])
P = 0.05
KF = 32          # exact continuous coefficients for frequencies <= 15 (D <= 7)


def haar2(rng):
    z = (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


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


def run_circuit(args):
    n, D, seed = args
    rng = np.random.default_rng(seed)
    L = 2 * D + 1
    gates = np.array([[haar2(rng) for _ in range(n)] for _ in range(D + 1)])   # layer 1..D, final
    xs = 2 * np.pi * np.arange(KF) / KF
    cz = cz_chain_diag(L)
    zc = 1.0 - 2.0 * ((np.arange(2 ** L) >> (L - 1 - D)) & 1)
    single = np.stack([np.cos(xs / 2), -1j * np.sin(xs / 2)], axis=1)
    psi0 = single
    for _ in range(L - 1):
        psi0 = np.einsum('ka,kb->kab', psi0, single).reshape(KF, -1)
    E = np.exp(-1j * np.outer(OMEGA, xs)) / KF
    out = np.zeros((n, D + 1, len(OMEGA)), complex)
    chunk = max(1, 2 ** 19 // 4 ** L)
    for q0 in range(0, n, chunk):
        qs = np.arange(q0, min(n, q0 + chunk))
        B = len(qs)
        reg = (qs[:, None] + np.arange(-D, D + 1)[None, :]) % n
        O = np.broadcast_to(np.diag(zc).astype(complex), (B, 2 ** L, 2 ** L)).copy()
        O = op_conj(O, gates[D, qs], D, L)
        Os = [None] * (D + 1)
        Os[D] = O
        for s in range(D, 0, -1):
            O = cz[None, :, None] * O * cz[None, None, :]
            for t in range(L):
                O = op_conj(O, gates[s - 1, reg[:, t]], t, L)
            Os[s - 1] = O
        psi = np.broadcast_to(psi0, (B, KF, 2 ** L)).copy()
        for s in range(D + 1):
            if s > 0:
                for t in range(L):
                    psi = st_apply(psi, gates[s - 1, reg[:, t]], t, L)
                psi = psi * cz[None, None, :]
            Od = dep_op(Os[s], P, L)
            z = np.einsum('bka,bac,bkc->bk', psi.conj(), Od, psi).real
            out[qs, s, :] = z @ E.T
    return out


if __name__ == '__main__':
    n, D, draws, seed0, nproc = map(int, sys.argv[1:6])
    outpath = sys.argv[6]
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(run_circuit, [(n, D, seed0 + k) for k in range(draws)], chunksize=1)
    C = np.array(res)                       # (draws, n, D+1, |Omega|)
    np.savez_compressed(outpath, C=C, n=n, D=D, p=P, omega=OMEGA, seed0=seed0)
    print(f'n={n} D={D} draws={draws} done in {time.time() - t0:.0f} s -> {outpath}', flush=True)
