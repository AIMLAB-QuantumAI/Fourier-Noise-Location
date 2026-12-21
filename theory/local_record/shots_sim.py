"""Shot-level check of the local-record test at small n (exact density matrices).

Family of Thm 3 with depth D, n qubits, depolarizing p on all qubits in segment s* (known strength).
Data: N shots at each of K grid points; statistic: empirical coefficients c_hat[q, omega] of the n strings Z_q.
Estimate: segment s minimizing sum_{q,omega} |c_hat - F^s|^2.  Reports accuracy vs N and the per-circuit
sufficient N from Proposition 4 with n_S = n (error <= delta for every true segment).

Usage: python shots_sim.py n D circuits seed0 nproc out.json
"""
import sys
import json
import time
import numpy as np
from multiprocessing import Pool

P, K, DELTA = 0.05, 16, 0.1
OMEGA = np.array([1, 2, 3, 4])
NLIST = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
REPS = 200


def haar2(rng):
    z = (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def ring_cz(n):
    idx = np.arange(2 ** n)
    bits = [(idx >> (n - 1 - j)) & 1 for j in range(n)]
    s = np.zeros(2 ** n, int)
    for j in range(n):
        s += bits[j] & bits[(j + 1) % n]
    return (-1.0) ** s


def rho_gate(rho, U, j, n):
    t = rho.reshape(2 ** j, 2, 2 ** (n - j - 1), 2 ** j, 2, 2 ** (n - j - 1))
    t = np.einsum('ab,ibkjcl->iakjcl', U, t)
    t = np.einsum('iakjcl,dc->iakjdl', t, U.conj())
    return t.reshape(2 ** n, 2 ** n)


def rho_dep(rho, p, n):
    for j in range(n):
        t = rho.reshape(2 ** j, 2, 2 ** (n - j - 1), 2 ** j, 2, 2 ** (n - j - 1))
        tr = 0.5 * (t[:, 0, :, :, 0, :] + t[:, 1, :, :, 1, :])
        new = (1 - p) * t
        new[:, 0, :, :, 0, :] += p * tr
        new[:, 1, :, :, 1, :] += p * tr
        rho = new.reshape(2 ** n, 2 ** n)
    return rho


def one_circuit(args):
    n, D, seed = args
    rng = np.random.default_rng(seed)
    gates = [[haar2(rng) for _ in range(n)] for _ in range(D + 1)]
    cz = ring_cz(n)
    xs = 2 * np.pi * np.arange(K) / K
    idx = np.arange(2 ** n)
    signs = np.stack([1.0 - 2.0 * ((idx >> (n - 1 - q)) & 1) for q in range(n)], axis=1)   # (2^n, n)
    E = np.exp(-1j * np.outer(OMEGA, xs)) / K                                                # (|Omega|, K)
    probs = np.zeros((D + 1, K, 2 ** n))
    for i, x in enumerate(xs):
        a = np.array([np.cos(x / 2), -1j * np.sin(x / 2)])
        psi = a
        for _ in range(n - 1):
            psi = np.kron(psi, a)
        rho0 = np.outer(psi, psi.conj())
        for s in range(D + 1):
            rho = rho0.copy()
            if s == 0:
                rho = rho_dep(rho, P, n)
            for l in range(D):
                for j in range(n):
                    rho = rho_gate(rho, gates[l][j], j, n)
                rho = cz[:, None] * rho * cz[None, :]
                if s == l + 1:
                    rho = rho_dep(rho, P, n)
            for j in range(n):
                rho = rho_gate(rho, gates[D][j], j, n)
            pr = np.clip(np.real(np.diag(rho)), 0, None)
            probs[s, i] = pr / pr.sum()
    Zexp = probs @ signs                               # (D+1, K, n)
    F = np.einsum('wk,skq->sqw', E, Zexp)              # (D+1, n, |Omega|) fingerprints
    d2 = np.array([[np.sum(np.abs(F[s] - F[t]) ** 2) for t in range(D + 1)] for s in range(D + 1)])
    off = ~np.eye(D + 1, dtype=bool)
    kn_suff = 4 * n * np.log(max(D, 2) / DELTA) / d2[off].min()
    acc = np.zeros(len(NLIST))
    for a, N in enumerate(NLIST):
        ok = 0
        for s_true in range(D + 1):
            for _ in range(REPS):
                counts = np.array([rng.multinomial(N, probs[s_true, i]) for i in range(K)])  # (K, 2^n)
                zhat = counts @ signs / N                                                  # (K, n)
                chat = (E @ zhat).T                                                        # (n, |Omega|)
                G = np.sum(np.abs(chat[None] - F) ** 2, axis=(1, 2))
                ok += int(np.argmin(G) == s_true)
        acc[a] = ok / (REPS * (D + 1))
    return dict(seed=seed, acc=acc.tolist(), kn_suff=float(kn_suff), n_suff=float(kn_suff / K),
                d2_min_over_n=float(d2[off].min() / n))


if __name__ == '__main__':
    n, D, circuits, seed0, nproc = map(int, sys.argv[1:6])
    out = sys.argv[6]
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(one_circuit, [(n, D, seed0 + c) for c in range(circuits)], chunksize=1)
    acc = np.array([r['acc'] for r in res])
    nsuff = np.array([r['n_suff'] for r in res])
    json.dump(dict(n=n, D=D, p=P, K=K, Nlist=NLIST, reps=REPS, results=res), open(out, 'w'), indent=1)
    print(f'n={n} D={D} circuits={circuits} ({time.time()-t0:.0f} s)')
    print('  N:        ' + ' '.join(f'{N:>6}' for N in NLIST))
    print('  acc med:  ' + ' '.join(f'{v:6.3f}' for v in np.median(acc, 0)))
    print('  acc min:  ' + ' '.join(f'{v:6.3f}' for v in acc.min(0)))
    print(f'  N_suff per grid point (Prop. 3, delta={DELTA}): median {np.median(nsuff):.0f}, max {nsuff.max():.0f}')
    first90 = [NLIST[int(np.argmax(a >= 0.9))] if np.any(a >= 0.9) else None for a in acc]
    print(f'  N at 90% accuracy per circuit: {first90}')
