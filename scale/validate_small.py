"""Check of the light-cone values and of the Gaussian shot model at small n against exact simulation.

For each circuit (same gates as lightcone.draw_gates):
  1. exact output distribution of the whole ring from density matrices (as theory/local_record/shots_sim.py);
  2. <Z_q> and <Z_q Z_{q+d}> from it, compared with lightcone.means / pair_corr;
  3. accuracy of the least-squares estimate with shots drawn from the exact distribution (multinomial),
     against the Gaussian-limit accuracy (gauss.acc_gauss) and explicit Gaussian draws (gauss.acc_gauss_sampled).

Usage: python validate_small.py n D circuits seed0 nproc reps out.json
"""
import sys
import json
import time
import numpy as np
from multiprocessing import Pool

import lightcone as lc
import gauss as ga

P, K = 0.05, 16
OMEGA = np.array([1, 2, 3, 4])
NLIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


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


def exact_probs(gates, n, D, xs):
    cz = ring_cz(n)
    probs = np.zeros((D + 1, len(xs), 2 ** n))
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
    return probs


def one_circuit(args):
    n, D, seed, reps = args
    gates = lc.draw_gates(n, D, seed)
    xs = 2 * np.pi * np.arange(K) / K
    probs = exact_probs(gates, n, D, xs)
    idx = np.arange(2 ** n)
    signs = np.stack([1.0 - 2.0 * ((idx >> (n - 1 - q)) & 1) for q in range(n)], axis=1)   # (2^n, n)
    m_ex = probs @ signs                                                                     # (S, K, n)
    pc_ex = np.stack([probs @ (signs * np.roll(signs, -d, axis=1)) for d in range(1, 2 * D + 1)], axis=-1)
    m_lc = lc.means(gates, n, D, xs, P)
    pc_lc = lc.pair_corr(gates, n, D, xs, P)
    err_m = float(np.abs(m_ex - m_lc).max())
    err_pc = float(np.abs(pc_ex - pc_lc).max())

    F = ga.fingerprints(m_ex, xs, OMEGA)
    E = np.exp(-1j * np.outer(OMEGA, xs)) / K
    rng = np.random.default_rng(seed + 7_000_000)
    acc_mult = np.zeros((D + 1, len(NLIST)))
    for a, N in enumerate(NLIST):
        for st in range(D + 1):
            ok = 0
            for _ in range(reps):
                counts = np.array([rng.multinomial(N, probs[st, i]) for i in range(K)])
                zhat = counts @ signs / N
                chat = (E @ zhat).T
                G = np.sum(np.abs(chat[None] - F) ** 2, axis=(1, 2))
                ok += int(np.argmin(G) == st)
            acc_mult[st, a] = ok / reps
    acc_cdf = ga.acc_gauss(m_lc, pc_lc, xs, OMEGA, NLIST)
    acc_smp = ga.acc_gauss_sampled(m_lc, pc_lc, xs, OMEGA, NLIST, reps, np.random.default_rng(seed + 8_000_000))
    return dict(seed=seed, err_m=err_m, err_pc=err_pc, acc_mult=acc_mult.tolist(), acc_cdf=acc_cdf.tolist(),
                acc_smp=acc_smp.tolist(), n_suff=float(ga.n_suff_prop3(m_ex, xs, OMEGA, n, D)))


if __name__ == '__main__':
    n, D, circuits, seed0, nproc, reps = map(int, sys.argv[1:7])
    out = sys.argv[7]
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(one_circuit, [(n, D, seed0 + c, reps) for c in range(circuits)], chunksize=1)
    json.dump(dict(n=n, D=D, p=P, K=K, omega=OMEGA.tolist(), Nlist=NLIST, reps=reps, results=res),
              open(out, 'w'), indent=1)
    am = np.array([np.mean(r['acc_mult'], 0) for r in res])
    ac = np.array([np.mean(r['acc_cdf'], 0) for r in res])
    asm = np.array([np.mean(r['acc_smp'], 0) for r in res])
    print(f'n={n} D={D} circuits={circuits} reps={reps} ({time.time() - t0:.0f} s)')
    print(f'  max |m_exact - m_lightcone| = {max(r["err_m"] for r in res):.1e}, '
          f'max |pc_exact - pc_lightcone| = {max(r["err_pc"] for r in res):.1e}')
    print('  N:              ' + ' '.join(f'{N:>6}' for N in NLIST))
    print('  multinomial:    ' + ' '.join(f'{v:6.3f}' for v in am.mean(0)))
    print('  Gaussian CDF:   ' + ' '.join(f'{v:6.3f}' for v in ac.mean(0)))
    print('  Gaussian draws: ' + ' '.join(f'{v:6.3f}' for v in asm.mean(0)))
    print(f'  largest |multinomial - CDF| per circuit and N: {np.abs(am - ac).max():.3f}')
