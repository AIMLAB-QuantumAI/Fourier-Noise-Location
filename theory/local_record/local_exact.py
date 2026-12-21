"""Exact per-qubit mean separation of local fingerprints between segments, at any strength p.

Family of Thm 3: R_X(x) on every qubit of |0..0>, D x [Haar 1q layer, CZ ring], final Haar layer, readout.
Local record = the n single-qubit strings Z_q.  For segments s, s' and modes Omega,
    mu[s,s'] = sum_{omega in Omega} E |F^s_{q,omega}(p) - F^{s'}_{q,omega}(p)|^2,
which by the light cone does not depend on q or n once n >= 2D+2.  Computed with the support chain
(theory/support_chain/chain.py) on a ring of n qubits:  E[F^a conj F^b] = <a0, S^{D-a} Phi S^{a-b} Phi S^b beta>,
Phi = diag((1-p)^{|S|}) (first order: Phi = W and a factor p^2).

Usage: python local_exact.py
"""
import sys
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'support_chain'))
import chain as ch                                  # noqa: E402
from sep import beta_analytic, a0_readout           # noqa: E402


def gram(S, phi, a0, beta, D):
    f = [beta]
    for _ in range(D):
        f.append(S @ f[-1])
    bwd = [None] * (D + 1)
    bwd[D] = a0.copy()
    for j in range(D - 1, -1, -1):
        bwd[j] = S @ bwd[j + 1]
    G = np.zeros((D + 1, D + 1))
    for b in range(D + 1):
        v = phi * f[b]
        for a in range(b, D + 1):
            if a == b:
                G[a, a] = bwd[a] @ (phi * phi * f[a])
            else:
                G[a, b] = G[b, a] = bwd[a] @ (phi * v)
            if a < D:
                v = S @ v
    return G


def mu_matrix(D, p, Omega=(1, 2, 3, 4), n=None, mode='coef', cache={}):
    """p=None -> first-order coefficient (multiply by p^2 yourself)."""
    n = n or 2 * D + 2
    if n not in cache:
        cache[n] = ch.build_S(n)
    S, pc = cache[n]
    a0 = a0_readout(n, 'Z0')
    phi = pc.astype(float) if p is None else (1.0 - p) ** pc.astype(float)
    M = np.zeros((D + 1, D + 1))
    if mode == 'grid':
        beta = 3.0 ** (-pc / 2.0)
        beta[0] = 0.0
        G = gram(S, phi, a0, beta, D)
        M = np.add.outer(np.diag(G), np.diag(G)) - 2 * G
    else:
        for om in Omega:
            beta, _ = beta_analytic(n, om)
            G = gram(S, phi, a0, beta, D)
            M += np.add.outer(np.diag(G), np.diag(G)) - 2 * G
    return M


def lower_bound(D, p):
    return 3.0 ** (-D) * p ** 2 * (1 - p) ** 2 * (2 - p) ** 2 / 36.0


if __name__ == '__main__':
    p, delta = 0.05, 0.1
    print('n-independence check (min over pairs, p=0.05, Omega=1..4):')
    for D in (1, 2, 3):
        vals = [mu_matrix(D, p, n=n) for n in (2 * D + 2, 2 * D + 4)]
        off = [v[~np.eye(D + 1, dtype=bool)] for v in vals]
        print(f'  D={D}: n={2*D+2}: {off[0].min():.6e}  n={2*D+4}: {off[1].min():.6e}  max rel diff '
              f'{np.max(np.abs(off[0]-off[1])/off[1]):.2e}')
    print()
    print(' D | mu_min (exact p)  pair | mu_adj min | first-order p^2*min | lower bound | ratio | '
          'KN suff (16 ln(D/delta)/mu_min) | KN suff (path bound) | E|c|^2 sum_Omega')
    rows = []
    for D in range(1, 8):
        M = mu_matrix(D, p)
        M1 = mu_matrix(D, None) * p ** 2
        off = ~np.eye(D + 1, dtype=bool)
        mmin = M[off].min()
        s, sp_ = np.unravel_index(np.where(off, M, np.inf).argmin(), M.shape)
        adj = min(M[j, j + 1] for j in range(D))
        lb = lower_bound(D, p)
        kn = 16 * np.log(max(D, 2) / delta) / mmin
        kn_lb = 16 * np.log(max(D, 2) / delta) / lb
        # clean mean square of the coefficients, for scale
        n = 2 * D + 2
        S, pc = mu_matrix.__defaults__[-1][n]
        a0 = a0_readout(n, 'Z0')
        c2 = sum(float(a0 @ np.linalg.matrix_power(S.toarray(), D) @ beta_analytic(n, om)[0]) for om in (1, 2, 3, 4)) \
            if n <= 12 else float('nan')
        print(f'{D:>2} | {mmin:.4e} ({s},{sp_}) | {adj:.4e} | {M1[off].min():.4e} | {lb:.3e} | {mmin/lb:6.1f} | '
              f'{kn:.2e} | {kn_lb:.2e} | {c2:.3e}', flush=True)
        rows.append(dict(D=D, mu_min=mmin, pair=(int(s), int(sp_)), mu_adj=adj, mu1_min=M1[off].min(), lb=lb,
                         kn=kn, kn_lb=kn_lb, M=M.tolist()))
    import json
    with open(str(__import__('pathlib').Path(__file__).resolve().parent / 'local_exact.json'), 'w') as fh:
        json.dump(dict(p=p, delta=delta, Omega=[1, 2, 3, 4], rows=rows), fh, indent=1)
    print('\nfull matrices for D=3 (exact p):')
    np.set_printoptions(precision=4, suppress=False, linewidth=150)
    print(mu_matrix(3, p))
    print('grid-value version D=3 (per input x):')
    print(mu_matrix(3, p, mode='grid'))
