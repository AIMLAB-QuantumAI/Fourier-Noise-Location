"""Corrected necessary bound and the anticoncentration constant Gamma.
Necessary (two-point, +-1 readout, Le Cam + Pinsker + chi^2), first order in p:
    N >= 2 (1-2 delta)^2 (1 - f_max^2) / (K p^2 |Delta d|^2_avg),  |Delta d|^2_avg = (1/K) sum_i |d_{j+1}(x_i) - d_j(x_i)|^2
For R_X(x)|0..0> on every qubit, sum_{supp P = S} r_P(x)^2 = 1 for every S and x, so E|Delta d(x)|^2 is x-independent and
given by the chain with beta_S = 3^{-|S|/2} (all frequencies at once).  Markov: with prob >= 1 - 1/t over circuits the
separation is <= t times its mean, so the bound holds with an extra 1/t.
Gamma = max_{i,b} 2^n P(b|x_i) for random circuits (statevector), against the Porter-Thomas estimate ln(K 2^n)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain as ch
from sep import moments, a0_readout, beta_analytic

p, K, delta = 0.05, 16, 0.1
print(' n | E|Dd(x)|^2 / E|c(x)|^2 (Z0, all freq) | N_nec Z0 (typical, t=1) | old Omega-only value')
for n in range(4, 17, 2):
    S, pc = ch.build_S(n)
    W = pc.astype(float)
    D = 3 * n; j = D // 2
    beta_t = 3.0 ** (-pc / 2.0); beta_t[0] = 0.0
    a0 = a0_readout(n, 'Z0')
    c2, sep, _ = moments(S, W, a0, beta_t, D)
    Nn = 2 * (1 - 2 * delta) ** 2 / (K * p ** 2 * sep[j])
    old = 0.0
    for om in (1, 3):
        b, _ = beta_analytic(n, om)
        _, s2, _ = moments(S, W, a0, b, D)
        old += s2[j]
    Nold = 2 * (1 - 2 * delta) ** 2 / (K * p ** 2 * 2 * old)
    print(f'{n:>2} | {sep[j] / c2:.3f} (E|c(x)|^2 = {c2:.3e}) | {Nn:.2e} | {Nold:.2e}', flush=True)

# Gamma for random circuits (D = 3n layers + final rotations), K grid points
rng = np.random.default_rng(3)
def haar2(rng):
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); Q, R = np.linalg.qr(A); return Q * (np.diag(R) / np.abs(np.diag(R)))
def apply_1q(psi, U, j, n):
    psi = psi.reshape([2] * n); psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [j])), 0, j); return psi.reshape(-1)
print(' n | Gamma = max 2^n P(b|x) over 16 x and 5 circuits (median, max) | ln(K 2^n)')
for n in range(4, 15, 2):
    idx = np.arange(2 ** n); cz = np.ones(2 ** n)
    for (u, v) in ch.ring_edges(n):
        cz *= np.where(((idx >> (n - 1 - u)) & 1) & ((idx >> (n - 1 - v)) & 1), -1.0, 1.0)
    gs = []
    for c in range(5):
        Us = [[haar2(rng) for _ in range(n)] for _ in range(3 * n + 1)]
        g = 0.0
        for x in np.linspace(0, 2 * np.pi, K, endpoint=False):
            psi = np.zeros(2 ** n, complex); psi[0] = 1
            rx = np.array([[np.cos(x / 2), -1j * np.sin(x / 2)], [-1j * np.sin(x / 2), np.cos(x / 2)]])
            for q in range(n): psi = apply_1q(psi, rx, q, n)
            for l in range(3 * n):
                for q in range(n): psi = apply_1q(psi, Us[l][q], q, n)
                psi = psi * cz
            for q in range(n): psi = apply_1q(psi, Us[-1][q], q, n)
            g = max(g, (np.abs(psi) ** 2).max() * 2 ** n)
        gs.append(g)
    print(f'{n:>2} | {np.median(gs):.2f}  {max(gs):.2f} | {np.log(K * 2 ** n):.2f}', flush=True)
