"""Gamma = max_{i,b} 2^n P(b|x_i) over K = 16 grid points and 5 random circuits (D = 3n rotation+CZ-ring layers, final
rotations), same procedure and seed as sep_fix.py, extended to n = 16 so that the table needs no estimate."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain as ch
K = 16
rng = np.random.default_rng(3)
def haar2(rng):
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); Q, R = np.linalg.qr(A); return Q * (np.diag(R) / np.abs(np.diag(R)))
def apply_1q(psi, U, j, n):
    psi = psi.reshape([2] * n); psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [j])), 0, j); return psi.reshape(-1)
print(' n | Gamma median  max over 5 circuits | ln(K 2^n)', flush=True)
for n in range(4, 17, 2):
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
