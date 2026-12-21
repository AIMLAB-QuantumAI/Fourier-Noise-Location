"""Checks of the support chain against independent calculations.
(1) n = 3: S from the chain equals P_K A P_K built densely in the Pauli basis (exact twirl projector).
(2) n = 4: Tr(S^k) on the odd sector against Monte Carlo values of E[(Tr B_odd)^2] = 3.30, 2.04, 1.51, 1.13, 1.02
    (k = 1, 2, 3, 5, 10).
(3) n = 3 and 4: Monte Carlo over k random layers (Haar SU(2) + CZ ring) of
      E[cN conj c], E|c|^2, E|cN - etabar c|^2 and E|d' - d|^2 (first-order fingerprints across the block)
    for a random observable and a random complex Fourier vector, against the chain formulas.
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch

rng = np.random.default_rng(16)
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.diag([1.0, -1.0]).astype(complex)
ONE = [I2, X2, Y2, Z2]


def kron_all(ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out


def pauli_mats(n):
    idx = np.arange(4 ** n)
    digits = (idx[:, None] // (4 ** (n - 1 - np.arange(n)))[None, :]) % 4
    return np.array([kron_all([ONE[d] for d in row]) for row in digits])


def cz_ring(n):
    d = 2 ** n
    idx = np.arange(d)
    diag = np.ones(d)
    for (u, v) in ch.ring_edges(n):
        bu = (idx >> (n - 1 - u)) & 1
        bv = (idx >> (n - 1 - v)) & 1
        diag *= np.where((bu == 1) & (bv == 1), -1.0, 1.0)
    return np.diag(diag).astype(complex)


def haar2(rng):
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def ptm(U, P, n):
    d = 2 ** n
    return np.einsum('qab,bc,pcd,da->qp', P, U, P, U.conj().T).real / d


# ---------------------------------------------------------------- (1) dense check, n = 3
def dense_check():
    n = 3
    P = pauli_mats(n)
    L = cz_ring(n)
    BL = ptm(L, P, n)
    D = 4 ** n
    # single-site twirl projector on (4 x 4) pair space: span{|II>, (|XX>+|YY>+|ZZ>)/sqrt3}
    e0 = np.zeros(16); e0[0] = 1
    e1 = np.zeros(16); e1[1 * 4 + 1] = e1[2 * 4 + 2] = e1[3 * 4 + 3] = 1 / np.sqrt(3)
    p1 = np.outer(e0, e0) + np.outer(e1, e1)
    # full pair space index (Q, Q') with Q, Q' base-4 strings; reorder to site-pairs
    PK_sites = kron_all([p1] * n).real  # index: (q0 q0')(q1 q1')...
    # permutation from site-pair order to (Q, Q') order
    perm = np.zeros(D * D, dtype=np.int64)
    for a in range(D * D):
        # a in site-pair order: digits (q0,q0',q1,q1',...) base 4
        ds = [(a // 4 ** (2 * n - 1 - t)) % 4 for t in range(2 * n)]
        q = sum(ds[2 * j] * 4 ** (n - 1 - j) for j in range(n))
        qp = sum(ds[2 * j + 1] * 4 ** (n - 1 - j) for j in range(n))
        perm[a] = q * D + qp
    PK = np.zeros((D * D, D * D))
    PK[np.ix_(perm, perm)] = PK_sites
    A = np.kron(BL, BL)
    Sdense = PK @ A @ PK
    Sch, pc = ch.build_S(n)
    # basis e_S in (Q, Q') order
    x, z = ch.pauli_xz(n)
    sup = x | z
    E = np.zeros((D * D, 2 ** n))
    for q in range(D):
        E[q * D + q, sup[q]] = 3.0 ** (-pc[sup[q]] / 2)
    Sproj = E.T @ Sdense @ E
    print('(1) n=3 max|S_chain - E^T PK A PK E| =', f'{np.abs(Sproj - Sch.toarray()).max():.2e}',
          '| PK A PK lives in span(e_S):', f'{np.abs(Sdense - E @ Sproj @ E.T).max():.2e}',
          '| symmetric:', f'{np.abs(Sch - Sch.T).max():.1e}')
    T = (np.diag(3.0 ** (pc / 2)) @ Sch.toarray() @ np.diag(3.0 ** (-pc / 2)))
    print('    column sums of T (should be 1):', np.round(T.sum(axis=0), 12)[:8], '...')


# ---------------------------------------------------------------- (2) Tr(S^k) odd sector, n = 4
def trace_check():
    S4, pc4 = ch.build_S(4)
    odd = ch.sector_index(pc4, 1)
    ev = np.linalg.eigvalsh(S4.toarray()[np.ix_(odd, odd)])
    print('(2) n=4 Tr(S^k)|odd for k=1,2,3,5,10:', [round(float((ev ** k).sum()), 3) for k in (1, 2, 3, 5, 10)],
          '(Monte Carlo: 3.30, 2.04, 1.51, 1.13, 1.02)')

# ---------------------------------------------------------------- (3) Monte Carlo of the four moment formulas
def mc_check(n, ks, draws, p=0.2):
    P = pauli_mats(n)
    L = cz_ring(n)
    D = 4 ** n
    wt = ch.weights(n)
    eta = (1 - p) ** wt
    S, pc = ch.build_S(n)
    # random observable (traceless), random complex Fourier vector supported on the odd sector only
    o = rng.normal(size=D); o[0] = 0
    o *= rng.uniform(0.2, 2.0, size=D) ** 3  # uneven weight profile
    r = (rng.normal(size=D) + 1j * rng.normal(size=D)) * (rng.uniform(0, 1, size=D) ** 4)
    r[0] = 0
    r[wt % 2 == 0] = 0
    sec = (wt % 2 == 1)
    etabar = (eta[sec] * o[sec] ** 2).sum() / (o[sec] ** 2).sum()
    a1 = ch.alpha_vec(o, np.ones(D), n)
    aeta = ch.alpha_vec(o, eta, n)
    ares = ch.alpha_vec(o, (eta - etabar) ** 2, n)
    aw = ch.alpha_vec(o, wt.astype(float), n)
    aw2 = ch.alpha_vec(o, wt.astype(float) ** 2, n)
    b1 = ch.beta_vec(r, np.ones(D), n)
    bw = ch.beta_vec(r, wt.astype(float), n)
    bw2 = ch.beta_vec(r, wt.astype(float) ** 2, n)
    d = 2 ** n
    Om = np.einsum('q,qab->ab', o, P)
    Oeta = np.einsum('q,qab->ab', eta * o, P)
    Owt = np.einsum('q,qab->ab', wt * o, P)
    Rm = np.einsum('q,qab->ab', r, P) / d
    Rwt = np.einsum('q,qab->ab', wt * r, P) / d
    for k in ks:
        acc = np.zeros(4, dtype=complex)
        for _ in range(draws):
            V = np.eye(d, dtype=complex)
            for _ in range(k):
                V = L @ kron_all([haar2(rng) for _ in range(n)]) @ V
            VR = V @ Rm @ V.conj().T
            c = np.trace(Om @ VR)
            cN = np.trace(Oeta @ VR)
            dprime = np.trace(Owt @ VR)                     # first-order fingerprint after the block (cut s')
            dd = np.trace(Om @ V @ Rwt @ V.conj().T)        # before the block (cut s)
            acc += np.array([cN * np.conj(c), abs(c) ** 2, abs(cN - etabar * c) ** 2, abs(dprime - dd) ** 2])
        acc /= draws
        pred = [ch.chain_moment(aeta, b1, S, k), ch.chain_moment(a1, b1, S, k), ch.chain_moment(ares, b1, S, k),
                ch.chain_moment(aw2, b1, S, k) - 2 * ch.chain_moment(aw, bw, S, k) + ch.chain_moment(a1, bw2, S, k)]
        print(f'    n={n} k={k:>2}: MC/chain  E[cN c*] {acc[0].real / pred[0]:.3f}  E|c|^2 {acc[1].real / pred[1]:.3f}'
              f'  E|cN-eb c|^2 {acc[2].real / pred[2]:.3f}  E|d\'-d|^2 {acc[3].real / pred[3]:.3f}'
              f'   (ensemble response MC {acc[0].real / acc[1].real:.4f}, chain {pred[0] / pred[1]:.4f}, parity {etabar:.4f})')


if __name__ == '__main__':
    dense_check()
    trace_check()
    print('(3) Monte Carlo (ratios should be 1 within MC error)')
    mc_check(3, [1, 2, 4, 8], 20000)
    mc_check(4, [1, 2, 3, 6], 6000)
