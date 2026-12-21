"""Support Markov chain for layers L (u_1 x ... x u_n), u_j from a single-qubit 2-design, L a CZ layer.

Second moments of the Pauli-transfer matrix B of k such layers reduce exactly to a (2^n)-state chain on supports:
    E[B_k (x) B_k] = A S^{k-1} P_K   (A = B(L) (x) B(L), P_K = single-qubit twirl projector),
where S = P_K A P_K written in the orthonormal basis e_S = 3^{-|S|/2} sum_{supp Q = S} Q (x) Q is
    S[S, S'] = 3^{-(|S|+|S'|)/2} #{Q' : supp Q' = S', supp(L Q' L) = S}.
S is symmetric and similar to the column-stochastic chain T = D S D^{-1}, D = diag(3^{|S|/2}).

Pauli strings are index-coded as in code/two_design.py: base-4 digits with qubit 0 most significant,
0 = I, 1 = X, 2 = Y, 3 = Z.  Supports are bit masks with bit (n-1-j) for qubit j (qubit 0 = most significant bit).
"""
import numpy as np
import scipy.sparse as sp

POP = None


def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    c = np.zeros_like(a)
    x = a.copy()
    while np.any(x):
        c += x & 1
        x >>= 1
    return c


def ring_edges(n):
    return [(j, (j + 1) % n) for j in range(n)]


def chain_edges(n):
    return [(j, j + 1) for j in range(n - 1)]


def bit(j, n):
    return 1 << (n - 1 - j)


def neighbor_masks(n, edges):
    nb = [0] * n
    for u, v in edges:
        nb[u] ^= bit(v, n)
        nb[v] ^= bit(u, n)
    return nb


def build_S(n, edges=None):
    """Return (S csr, popcounts) on all 2^n masks (mask 0 = identity, fixed)."""
    if edges is None:
        edges = ring_edges(n)
    nb = neighbor_masks(n, edges)
    a = np.zeros(1, np.int32)
    z = np.zeros(1, np.int32)
    tog = np.zeros(1, np.int32)
    cnt = np.zeros(1, np.int32)
    for j in range(n):
        b = bit(j, n)
        a = np.concatenate([a, a | b, a])
        z = np.concatenate([z, z, z | b])
        tog = np.concatenate([tog, tog ^ nb[j], tog])
        cnt = np.concatenate([cnt, cnt + 1, cnt])
    sp_ = a | z
    snew = a | ((sp_ ^ tog) & ~a)
    pc = popcount(np.arange(2 ** n))
    vals = (2.0 ** cnt.astype(np.float64)) * 3.0 ** (-(pc[snew] + pc[sp_]) / 2.0)
    S = sp.coo_matrix((vals, (snew, sp_)), shape=(2 ** n, 2 ** n)).tocsr()
    S.sum_duplicates()
    return S, pc


def sector_index(pc, parity):
    """Indices of nonempty masks with |S| of the given parity (1 = odd, 0 = even)."""
    idx = np.arange(len(pc))
    return idx[(pc % 2 == parity) & (idx > 0)]


def u_vector(pc, parity):
    """Fixed vector of the sector: u_S = 3^{|S|/2} / sqrt(N_pi)."""
    idx = sector_index(pc, parity)
    v = np.zeros(len(pc))
    v[idx] = 3.0 ** (pc[idx] / 2.0)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- Pauli bookkeeping (base-4 index)
def pauli_xz(n):
    """x and z masks for every Pauli index 0..4^n-1 (base-4 digit of qubit j at position n-1-j)."""
    idx = np.arange(4 ** n, dtype=np.int64)
    x = np.zeros_like(idx)
    z = np.zeros_like(idx)
    for j in range(n):
        dgt = (idx // 4 ** (n - 1 - j)) % 4
        b = bit(j, n)
        x |= np.where((dgt == 1) | (dgt == 2), b, 0)
        z |= np.where((dgt == 2) | (dgt == 3), b, 0)
    return x, z


def xz_to_index(x, z, n):
    idx = np.zeros_like(x)
    for j in range(n):
        b = bit(j, n)
        xb = (x & b) > 0
        zb = (z & b) > 0
        dgt = np.where(xb & ~zb, 1, np.where(xb & zb, 2, np.where(~xb & zb, 3, 0)))
        idx += dgt * 4 ** (n - 1 - j)
    return idx


def cz_image_support(n, edges=None):
    """For every Pauli index Q'', the support of L Q'' L (CZ layer: z ^= Gamma x)."""
    if edges is None:
        edges = ring_edges(n)
    nb = neighbor_masks(n, edges)
    x, z = pauli_xz(n)
    tog = np.zeros_like(x)
    for j in range(n):
        tog ^= np.where(x & bit(j, n), nb[j], 0)
    return x | (z ^ tog), x | z


def alpha_vec(o, f, n, edges=None):
    """alpha^{(f)}_S = 3^{-|S|/2} sum_{Q'': supp(L Q'' L) = S} f(Q'') o_{Q''}^2  (observable side, after the last ring)."""
    supL, _ = cz_image_support(n, edges)
    pc = popcount(np.arange(2 ** n))
    v = np.bincount(supL, weights=f * o ** 2, minlength=2 ** n)
    return v * 3.0 ** (-pc / 2.0)


def beta_vec(rhat, g, n):
    """beta^{(g)}_S = 3^{-|S|/2} sum_{supp P = S} g(P) |rhat_P|^2  (state side, before the first layer)."""
    x, z = pauli_xz(n)
    pc = popcount(np.arange(2 ** n))
    v = np.bincount(x | z, weights=g * np.abs(rhat) ** 2, minlength=2 ** n)
    return v * 3.0 ** (-pc / 2.0)


def weights(n):
    x, z = pauli_xz(n)
    return popcount(x | z)


def chain_moment(alpha, beta, S, k):
    """<alpha, S^{k-1} beta> for k >= 1 (identity mask 0 is ignored: callers pass traceless parts)."""
    v = beta.copy()
    for _ in range(k - 1):
        v = S @ v
    return float(alpha @ v)


def chain_moments_all(alpha, beta, S, kmax):
    out = []
    v = beta.copy()
    for k in range(1, kmax + 1):
        out.append(float(alpha @ v))
        v = S @ v
    return np.array(out)
