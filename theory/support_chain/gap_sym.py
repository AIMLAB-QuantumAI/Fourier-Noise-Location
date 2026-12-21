"""Gap of the support chain restricted to ring-symmetric vectors (dihedral group D_n: rotations + reflection).
When the Fourier vector at the cut before the layers is invariant under qubit permutations (same scalar on every qubit,
symmetric input), S^{k-1} beta stays D_n-invariant, so only the D_n-invariant block of S sets the decay.
lambda_sym(n) = largest |eigenvalue| other than 1 of that block, per parity sector.
"""
import sys
import time
import numpy as np
import scipy.sparse as sp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch


def dihedral_orbits(n):
    N = 2 ** n
    masks = np.arange(N, dtype=np.int64)
    bits = ((masks[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1)  # (N, n), column j = qubit j
    images = []
    for r in range(n):
        for refl in (False, True):
            perm = [(j + r) % n for j in range(n)]
            if refl:
                perm = [(-j + r) % n for j in range(n)]
            b2 = bits[:, perm]
            images.append((b2 * (1 << (n - 1 - np.arange(n)))[None, :]).sum(axis=1))
    rep = np.min(np.array(images), axis=0)
    uniq, lab = np.unique(rep, return_inverse=True)
    return lab, len(uniq)


def sym_basis(n, pc):
    lab, m = dihedral_orbits(n)
    N = 2 ** n
    P = sp.coo_matrix((np.ones(N), (np.arange(N), lab)), shape=(N, m)).tocsc()
    norms = np.sqrt(np.asarray(P.sum(axis=0)).ravel())
    P = P @ sp.diags(1 / norms)
    rep_pc = np.zeros(m, int)
    rep_pc[lab] = pc
    return P, rep_pc, lab


if __name__ == '__main__':
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    print(' n  sector  dim_sym  top |eig| in the D_n-invariant block      (full-sector lambda for comparison)')
    for n in range(3, nmax + 1):
        t0 = time.time()
        S, pc = ch.build_S(n)
        P, rpc, lab = sym_basis(n, pc)
        Ssym = (P.T @ S @ P).toarray()
        for name, par in (('odd', 1), ('even', 0)):
            idx = np.where((rpc % 2 == par) & (np.arange(len(rpc)) != lab[0]))[0]
            ev = np.linalg.eigvalsh(Ssym[np.ix_(idx, idx)])
            ev = np.array(sorted(ev, key=lambda v: -abs(v)))
            print(f'{n:>2} {name:>6} {len(idx):>8}   ' + ' '.join(f'{v:+.5f}' for v in ev[:4]), flush=True)
        print(f'    ({time.time() - t0:.1f} s)', flush=True)
