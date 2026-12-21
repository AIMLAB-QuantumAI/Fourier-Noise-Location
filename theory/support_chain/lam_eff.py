"""Effective decay rate for the scalar R_X encoding from |0..0>: largest |eigenvalue| < 1 of S whose eigenvector overlaps
beta (mode omega = 1 for the odd sector, omega = 2 for the even sector), in the dihedral-symmetric basis."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch
from gap_sym import sym_basis
from sep import beta_analytic
for n in range(4, 17):
    S, pc = ch.build_S(n); P, rpc, lab = sym_basis(n, pc); Ss = (P.T @ S @ P).toarray()
    out = []
    for par, om in ((1, 1), (0, 2)):
        idx = np.where((rpc % 2 == par) & (np.arange(len(rpc)) != lab[0]))[0]
        w, v = np.linalg.eigh(Ss[np.ix_(idx, idx)])
        b, _ = beta_analytic(n, om); bs = (P.T @ b)[idx]; bs /= np.linalg.norm(bs)
        ov = (v.T @ bs) ** 2
        keep = (np.abs(w) < 1 - 1e-9) & (ov > 1e-12)
        lam_full = np.sort(np.abs(w[np.abs(w) < 1 - 1e-9]))[-1]
        out.append(f'{"odd" if par else "even"}: lam_eff {np.abs(w[keep]).max():.4f} (sector lam {lam_full:.4f})')
    print(f'n={n:>2}  ' + ' | '.join(out), flush=True)
