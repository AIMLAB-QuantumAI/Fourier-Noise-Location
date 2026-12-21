"""Gap of the support chain: lambda_pi(n) = largest |eigenvalue| of S in sector pi other than the fixed one.
CZ ring (parity sectors odd / even) for n = 3..nmax; open CZ chain (no parity conservation, one sector) for contrast.
Also the eigenvalue list near the top, to see which excitation sets the gap.
"""
import sys
import time
import numpy as np
import scipy.sparse.linalg as sla
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch

nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def top_eigs(M, k=6):
    if M.shape[0] <= 2048:
        ev = np.linalg.eigvalsh(M.toarray())
    else:
        ev = sla.eigsh(M, k=k, which='LM', return_eigenvectors=False, tol=1e-10)
    ev = np.array(sorted(ev, key=lambda v: -abs(v)))
    return ev


print('n  sector  dim   top |eigenvalues| (first = fixed vector)')
for n in range(3, nmax + 1):
    t0 = time.time()
    S, pc = ch.build_S(n)
    res = {}
    for name, par in (('odd', 1), ('even', 0)):
        idx = ch.sector_index(pc, par)
        M = S[idx][:, idx]
        ev = top_eigs(M)
        res[name] = ev
        print(f'{n:>2} {name:>5} {len(idx):>7}  ' + ' '.join(f'{v:+.5f}' for v in ev[:5]), flush=True)
    # open chain: one sector (all nonempty supports)
    Sc, _ = ch.build_S(n, ch.chain_edges(n))
    idx = np.arange(1, 2 ** n)
    evc = top_eigs(Sc[idx][:, idx])
    print(f'{n:>2} chain {len(idx):>7}  ' + ' '.join(f'{v:+.5f}' for v in evc[:5]) + f'   ({time.time() - t0:.1f} s)', flush=True)
