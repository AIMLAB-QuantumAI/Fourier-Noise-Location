"""Location from the local record at large n: accuracy against shots, and the classical cost of the fingerprints.

Per circuit (family and noise as in lightcone.py, D layers, depolarizing p in one of the D+1 segments, known p,
noiseless background, K grid points, modes OMEGA):
  - fingerprints from the light-cone means, timed on one core (the classical cost of the method);
  - exact shot covariance of the n single-qubit outcomes (pairs within distance 2D);
  - accuracy of the least-squares estimate for every true segment and N on a log grid, Gaussian limit
    (gauss.acc_gauss, checked against exact sampling by validate_small.py);
  - separations Delta^2_{jk} and the shots per grid point that Proposition 3 guarantees.

Usage: python run_scale.py n D circuits seed0 nproc out.npz
"""
import os
import sys
import time
import numpy as np
from multiprocessing import Pool

import lightcone as lc
import gauss as ga

P, K = 0.05, 16
OMEGA = np.array([1, 2, 3, 4])
NS = np.unique(np.round(2 ** np.arange(0, 15.01, 0.25)).astype(int))      # 1 .. 32768


def one_circuit(args):
    n, D, seed = args
    xs = 2 * np.pi * np.arange(K) / K
    gates = lc.draw_gates(n, D, seed)
    t0 = time.perf_counter()
    m = lc.means(gates, n, D, xs, P)
    F = ga.fingerprints(m, xs, OMEGA)
    t_fp = time.perf_counter() - t0
    t0 = time.perf_counter()
    pc = lc.pair_corr(gates, n, D, xs, P)
    t_pc = time.perf_counter() - t0
    acc = ga.acc_gauss(m, pc, xs, OMEGA, NS)
    S = D + 1
    d2 = np.array([[np.sum(np.abs(F[s] - F[t]) ** 2) for t in range(S)] for s in range(S)])
    return dict(seed=seed, acc=acc, t_fp=t_fp, t_pc=t_pc, d2=d2, n_suff=ga.n_suff_prop3(m, xs, OMEGA, n, D))


if __name__ == '__main__':
    n, D, circuits, seed0, nproc = map(int, sys.argv[1:6])
    out = sys.argv[6]
    t0 = time.time()
    with Pool(nproc) as pool:
        res = pool.map(one_circuit, [(n, D, seed0 + c) for c in range(circuits)], chunksize=1)
    acc = np.array([r['acc'] for r in res])                     # (C, S, len(NS))
    np.savez(out, n=n, D=D, p=P, K=K, omega=OMEGA, Ns=NS, seeds=np.array([r['seed'] for r in res]),
             acc=acc, t_fp=np.array([r['t_fp'] for r in res]), t_pc=np.array([r['t_pc'] for r in res]),
             d2=np.array([r['d2'] for r in res]), n_suff=np.array([r['n_suff'] for r in res]),
             threads=os.environ.get('OMP_NUM_THREADS', ''))
    mean_acc = acc.mean(1)                                       # average over true segments
    n90 = [ga.n_at(a, NS) for a in mean_acc]
    print(f'n={n} D={D} circuits={circuits} ({time.time() - t0:.0f} s) -> {out}', flush=True)
    print(f'  N at 90% per circuit: median {np.median([v for v in n90 if v]):.0f}, '
          f'max {max(v for v in n90 if v):.0f}, missing {sum(v is None for v in n90)}')
    print(f'  fingerprint time per circuit (s): median {np.median([r["t_fp"] for r in res]):.2f}; '
          f'pair time median {np.median([r["t_pc"] for r in res]):.1f}')
