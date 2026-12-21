"""Statistics of the local-record separation over random circuits (output of local_mc.py).

For every pair of segments (s,t): s_q = sum_omega |F^s_{q,omega} - F^t_{q,omega}|^2, Delta^2 = sum_q s_q.
Per-circuit sufficient total shots from Proposition 4 with n_S = n strings and e = 0:
    KN_suff(U) = 4 n ln(D/delta) / min_{pairs} Delta^2(U)   (error <= delta for every true segment).
Usage: python mc_stats.py mc/n*_D*.npz
"""
import sys
import json
import numpy as np

ex = json.load(open(str(__import__('pathlib').Path(__file__).resolve().parent / 'local_exact.json')))
MU = {r['D']: np.array(r['M']) for r in ex['rows']}
DELTA = 0.1

rows = []
for path in sorted(sys.argv[1:], key=lambda s: (int(s.split('_D')[1].split('.')[0]), int(s.split('/n')[1].split('_')[0]))):
    d = np.load(path)
    C, n, D = d['C'], int(d['n']), int(d['D'])
    draws = C.shape[0]
    M = MU[D]
    pairs = [(s, t) for s in range(D + 1) for t in range(s + 1, D + 1)]
    rel = []                     # Delta^2 / (n mu_st) per circuit and pair
    d2 = []
    pooled = {}
    for (s, t) in pairs:
        sq = (np.abs(C[:, :, s, :] - C[:, :, t, :]) ** 2).sum(-1)       # (draws, n)
        d2.append(sq.sum(1))
        rel.append(sq.sum(1) / (n * M[s, t]))
        pooled[(s, t)] = sq
    rel = np.array(rel)          # (pairs, draws)
    d2 = np.array(d2)
    worst_rel = rel.min(0)       # per circuit, worst pair relative to its mean
    kn = 4 * n * np.log(max(D, 2) / DELTA) / d2.min(0)
    # per-qubit moments of the worst-mean pair (the pair with the smallest exact mean)
    off = [(s, t) for (s, t) in pairs]
    smin = min(off, key=lambda st: M[st])
    sq = pooled[smin]
    m1, m2 = sq.mean(), (sq ** 2).mean()
    rho = m2 / m1 ** 2
    v = sq - m1
    acf = [float((v * np.roll(v, -k, axis=1)).mean() / (v * v).mean()) for k in range(0, 2 * D + 3)]
    chi = 2 * D + 1
    maurer = chi * np.exp(-(n // chi) / (8 * rho))
    row = dict(n=n, D=D, draws=draws, mean_rel=float(rel.mean()), sd_rel_minpair=float(rel[pairs.index(smin)].std()),
               worst_rel_q01=float(np.quantile(worst_rel, 0.01)), worst_rel_min=float(worst_rel.min()),
               frac_below_half=float((worst_rel < 0.5).mean()), rho=float(rho), acf=acf, maurer=float(maurer),
               kn_med=float(np.median(kn)), kn_q90=float(np.quantile(kn, 0.9)), kn_max=float(kn.max()),
               mc_over_exact=float(m1 / M[smin]), minpair=smin)
    rows.append(row)
    print(f"D={D} n={n:>4} draws={draws}: E s_q/mu (pair {smin}) = {m1/M[smin]:.3f} | Delta^2/(n mu) worst pair: "
          f"q01 {row['worst_rel_q01']:.3f} min {row['worst_rel_min']:.3f} frac<1/2 {row['frac_below_half']:.3f} | "
          f"sd(min pair) {row['sd_rel_minpair']:.3f} | rho {rho:.2f} | Maurer {maurer:.2e} | "
          f"KN_suff med {row['kn_med']:.2e} q90 {row['kn_q90']:.2e} max {row['kn_max']:.2e} | "
          f"acf " + ' '.join(f'{a:.2f}' for a in acf), flush=True)
json.dump(rows, open(str(__import__('pathlib').Path(__file__).resolve().parent / 'mc_stats.json'), 'w'), indent=1)
