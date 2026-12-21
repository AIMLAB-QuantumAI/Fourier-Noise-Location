"""Table 1 of the paper (Sec. 6): shots with the measured Gamma (Xi in the paper), depth D*(n) at which E|c_1|^2 (single Z0) reaches 2x its
floor, and the largest n separable for a budget N (typical circuit, middle segment, p = 0.05, K = 16, delta = 0.1)."""
import sys
from math import comb, log
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain as ch
from sep import moments, a0_readout, beta_analytic

p, K, delta = 0.05, 16, 0.1
gam_meas = {4: 4.88, 6: 8.08, 8: 8.93, 10: 10.32, 12: 13.37, 14: 14.32, 16: 16.33}  # maxima printed by gamma16.py (gamma16_out.txt)
old = pd.read_csv(HERE / 'sep_scale.csv')
rows = []
for n in range(4, 17, 2):
    S, pc = ch.build_S(n)
    W = pc.astype(float)
    D = 3 * n; j = D // 2
    bt = 3.0 ** (-pc / 2.0); bt[0] = 0.0
    c2t, sept, _ = moments(S, W, a0_readout(n, 'Z0'), bt, D)
    Nnec = 2 * (1 - 2 * delta) ** 2 / (K * p ** 2 * sept[j])
    r = old[old.n == n].iloc[0]
    G = gam_meas.get(n, log(K * 2 ** n))
    Nsuf_full = 2 * G / (delta * K * p ** 2 * r.sum_full)
    # depth at which E|c_1|^2 for Z0 reaches 2x the floor
    b1, _ = beta_analytic(n, 1)
    a0 = a0_readout(n, 'Z0')
    floor = 2.0 ** (-n) * comb(2 * n, n + 1) / ((4 ** n - (-2) ** n) / 2)
    v = b1.copy(); Dstar = None; prof = []
    for d in range(0, 4 * n + 1):
        val = float(a0 @ v); prof.append(val)
        if Dstar is None and val <= 2 * floor:
            Dstar = d
        v = S @ v
    rows.append(dict(n=n, s2_odd=r.sigma2_odd, s2_even=r.sigma2_even, c2_Z0=r.c2_Z0, c2_closed=r.c2_Z0_closed,
                     N_nec_Z0=Nnec, N_suf_Z0=r.N_suf_Z0, sum_full=r.sum_full, Gamma=G,
                     Gamma_measured=n in gam_meas, N_suf_full=Nsuf_full, Dstar=Dstar,
                     c2_D1=prof[1], c2_D3=prof[3], c2_floor=floor))
    print(f"n={n:>2} s2 {r.sigma2_odd:.3f}/{r.sigma2_even:.3f} | c2 {r.c2_Z0:.3e} ({r.c2_Z0_closed:.3e}) | N_nec {Nnec:.2e} "
          f"N_suf {r.N_suf_Z0:.2e} | full {r.sum_full:.3f} Gamma {G:.2f}{'' if n in gam_meas else ' (est)'} N_suf_full {Nsuf_full:.2e}"
          f" | D* {Dstar} (E|c|^2 at D=1: {prof[1]:.2e}, D=3: {prof[3]:.2e}, floor {floor:.2e})", flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / 'sep_final.csv', index=False)
for N in (1e4, 1e5, 1e6):
    nn = df[df.N_nec_Z0 <= N].n.max(); ns = df[df.N_suf_Z0 <= N].n.max()
    print(f'budget N={N:.0e}: single Z0 string, typical circuit: necessary bound already violated beyond n={nn}; '
          f'Prop. 3 guarantee holds up to n={ns}')
