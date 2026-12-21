"""Exact k-layer ensemble responses for the trained single-encoding circuits (Sec. 5, "Scrambling layers").

For each seed: o = Pauli coefficients of O_c = T^dag M T (T = trained tail after E1), rhat_P(omega) of the product state
R_X(x)|0...0> on the K = 16 grid.  The chain gives, for k = 1..kmax rotation+CZ-ring layers between E1 and the channel,
    Rbar_k = <alpha^eta, S^{k-1} beta> / <alpha^1, S^{k-1} beta>   (exact),
the parity value etabar_pi (k -> infinity), and the bound
    |Rbar_k - etabar_pi| <= C1 lam^{k-1} / (1 - C2 lam^{k-1}),
    C1 = ||(alpha^eta - etabar alpha^1)_pi|| ||beta_perp|| / E_G|c|^2,  C2 = ||alpha^1_perp|| ||beta_perp|| / E_G|c|^2.
Compared with the Monte Carlo of code/results/two_design_n4.csv (setting B, 300 draws, bootstrap SE).
Also the relative RMS residual of a single draw, sqrt(E|cN - etabar c|^2 / E|c|^2) / etabar, at k layers and for a Haar layer.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'code'))
import chain as ch
import location_sweep as ls

RES = HERE.parents[1] / 'code' / 'results'
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.diag([1.0, -1.0]).astype(complex)
SIG = [I2, X2, Y2, Z2]


def pauli_coeffs(O, n):
    """o_Q = 2^-n Tr[Q O], base-4 index with qubit 0 most significant."""
    T = O.reshape([2] * (2 * n))
    order = []
    for j in range(n):
        order += [j, n + j]
    T = T.transpose(order).reshape([4] * n)  # combined index a_j*2 + b_j
    W = np.array([[s[b, a] for a in range(2) for b in range(2)] for s in SIG])  # W[q, a*2+b] = sigma_q[b, a]
    for j in range(n):
        T = np.moveaxis(np.tensordot(W, T, axes=([1], [j])), 0, j)
    return (T.reshape(-1) / 2 ** n)


def state_fourier(n, K):
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    e0 = np.array([1.0, 0.0], dtype=complex)
    v = []
    for x in xs:
        psi = ls.rx_np(x) @ e0
        rho = np.outer(psi, psi.conj())
        v.append(np.array([np.trace(s @ rho).real for s in SIG]))
    v = np.array(v)  # (K, 4)
    r = v[:, 0]
    for _ in range(n - 1):
        pass
    r = v.copy()
    for _ in range(n - 1):
        r = np.einsum('ka,kb->kab', r, v).reshape(K, -1)
    return np.fft.fft(r, axis=0) / K  # (K omega, 4^n)


def load_obs(seed, n):
    d = np.load(RES / f'model_single_enc_D3_n{n}_seed{seed}.npz')
    ops, _ = ls.circuit_ops('single_enc_D3', n)
    model = {'theta': d['theta'], 'w': d['w'], 'bias': float(d['bias']), 'subs': ls.z_subsets(n), 'ops': ops}
    M = ls.readout_matrix(model, n)
    U = np.eye(2 ** n, dtype=complex)
    for op in ops[1:]:
        U = ls.op_unitary(op, 0.0, model['theta'], n) @ U
    Oc = U.conj().T @ M @ U
    return pauli_coeffs(Oc, n).real


def run(n, seeds, kmax=12, p=0.05, gamma=0.025, K=16, omegas=(1, 2, 3, 4)):
    S, pc = ch.build_S(n)
    lam = {}
    for par in (0, 1):
        idx = ch.sector_index(pc, par)
        ev = np.linalg.eigvalsh(S[idx][:, idx].toarray()) if len(idx) <= 4096 else None
        ev = sorted(np.abs(ev))[::-1]
        lam[par] = ev[1]
    x, z = ch.pauli_xz(n)
    wt = ch.weights(n)
    nxy = ch.popcount(x)
    etas = {'depolarizing': (1 - p) ** wt, 'dephasing': (1 - 2 * gamma) ** nxy}
    rhat_all = state_fourier(n, K)
    rows = []
    for seed in seeds:
        o = load_obs(seed, n)
        o[0] = 0.0
        for om in omegas:
            rhat = rhat_all[om].copy()
            rhat[0] = 0.0
            par = om % 2
            # the mode lives in one sector at the cut before V (Corollary 2)
            leak = np.abs(rhat[(wt % 2) != par]).max()
            sec = (wt % 2 == par) & (wt > 0)
            beta = ch.beta_vec(rhat, np.ones(4 ** n), n)
            u = ch.u_vector(pc, par)
            bperp = beta - u * (u @ beta)
            msk = np.zeros(2 ** n, bool)
            msk[ch.sector_index(pc, par)] = True
            for name, eta in etas.items():
                eb = (eta[sec] * o[sec] ** 2).sum() / (o[sec] ** 2).sum()
                a1 = ch.alpha_vec(o, np.ones(4 ** n), n) * msk
                ae = ch.alpha_vec(o, eta, n) * msk
                ar = ch.alpha_vec(o, (eta - eb) ** 2, n) * msk
                EG = (u @ a1) * (u @ beta)
                a1perp = a1 - u * (u @ a1)
                C1 = np.linalg.norm(ae - eb * a1) * np.linalg.norm(bperp) / EG
                C2 = np.linalg.norm(a1perp) * np.linalg.norm(bperp) / EG
                num = ch.chain_moments_all(ae, beta, S, kmax)
                den = ch.chain_moments_all(a1, beta, S, kmax)
                res = ch.chain_moments_all(ar, beta, S, kmax)
                var_O = (((eta[sec] - eb) ** 2) * o[sec] ** 2).sum() / (o[sec] ** 2).sum()
                # Haar layer on all 2^n dims (setting A): 2-design value and residual
                tl = wt > 0
                eb2 = (eta[tl] * o[tl] ** 2).sum() / (o[tl] ** 2).sum()
                var2 = (((eta[tl] - eb2) ** 2) * o[tl] ** 2).sum() / (o[tl] ** 2).sum()
                for k in range(1, kmax + 1):
                    bound = C1 * lam[par] ** (k - 1) / (1 - C2 * lam[par] ** (k - 1)) if C2 * lam[par] ** (k - 1) < 1 else np.inf
                    rows.append(dict(n=n, seed=seed, omega=om, channel=name, k=k, exact=num[k - 1] / den[k - 1],
                                     parity=eb, dev=num[k - 1] / den[k - 1] - eb, bound=bound, C1=C1, C2=C2,
                                     lam=lam[par], leak=leak, rel_rms_res=np.sqrt(res[k - 1] / den[k - 1]) / eb,
                                     rel_rms_res_inf=np.sqrt(var_O) / eb, rel_rms_res_haar=np.sqrt(var2) / eb2,
                                     etabar_2design=eb2))
    return pd.DataFrame(rows), lam


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    df, lam = run(n, range(10))
    out = HERE / f'trained_exact_n{n}.csv'
    df.to_csv(out, index=False)
    print('lambda (even, odd):', {k: round(v, 5) for k, v in lam.items()}, '| max wrong-sector leak of rhat:', f"{df.leak.max():.1e}")
    if n == 4:
        mc = pd.read_csv(RES / 'two_design_n4.csv')
        mc = mc[mc.setting == 'B'][['seed', 'k', 'omega', 'channel', 'ens_ratio', 'ens_ratio_se', 'absratio_std', 'pred']]
        m = df.merge(mc, on=['seed', 'k', 'omega', 'channel'])
        m['z'] = (m.ens_ratio - m.exact) / m.ens_ratio_se
        for name in ('depolarizing', 'dephasing'):
            s = m[m.channel == name]
            print(f'[{name}] MC vs exact over {len(s)} (seed, omega, k): |z| median {s.z.abs().median():.2f}, '
                  f'95th pct {s.z.abs().quantile(0.95):.2f}, max {s.z.abs().max():.2f};  max |MC-exact| {np.abs(s.ens_ratio - s.exact).max():.4f}')
            g = s.groupby('k').agg(max_dev_exact=('dev', lambda v: np.abs(v).max()),
                                   max_dev_mc=('ens_ratio', lambda v: 0), bound_max=('bound', 'max'),
                                   bound_min=('bound', 'min'))
            g['max_dev_mc'] = s.assign(d=(s.ens_ratio - s.parity).abs()).groupby('k').d.max()
            print(g.round(4).to_string())
    print('C1 range', df.C1.min().round(3), df.C1.max().round(3), '| C2 range', df.C2.min().round(3), df.C2.max().round(3))
    print('bound holds everywhere:', bool((df.dev.abs() <= df.bound + 1e-12).all()))
    s = df[df.k == df.k.max()]
    for name in ('depolarizing', 'dephasing'):
        t = s[s.channel == name]
        print(f'[{name}] relative RMS single-draw residual: k={df.k.max()} median {t.rel_rms_res.median():.3f} '
              f'(range {t.rel_rms_res.min():.3f}-{t.rel_rms_res.max():.3f}); k->inf median {t.rel_rms_res_inf.median():.3f}; '
              f'Haar layer median {t.rel_rms_res_haar.median():.3f}')
