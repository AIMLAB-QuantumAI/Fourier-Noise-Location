"""Separation of first-order fingerprints between segments in random rotation + CZ-ring circuits.

Family: |0..0>, E1 = R_X(x) on every qubit, then D layers (Haar single-qubit gates, CZ ring), then a Haar single-qubit
layer and a Z-string readout.  Segment j = cuts after ring j (j = 0: before ring 1).  First-order fingerprint
d_j(omega) = sum_Q wt(Q) o_Q rhat_Q(omega) at a cut of segment j.  In the e-basis of the support chain:
    E|c|^2                 = <a0| S^D |beta>
    E[d_a conj d_b] (a>=b) = <a0| S^{D-a} W S^{a-b} W S^b |beta>
    E|d_{j+1} - d_j|^2     = <a0| S^{D-j-1} [W,[W,S]] S^j |beta>
with a0_S = 3^{-|S|/2} sum_{supp Q = S} o_Q^2 (readout twirled by the last single-qubit layer), W = diag(|S|).
Deep limit: E|d_{j+1}-d_j|^2 / E|c|^2 -> E_pi[(wt(L Q L) - wt(Q))^2] for Q uniform in the sector (= 2<Wu,(1-S)Wu>).

Modes: check  - Monte Carlo of the formulas at n = 4 (D = 3) and n = 6 (D = 4), random circuits, readout Z_0 and full record
       scale  - exact values vs n and depth
"""
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain as ch
from apply_trained import state_fourier, SIG


def beta_mode(n, omega, K):
    rh = state_fourier(n, K)[omega].copy()
    rh[0] = 0
    return ch.beta_vec(rh, np.ones(4 ** n), n), rh


def a0_readout(n, kind):
    pc = ch.popcount(np.arange(2 ** n))
    a = np.zeros(2 ** n)
    if kind == 'Z0':                      # single local string Z on qubit 0
        a[ch.bit(0, n)] = 3.0 ** (-0.5)
    elif kind == 'Zall':                  # global string Z...Z
        a[2 ** n - 1] = 3.0 ** (-n / 2)
    elif kind == 'full':                  # all 2^n - 1 Z strings (full measurement record, summed)
        a[1:] = 3.0 ** (-pc[1:] / 2.0)
    return a


def moments(S, W, a0, beta, D):
    """Return E|c|^2, list E|d_{j+1}-d_j|^2 (j = 0..D-1), and the matrix G[a,b] = E[d_a conj d_b]."""
    # forward vectors f_j = S^j beta, backward b_j = (S^{D-j})^T a0 = S^{D-j} a0 (S symmetric)
    f = [beta]
    for _ in range(D):
        f.append(S @ f[-1])
    bwd = [None] * (D + 1)
    bwd[D] = a0.copy()
    for j in range(D - 1, -1, -1):
        bwd[j] = S @ bwd[j + 1]
    c2 = float(a0 @ f[D])
    G = np.zeros((D + 1, D + 1))
    for b in range(D + 1):
        v = W * f[b]
        for a in range(b, D + 1):
            if a == b:
                G[a, a] = float(bwd[a] @ (W * W * f[a]))
            else:
                G[a, b] = G[b, a] = float(bwd[a] @ (W * v))
            v = S @ v if a < D else v
    sep = [G[j + 1, j + 1] + G[j, j] - 2 * G[j + 1, j] for j in range(D)]
    return c2, np.array(sep), G


def dirichlet_weight(S, W, pc, par):
    u = ch.u_vector(pc, par)
    wu = W * u
    return 2 * float(wu @ wu - wu @ (S @ wu))


# ------------------------------------------------------------------ Monte Carlo check
def haar2(rng):
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def kron_all(ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out


def cz_ring_diag(n):
    idx = np.arange(2 ** n)
    dg = np.ones(2 ** n)
    for (u, v) in ch.ring_edges(n):
        dg *= np.where(((idx >> (n - 1 - u)) & 1) & ((idx >> (n - 1 - v)) & 1), -1.0, 1.0)
    return dg


def weight_op_expect(rho, O, n):
    """sum_Q wt(Q) o_Q r_Q = sum_j (Tr[O rho] - Tr[O D_j(rho)]), D_j = full depolarization of qubit j."""
    tot = 0.0
    base = np.trace(O @ rho)
    for j in range(n):
        T = rho.reshape([2] * (2 * n))
        tr = np.trace(T, axis1=j, axis2=n + j)
        # Tr[O (I/2_j x tr)] = Tr[(Tr_j O)/2 tr]
        To = O.reshape([2] * (2 * n))
        oj = np.trace(To, axis1=j, axis2=n + j) / 2
        tot += base - np.sum(oj.reshape(2 ** (n - 1), 2 ** (n - 1)).T * tr.reshape(2 ** (n - 1), 2 ** (n - 1)))
    return tot


def mc_check(n, D, draws, K, omegas, rng):
    S, pc = ch.build_S(n)
    W = pc.astype(float)
    xs = np.linspace(0, 2 * np.pi, K, endpoint=False)
    e0 = np.array([1.0, 0.0], dtype=complex)
    rx = lambda t: np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])
    psis = np.array([kron_all([(rx(x) @ e0).reshape(2, 1)] * n).ravel() for x in xs])
    cz = cz_ring_diag(n)
    idx = np.arange(2 ** n)
    zdiag = {}
    for T in range(1, 2 ** n):
        par = np.zeros(2 ** n, int)
        for j in range(n):
            if T & ch.bit(j, n):
                par ^= (idx >> (n - 1 - j)) & 1
        zdiag[T] = 1.0 - 2.0 * par
    readouts = {'Z0': [ch.bit(0, n)], 'full': list(range(1, 2 ** n))}
    acc = {r: {om: {'c2': 0.0, 'G': np.zeros((D + 1, D + 1))} for om in omegas} for r in readouts}
    for _ in range(draws):
        Us = [kron_all([haar2(rng) for _ in range(n)]) for _ in range(D + 1)]  # rotations R1..RD, R_final
        # states at segment cuts j = 0..D (after ring j; j = 0 after E1) for every x
        states = []
        st = psis.copy()
        states.append(st.copy())
        for l in range(D):
            st = (st @ Us[l].T) * cz[None, :]
            states.append(st.copy())
        Uf = Us[D]
        # Heisenberg observables at cut j: O_j = Ubar_j^dag Z_T Ubar_j, Ubar_j = everything after cut j
        for rname, Ts in readouts.items():
            for T in Ts:
                Z = np.diag(zdiag[T]).astype(complex)
                Oj = [None] * (D + 1)
                O = Uf.conj().T @ Z @ Uf
                Oj[D] = O
                for l in range(D - 1, -1, -1):
                    # from cut l to cut l+1: R_{l+1} then ring
                    O = Us[l].conj().T @ (cz[:, None] * O * cz[None, :]) @ Us[l]
                    Oj[l] = O
                # d_j(x) and c(x) on the grid
                dvals = np.zeros((D + 1, K), complex)
                cvals = np.zeros(K, complex)
                for ix in range(K):
                    for j in range(D + 1):
                        psi = states[j][ix]
                        rho = np.outer(psi, psi.conj())
                        dvals[j, ix] = weight_op_expect(rho, Oj[j], n)
                    psi = states[D][ix]
                    cvals[ix] = psi.conj() @ Oj[D] @ psi
                dh = np.fft.fft(dvals, axis=1) / K
                chh = np.fft.fft(cvals) / K
                for om in omegas:
                    v = dh[:, om]
                    acc[rname][om]['G'] += np.real(np.outer(v, v.conj()))
                    acc[rname][om]['c2'] += abs(chh[om]) ** 2
    print(f'  n={n} D={D} draws={draws}')
    for rname in readouts:
        a0 = a0_readout(n, rname)
        for om in omegas:
            beta, _ = beta_mode(n, om, K)
            c2, sep, G = moments(S, W, a0, beta, D)
            mcG = acc[rname][om]['G'] / draws
            mcc2 = acc[rname][om]['c2'] / draws
            mcsep = [mcG[j + 1, j + 1] + mcG[j, j] - 2 * mcG[j + 1, j] for j in range(D)]
            print(f'    {rname:>4} omega={om}: E|c|^2 MC/chain {mcc2 / c2:.3f};  E|d_(j+1)-d_j|^2 MC/chain by j: '
                  + ' '.join(f'{m / s:.3f}' for m, s in zip(mcsep, sep)) + '   |  chain sep/E|c|^2: '
                  + ' '.join(f'{s / c2:.3f}' for s in sep))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'check'
    rng = np.random.default_rng(1216)
    if mode == 'check':
        t0 = time.time()
        mc_check(4, 3, 400, 16, (1, 2, 3, 4), rng)
        print(f'  ({time.time() - t0:.0f} s)', flush=True)
        mc_check(6, 3, 60, 16, (1, 2), rng)
        print(f'  ({time.time() - t0:.0f} s)', flush=True)


# ------------------------------------------------------------------ exact scaling (no aliasing: continuous Fourier transform)
def beta_analytic(n, omega):
    """beta_S for R_X(x)|0> on every qubit: depends on |S| only.
    Strings with support S carry letters Y (a sites, Bloch -sin x) or Z (s-a sites, cos x); X gives 0."""
    Kf = 8 * (n + 2)
    xs = np.linspace(0, 2 * np.pi, Kf, endpoint=False)
    per_s = np.zeros(n + 1)
    for s in range(1, n + 1):
        tot = 0.0
        for a in range(s + 1):
            f = (-np.sin(xs)) ** a * np.cos(xs) ** (s - a)
            co = np.fft.fft(f)[omega] / Kf
            tot += comb(s, a) * abs(co) ** 2
        per_s[s] = tot
    pc = ch.popcount(np.arange(2 ** n))
    beta = per_s[pc] * 3.0 ** (-pc / 2.0)
    beta[0] = 0.0
    return beta, per_s


def scale(nlist, p=0.05, K=16, delta=0.1, Omega=(1, 2, 3, 4)):
    print('deep-circuit limits (D = 3n layers, middle segment j = D/2)')
    print(' n | sigma2_odd sigma2_even n/4 | E|c_1|^2 Z0  closed-form | sep/E|c|^2 at j=D/2 (Z0, w=1) | '
          'N_nec Z0  N_suf Z0 | sum_T E|c_T,1|^2 (full)  N_suf full (Gamma=ln(K 2^n))', flush=True)
    rows = []
    for n in nlist:
        S, pc = ch.build_S(n)
        W = pc.astype(float)
        s2 = {par: dirichlet_weight(S, W, pc, par) for par in (1, 0)}
        D = 3 * n
        j = D // 2
        out = {'n': n, 'sigma2_odd': s2[1], 'sigma2_even': s2[0]}
        sumsep = {'Z0': 0.0, 'full': 0.0}
        sepfull_per = {}
        for om in Omega:
            beta, per_s = beta_analytic(n, om)
            norm_r = (per_s[pc] ).sum()  # sum_P |rhat_P|^2  (per_s already summed over strings of support S)
            for rname in ('Z0', 'full'):
                a0 = a0_readout(n, rname)
                if rname == 'Z0' and om % 2 == 0:
                    continue  # parity forbids it
                c2, sep, _ = moments(S, W, a0, beta, D)
                sumsep[rname] += sep[j]
                if om == 1:
                    out[f'c2_{rname}'] = c2
                    out[f'ratio_{rname}'] = sep[j] / c2
                    if rname == 'Z0':
                        par = 1
                        Npi = (4 ** n - (-2) ** n) / 2
                        out['c2_Z0_closed'] = norm_r / 2 / Npi * 2  # placeholder, replaced below
                        # closed form: sum_{P in odd sector} |rhat_P|^2 / N_odd, all of mode 1 lies in the odd sector
                        out['c2_Z0_closed'] = 2.0 ** (-n) * comb(2 * n, n + 1) / Npi
        # shots (single readout string: delta g = 2; Prop. 3 sufficient with |H \ H*| = 1, necessary two-point bound)
        out['N_nec_Z0'] = 2 * (1 - 2 * delta) ** 2 / (K * p ** 2 * 2 * sumsep['Z0'])
        out['N_suf_Z0'] = 4 * np.log(1 / delta) / (K * p ** 2 * sumsep['Z0'])
        Gam = np.log(K * 2 ** n)
        out['sum_full'] = sumsep['full']
        out['N_suf_full'] = 2 * Gam / (delta * K * p ** 2 * sumsep['full'])
        rows.append(out)
        print(f"{n:>2} | {s2[1]:.3f} {s2[0]:.3f} {n / 4:.2f} | {out['c2_Z0']:.3e} {out['c2_Z0_closed']:.3e} | "
              f"{out['ratio_Z0']:.3f} | {out['N_nec_Z0']:.2e} {out['N_suf_Z0']:.2e} | {out['c2_full']:.3f} "
              f"{out['N_suf_full']:.2e}", flush=True)
    return rows


def depth_profile(n, D, om=1, rname='Z0'):
    S, pc = ch.build_S(n)
    W = pc.astype(float)
    beta, _ = beta_analytic(n, om)
    a0 = a0_readout(n, rname)
    c2, sep, _ = moments(S, W, a0, beta, D)
    s2 = dirichlet_weight(S, W, pc, om % 2)
    return c2, sep, s2


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'scale':
    import pandas as pd
    rows = scale(list(range(4, 17, 2)))
    pd.DataFrame(rows).to_csv(HERE / 'sep_scale.csv', index=False)
    for n in (8, 12):
        for rname in ('Z0', 'full'):
            c2, sep, s2 = depth_profile(n, 3 * n, 1, rname)
            print(f'depth profile n={n} D={3 * n} {rname} w=1: E|c|^2={c2:.3e}, sep_j/E|c|^2 (sigma2={s2:.3f}) for j=0..D-1:')
            print('   ' + ' '.join(f'{v / c2:.2f}' for v in sep))
