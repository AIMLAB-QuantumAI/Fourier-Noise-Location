"""Single draw: residual cN - etabar c relative to its exact RMS, and the tail of the ratio R = cN/c.
Trained n = 4 circuits, k = 12 rotation+ring layers (deep), depolarizing p = 0.05, 2000 draws per (seed, omega).
Rigorous: Pr[|cN - etabar c| >= t eps_k] <= 1/t^2 (Chebyshev), eps_k^2 = E|cN - etabar c|^2 from the chain.
Observed: tail of |R - etabar| / (eps_k / sqrt(E|c|^2)) against the complex-Gaussian-ratio law 1/(1+t^2)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / 'code'))
import chain as ch
from apply_trained import load_obs, state_fourier
from check_chain import kron_all, haar2, cz_ring, pauli_mats

rng = np.random.default_rng(7)
n, K, p, k, draws = 4, 16, 0.05, 12, 2000
S, pc = ch.build_S(n)
P = pauli_mats(n); wt = ch.weights(n); eta = (1 - p) ** wt
rh_all = state_fourier(n, K)
L = cz_ring(n)
ts = np.array([0.5, 1, 2, 3, 5, 10])
tail_res, tail_ratio, cheb = [], [], []
for seed in range(10):
    o = load_obs(seed, n); o[0] = 0
    Om = np.einsum('q,qab->ab', o, P); Oe = np.einsum('q,qab->ab', eta * o, P)
    Vs = []
    for _ in range(draws):
        V = np.eye(16, dtype=complex)
        for _ in range(k):
            V = L @ kron_all([haar2(rng) for _ in range(n)]) @ V
        Vs.append(V)
    for om in (1, 2, 3, 4):
        rh = rh_all[om].copy(); rh[0] = 0
        par = om % 2; sec = (wt % 2 == par) & (wt > 0)
        eb = (eta[sec] * o[sec] ** 2).sum() / (o[sec] ** 2).sum()
        beta = ch.beta_vec(rh, np.ones(256), n)
        e2 = ch.chain_moment(ch.alpha_vec(o, (eta - eb) ** 2, n), beta, S, k)
        c2 = ch.chain_moment(ch.alpha_vec(o, np.ones(256), n), beta, S, k)
        R = np.einsum('q,qab->ab', rh, P) / 16
        cs = np.array([np.trace(Om @ V @ R @ V.conj().T) for V in Vs])
        cNs = np.array([np.trace(Oe @ V @ R @ V.conj().T) for V in Vs])
        res = np.abs(cNs - eb * cs) / np.sqrt(e2)
        x = np.abs(cNs / cs - eb) / (np.sqrt(e2 / c2))
        tail_res.append([(res >= t).mean() for t in ts])
        tail_ratio.append([(x >= t).mean() for t in ts])
tail_res = np.array(tail_res); tail_ratio = np.array(tail_ratio)
print('t                      ', ts)
print('Pr[|res|>=t eps] mean  ', tail_res.mean(0).round(4), ' max', tail_res.max(0).round(4))
print('Chebyshev bound 1/t^2  ', np.minimum(1, 1 / ts ** 2).round(4))
print('Pr[|R-eb|>=t eps/rms c]', tail_ratio.mean(0).round(4), ' (40 seed-mode pairs)')
print('complex-Gauss 1/(1+t^2)', (1 / (1 + ts ** 2)).round(4))
print('real-Gauss ratio 1-2/pi*atan(t)', (1 - 2 / np.pi * np.arctan(ts)).round(4))
