"""Location accuracy of the least-squares estimate from the local record, in the Gaussian limit of the shot noise.

With N shots at each of the K grid points, the n single-qubit averages at x_i have mean m[s*, i, :] and covariance
C_i / N, where C_i is the exact covariance of one shot (banded: qubits more than 2D apart are independent).
The estimate is s_hat = argmin_s sum_{q, omega} |c_hat_{q, omega} - F^s_{q, omega}|^2 (known strength).
With c_hat = F^{s*} + eps, G_s - G_{s*} = Delta^2_s + Y_s with Y_s = 2 Re sum conj(eps) (F^{s*} - F^s), which is
linear in the shot noise. So s_hat = s* exactly when Y_s > -Delta^2_s for every s != s*, and in the Gaussian limit
Y ~ N(0, Sigma_Y / N): the probability is a multivariate normal CDF.
"""
import numpy as np
from scipy.stats import multivariate_normal


def fingerprints(m, xs, omega):
    """m (S, K, n) -> F (S, n, |Omega|), F = (1/K) sum_i m_i exp(-i omega x_i)."""
    E = np.exp(-1j * np.outer(omega, xs)) / len(xs)
    return np.einsum('wk,skq->sqw', E, m)


def shot_cov_terms(m, pc, st):
    """Variances (K, n) and covariances cov[d-1] (K, n) of Z_q and Z_{q+d} for true segment st."""
    mm = m[st]                                            # (K, n)
    var = 1.0 - mm ** 2
    cov = [pc[st, :, :, d - 1] - mm * np.roll(mm, -d, axis=1) for d in range(1, pc.shape[-1] + 1)]
    return var, cov


def proj_stats(m, pc, xs, omega, st):
    """Delta^2_s and Sigma_Y (per shot and grid point, i.e. for N = 1) for true segment st."""
    S, K, n = m.shape
    F = fingerprints(m, xs, omega)
    others = [s for s in range(S) if s != st]
    g = F[st][None] - F[others]                                            # (R, n, W)
    d2 = np.sum(np.abs(g) ** 2, axis=(1, 2))                               # (R,)
    a = (2.0 / K) * np.real(np.einsum('kw,rqw->rqk', np.exp(1j * np.outer(xs, omega)), g))   # (R, n, K)
    var, cov = shot_cov_terms(m, pc, st)
    sig = np.einsum('rqk,sqk,kq->rs', a, a, var)
    for d, c in enumerate(cov, start=1):
        ash = np.roll(a, -d, axis=1)                                       # a[:, q + d, :]
        t = np.einsum('rqk,sqk,kq->rs', a, ash, c)
        sig += t + t.T
    return d2, sig, others


def acc_gauss(m, pc, xs, omega, Ns):
    """P(s_hat = s* | s*, N) for every true segment and N: (S, len(Ns))."""
    S = m.shape[0]
    out = np.zeros((S, len(Ns)))
    for st in range(S):
        d2, sig, _ = proj_stats(m, pc, xs, omega, st)
        sig = sig + 1e-15 * np.trace(sig) * np.eye(len(d2))
        for a, N in enumerate(Ns):
            out[st, a] = multivariate_normal(mean=np.zeros(len(d2)), cov=sig / N).cdf(d2)
    return out


def acc_gauss_sampled(m, pc, xs, omega, Ns, reps, rng):
    """Same accuracy from explicit Gaussian draws of the n single-qubit averages (cross-check of acc_gauss)."""
    S, K, n = m.shape
    F = fingerprints(m, xs, omega)
    E = np.exp(-1j * np.outer(omega, xs)) / K
    out = np.zeros((S, len(Ns)))
    for st in range(S):
        var, cov = shot_cov_terms(m, pc, st)
        Ls = []
        for i in range(K):
            C = np.diag(var[i])
            for d, c in enumerate(cov, start=1):
                idx = np.arange(n)
                C[idx, (idx + d) % n] += c[i]
                C[(idx + d) % n, idx] += c[i]
            w, V = np.linalg.eigh(C)
            Ls.append(V * np.sqrt(np.clip(w, 0, None)))
        for a, N in enumerate(Ns):
            zhat = np.stack([m[st, i][None] + rng.normal(size=(reps, n)) @ Ls[i].T / np.sqrt(N)
                             for i in range(K)], axis=1)                    # (reps, K, n)
            chat = np.einsum('wk,rkq->rqw', E, zhat)
            G = np.sum(np.abs(chat[:, None] - F[None]) ** 2, axis=(2, 3))   # (reps, S)
            out[st, a] = np.mean(np.argmin(G, axis=1) == st)
    return out


def n_suff_prop3(m, xs, omega, n, D, delta=0.1):
    """Shots per grid point that Proposition 3 guarantees for the local record (n_S = n strings, e = 0)."""
    F = fingerprints(m, xs, omega)
    S = F.shape[0]
    d2 = np.array([[np.sum(np.abs(F[s] - F[t]) ** 2) for t in range(S)] for s in range(S)])
    off = ~np.eye(S, dtype=bool)
    return 4 * n * np.log(max(D, 2) / delta) / d2[off].min() / len(xs)


def n_at(acc_curve, Ns, level=0.9):
    """Smallest N (log-interpolated) at which the curve reaches the level; None if it never does."""
    acc_curve = np.asarray(acc_curve)
    if acc_curve[0] >= level:
        return float(Ns[0])
    for a in range(1, len(Ns)):
        if acc_curve[a] >= level:
            lo, hi = np.log(Ns[a - 1]), np.log(Ns[a])
            f = (level - acc_curve[a - 1]) / (acc_curve[a] - acc_curve[a - 1])
            return float(np.exp(lo + f * (hi - lo)))
    return None
