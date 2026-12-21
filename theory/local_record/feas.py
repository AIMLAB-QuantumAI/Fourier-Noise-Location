"""Feasibility check: local-window record separation between adjacent segments in shallow ring circuits.
Circuit: |0..0> -> RX(x) on all -> D x [Haar 1q on all, CZ ring] -> Haar 1q on all -> Z-basis readout.
Segment j: depolarizing (all qubits) right after the j-th CZ ring (j=0: right after the encoding).
First order in p: D_j(b) = (1/4) sum_{i,sigma} [P_{j,i,sigma}(b) - P_0(b)]. Delta = D_{j+1} - D_j.
Window W_i = qubits i-D..i+D (w = 2D+1). s_i = ||marginal_W(Delta)||_2^2 ; S = sum_i s_i.
Also the full-record value R = 2^n ||Delta||_2^2.
"""
import numpy as np, sys, time
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1)

def haar2():
    z = (rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)))/np.sqrt(2)
    q, r = np.linalg.qr(z); d = np.diag(r); return q * (d/np.abs(d))

def apply1(psi, U, j, n):
    psi = psi.reshape((2**j, 2, 2**(n-j-1)))
    return np.einsum('ab,ibk->iak', U, psi).reshape(-1)

def czdiag(n):
    idx = np.arange(2**n); bits = [(idx >> (n-1-q)) & 1 for q in range(n)]
    s = np.zeros(2**n, dtype=int)
    for q in range(n): s += bits[q] & bits[(q+1) % n]
    return (-1.0)**s

PAUL = {'X': np.array([[0,1],[1,0]],complex), 'Y': np.array([[0,-1j],[1j,0]]), 'Z': np.diag([1.,-1.]).astype(complex)}

def run(n, D, x, gates, fin, cz, cut=None, ins=None):
    psi = np.zeros(2**n, complex); psi[0] = 1
    rx = np.array([[np.cos(x/2), -1j*np.sin(x/2)], [-1j*np.sin(x/2), np.cos(x/2)]])
    for q in range(n): psi = apply1(psi, rx, q, n)
    if cut == 0:
        psi = apply1(psi, PAUL[ins[1]], ins[0], n)
    for l in range(D):
        for q in range(n): psi = apply1(psi, gates[l][q], q, n)
        psi = psi * cz
        if cut == l+1:
            psi = apply1(psi, PAUL[ins[1]], ins[0], n)
    for q in range(n): psi = apply1(psi, fin[q], q, n)
    return np.abs(psi)**2

def first_order(n, D, x, gates, fin, cz, j, P0):
    Dj = np.zeros(2**n)
    for i in range(n):
        for s in 'XYZ':
            Dj += 0.25*(run(n, D, x, gates, fin, cz, cut=j, ins=(i, s)) - P0)
    return Dj

def window_sep(Delta, n, D):
    w = 2*D+1; T = Delta.reshape([2]*n); tot = 0.0; s_list = []
    for i in range(n):
        keep = [(i+k) % n for k in range(-D, D+1)]
        drop = tuple(q for q in range(n) if q not in keep)
        m = T.sum(axis=drop) if drop else T
        s = float(np.sum(m**2)); s_list.append(s)
    return np.array(s_list)

n, D, draws = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
cz = czdiag(n); xs = [0.3, 1.1, 2.0, 2.9]
j = D//2
out = []
t0 = time.time()
for d in range(draws):
    gates = [[haar2() for _ in range(n)] for _ in range(D)]; fin = [haar2() for _ in range(n)]
    S = 0.0; R = 0.0; Z1 = 0.0
    for x in xs:
        P0 = run(n, D, x, gates, fin, cz)
        Delta = first_order(n, D, x, gates, fin, cz, j+1, P0) - first_order(n, D, x, gates, fin, cz, j, P0)
        S += window_sep(Delta, n, D).sum()/len(xs)
        R += (2**n)*np.sum(Delta**2)/len(xs)
        T = Delta.reshape([2]*n); Z1 += (2*np.sum(T[0]) - np.sum(T))**2/len(xs)
    out.append((S, R, Z1))
out = np.array(out)
print(f"n={n} D={D} j={j} draws={draws} time={time.time()-t0:.0f}s")
for k, name in enumerate(['S_local/n', 'R_record/n', 'Z1']):
    v = out[:, k]/(n if k < 2 else 1)
    print(f"  {name:10s} mean={v.mean():.4g} std/mean={v.std()/v.mean():.3f} min/mean={v.min()/v.mean():.3f} q05/mean={np.quantile(v,0.05)/v.mean():.3f}")
