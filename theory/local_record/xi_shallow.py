"""Xi = max_{x,b} 2^n P(b|x) for the Thm 3 family at fixed shallow depth D (noiseless), K = 16 grid points."""
import numpy as np, sys
def haar2(rng):
    z = (rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)))/np.sqrt(2)
    q, r = np.linalg.qr(z); d = np.diag(r); return q*(d/np.abs(d))
def apply1(psi, U, j, n):
    t = psi.reshape(psi.shape[0], 2**j, 2, 2**(n-j-1))
    return np.einsum('ab,xibk->xiak', U, t).reshape(psi.shape[0], -1)
def ring(n):
    idx = np.arange(2**n); b = [(idx >> (n-1-j)) & 1 for j in range(n)]
    s = sum(b[j] & b[(j+1) % n] for j in range(n)); return (-1.0)**s
D = int(sys.argv[1]); K = 16
xs = 2*np.pi*np.arange(K)/K
for n in range(8, 21, 2):
    vals = []
    for c in range(5):
        rng = np.random.default_rng(100*n + c)
        a = np.stack([np.cos(xs/2), -1j*np.sin(xs/2)], 1)
        psi = a
        for _ in range(n-1): psi = np.einsum('ka,kb->kab', psi, a).reshape(K, -1)
        cz = ring(n)
        for l in range(D):
            for j in range(n): psi = apply1(psi, haar2(rng), j, n)
            psi = psi*cz[None, :]
        for j in range(n): psi = apply1(psi, haar2(rng), j, n)
        vals.append((2**n)*np.max(np.abs(psi)**2))
    print(f"D={D} n={n:>2}: Xi median {np.median(vals):.3g}  (min {min(vals):.3g}, max {max(vals):.3g})  ln(K 2^n) = {np.log(K*2**n):.1f}", flush=True)
