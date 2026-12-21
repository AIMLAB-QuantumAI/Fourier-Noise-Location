"""Ring-only gap for larger n (sparse eigsh), with memory/time printout."""
import sys, time, resource
import numpy as np
import scipy.sparse.linalg as sla
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch
for n in [int(a) for a in sys.argv[1:]]:
    t0 = time.time()
    S, pc = ch.build_S(n)
    for name, par in (('odd', 1), ('even', 0)):
        idx = ch.sector_index(pc, par)
        M = S[idx][:, idx]
        ev = sla.eigsh(M, k=4, which='LM', return_eigenvectors=False, tol=1e-9)
        ev = sorted(ev, key=lambda v: -abs(v))
        print(f'{n:>2} {name:>5} {len(idx):>7} nnz {M.nnz:>9}  ' + ' '.join(f'{v:+.5f}' for v in ev), flush=True)
    print(f'   {time.time()-t0:.1f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB', flush=True)
