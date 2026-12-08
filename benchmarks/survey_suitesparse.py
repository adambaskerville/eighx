"""Float64 survey of the Harwell-Boeing BCSSTK/BCSSTM pairs: definiteness and rough condition numbers."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import mmread

root = Path(sys.argv[1])
for i in range(1, 14):
    K = mmread(root / f"bcsstk{i:02d}/bcsstk{i:02d}.mtx").toarray().astype(float)
    M = mmread(root / f"bcsstm{i:02d}/bcsstm{i:02d}.mtx").toarray().astype(float)
    wk, wm = np.linalg.eigvalsh(K), np.linalg.eigvalsh(M)
    diag = "diag" if np.count_nonzero(M - np.diag(np.diag(M))) == 0 else "full"
    print(f"{i:02d} n={K.shape[0]:5d} | K: min {wk[0]:9.2e} max {wk[-1]:9.2e} cond {wk[-1]/abs(wk[0]):8.1e}"
          f" | M ({diag}): min {wm[0]:9.2e} max {wm[-1]:9.2e} zeros on diag {int((np.diag(M) == 0).sum())}")
