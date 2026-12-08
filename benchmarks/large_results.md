# Large problems (2026-12-08)

Produced by `benchmarks/large.py`, one configuration per run, on a 12-core Apple laptop (Accelerate BLAS; 24 GB).
Exact eigenvalues by construction; digits are normwise (max error / max |λ|); target 30 digits.

- std: dense A = Q diag(v) Qᵀ / n with Q a Hadamard matrix.
- gep: exact pencil with κ(B) = 2³⁰⁰ ≈ 1e90. LAPACK cannot attempt it (B is not numerically positive definite).
- flint uses `algorithm="approx"` (no bounds, like eighx) on B⁻¹A, at 106 + log₂κ + 32 bits.
- Working set: peak of live NumPy arrays during the solve (eighx only; flint's C allocations are not tracked).
  Process peak: maximum resident set size, which on macOS also counts freed memory the allocator keeps.

| problem | n | package | BLAS threads | precision | time | digits | working set | process peak |
|---|---|---|---|---|---|---|---|---|
| std | 1024 | lapack | 1 | float64 | 0.1 s | 14.7 | n/a | 0.2 GB |
| std | 512 | eighx | 1 | 106 bits | 1.3 s | 49.9 | 0.11 GB | 0.5 GB |
| gep | 512 | eighx | 1 | 106 bits | 17.3 s | 55.0 | 0.23 GB | 0.8 GB |
| std | 1024 | eighx | 1 | 106 bits | 6.7 s | 51.1 | 0.26 GB | 0.9 GB |
| gep | 1024 | eighx | 1 | 106 bits | 116.1 s | 53.5 | 0.72 GB | 2.0 GB |
| std | 512 | flint | 1 | 138 bits | 40.3 s | 38.7 | n/a | 0.2 GB |
| gep | 512 | flint | 1 | 442 bits | 165.8 s | 47.2 | n/a | 1.3 GB |
| std | 1024 | flint | 1 | 138 bits | 397.5 s | 38.4 | n/a | 0.6 GB |
| gep | 1024 | flint | 1 | 443 bits | 1350.4 s | 47.3 | n/a | 2.9 GB |
| std | 2048 | lapack | all | float64 | 1.1 s | 14.7 | n/a | 0.7 GB |
| std | 2048 | eighx | all | 106 bits | 43.2 s | 49.7 | 0.86 GB | 1.7 GB |
| gep | 2048 | eighx | all | 106 bits | 682.9 s | 53.0 | 2.72 GB | 2.9 GB |
