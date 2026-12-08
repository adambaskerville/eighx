| problem | n | κ(B), diagonally scaled | LAPACK sygv: digits | LAPACK QZ: digits | eighx 106 bits: digits | time |
|---|---|---|---|---|---|---|
| Gauss–Legendre moments | 10 | ~1e13 | 4.2 | 3.9 | 54.9 | 0.01 s |
| Gauss–Legendre moments | 20 | ~1e29 | fails (B not PD) | 0.0, 8 complex/inf | 51.6 | 0.01 s |
| Gauss–Legendre moments | 40 | ~1e59 | fails (B not PD) | 0.0, 25 complex/inf | 51.0 | 0.04 s |
| Gauss–Legendre moments | 80 | ~1e120 | fails (B not PD) | 0.0, 66 complex/inf | 54.4 | 0.35 s |
| Gauss–Laguerre moments | 20 | ~1e18 | 0.0 | 0.0, 19 complex/inf | 55.6 | 0.01 s |
| Gauss–Laguerre moments | 40 | ~1e37 | fails (B not PD) | 0.0, 39 complex/inf | 51.1 | 0.03 s |
| Gauss–Laguerre moments | 80 | ~1e75 | fails (B not PD) | 0.0, 79 complex/inf | 51.0 | 0.21 s |
| Gauss–Hermite moments | 20 | ~1e9 | 9.6 | 0.0, 2 complex/inf | 50.2 | 0.01 s |
| Gauss–Hermite moments | 40 | ~1e19 | fails (B not PD) | 0.0, 40 complex/inf | 54.7 | 0.02 s |
| Gauss–Hermite moments | 80 | ~1e38 | fails (B not PD) | 0.0, 80 complex/inf | 53.3 | 0.10 s |
| Ozaki–Terao exact | 64 | ~1e31 | fails (B not PD) | 0.0, 32 complex/inf | 49.3 | 0.05 s |
| Ozaki–Terao exact | 64 | ~1e91 | fails (B not PD) | 0.0, 50 complex/inf | 54.9 | 0.14 s |
| Ozaki–Terao exact | 64 | ~1e181 | fails (B not PD) | 0.0, 59 complex/inf | 51.1 | 0.37 s |
