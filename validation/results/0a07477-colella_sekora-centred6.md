# Comparison with CAM-FV 0a07477

Tests 1a to 1f are those of Lauritzen et al. (2014), 2a and 2b those of Kent et al. (2014) and test 3 that of Lauritzen et al. (2015), against CAM-FV's shape-preserving runs. Ours: `centred6` with the limiter `colella_sekora`, Gauss–Legendre grid of the nearest spacing, same number of steps where it is published (not for 2a and 2b). A pass is at least as good as CAM-FV's published number to 1 part in 1000. For test 3, whose numbers are read from a figure, it is better by a factor of 1.25; within that factor is inconclusive.

| test | pass | fail | inconclusive |
| --- | --- | --- | --- |
| 1a Convergence: Gaussian hills, one period | 16 | 0 | 0 |
| 1b Resolution at which the error of the cosine bells reaches 0.033 | 1 | 0 | 0 |
| 1c Filaments: area above each threshold at half a period, % of the initial area | 46 | 13 | 0 |
| 1d Slotted cylinders: overshoots at half a period | 6 | 2 | 0 |
| 1e Mixing between correlated tracers at half a period | 10 | 2 | 0 |
| 1f Divergent flow: cosine bells, one period | 7 | 1 | 0 |
| 3 Terminator chemistry: error of the total X + 2 X₂ | 7 | 1 | 0 |
| **all** | 93 | 19 | 0 |

## 1a Convergence: Gaussian hills, one period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | T | 0.75 | 0.2 | 0.001241 | 0.03622 | pass | 0.28, 0.11 |
| l2 | T | 0.75 | 1.2 | 0.002442 | 0.01571 | pass | 2.09, 0.80 |
| l2 | T | 1 | 0.2 | 0.004416 | 0.0582 | pass | 0.42, 0.16 |
| l2 | T | 1 | 0.8 | 0.006915 | 0.03112 | pass | 1.39, 0.53 |
| l2 | T | 1 | 1.2 | 0.005839 | 0.02659 | pass | 2.09, 0.80 |
| l2 | T | 2 | 0.2 | 0.04797 | 0.1456 | pass | 0.42, 0.16 |
| l2 | T | 2 | 0.8 | 0.05199 | 0.1343 | pass | 1.39, 0.53 |
| l2 | T | 2 | 1.2 | 0.04649 | 0.1099 | pass | 2.08, 0.80 |
| linf | T | 0.75 | 0.2 | 0.002556 | 0.07622 | pass | 0.28, 0.11 |
| linf | T | 0.75 | 1.2 | 0.004723 | 0.0405 | pass | 2.09, 0.80 |
| linf | T | 1 | 0.2 | 0.00886 | 0.1108 | pass | 0.42, 0.16 |
| linf | T | 1 | 0.8 | 0.0131 | 0.07311 | pass | 1.39, 0.53 |
| linf | T | 1 | 1.2 | 0.01127 | 0.05747 | pass | 2.09, 0.80 |
| linf | T | 2 | 0.2 | 0.09527 | 0.2542 | pass | 0.42, 0.16 |
| linf | T | 2 | 0.8 | 0.09533 | 0.2354 | pass | 1.39, 0.53 |
| linf | T | 2 | 1.2 | 0.08362 | 0.1878 | pass | 2.08, 0.80 |

## 1b Resolution at which the error of the cosine bells reaches 0.033

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | T | 0.75 | 1.2 | 0.007003 | 0.033 | pass | 2.09, 0.80 |

## 1c Filaments: area above each threshold at half a period, % of the initial area

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lf_0.10 | T/2 | 0.75 | 0.2 | 100 | 100 | pass | 0.28, 0.11 |
| lf_0.10 | T/2 | 0.75 | 1.2 | 100 | 93.65 | pass | 2.09, 0.80 |
| lf_0.10 | T/2 | 1.5 | 0.2 | 99.98 | 99.75 | pass | 0.42, 0.16 |
| lf_0.10 | T/2 | 1.5 | 1.2 | 100 | 89.46 | pass | 2.08, 0.80 |
| lf_0.15 | T/2 | 0.75 | 0.2 | 99.15 | 99.06 | pass | 0.28, 0.11 |
| lf_0.15 | T/2 | 0.75 | 1.2 | 99.79 | 100.2 | pass | 2.09, 0.80 |
| lf_0.15 | T/2 | 1.5 | 0.2 | 103.5 | 103.1 | fail | 0.42, 0.16 |
| lf_0.15 | T/2 | 1.5 | 1.2 | 103.5 | 104.2 | pass | 2.08, 0.80 |
| lf_0.20 | T/2 | 0.75 | 0.2 | 99.17 | 98.36 | pass | 0.28, 0.11 |
| lf_0.20 | T/2 | 0.75 | 1.2 | 99.52 | 99.64 | fail | 2.09, 0.80 |
| lf_0.20 | T/2 | 1.5 | 0.2 | 100.7 | 104.6 | pass | 0.42, 0.16 |
| lf_0.20 | T/2 | 1.5 | 1.2 | 101.2 | 104.6 | pass | 2.08, 0.80 |
| lf_0.25 | T/2 | 0.75 | 0.2 | 99.39 | 98.44 | pass | 0.28, 0.11 |
| lf_0.25 | T/2 | 0.75 | 1.2 | 99.93 | 99.53 | pass | 2.09, 0.80 |
| lf_0.25 | T/2 | 1.5 | 0.2 | 100.6 | 106.1 | pass | 0.42, 0.16 |
| lf_0.25 | T/2 | 1.5 | 1.2 | 100.5 | 104.3 | pass | 2.08, 0.80 |
| lf_0.30 | T/2 | 0.75 | 0.2 | 98.97 | 98.14 | pass | 0.28, 0.11 |
| lf_0.30 | T/2 | 0.75 | 1.2 | 99.39 | 99.71 | fail | 2.09, 0.80 |
| lf_0.30 | T/2 | 1.5 | 0.2 | 100.2 | 103.9 | pass | 0.42, 0.16 |
| lf_0.30 | T/2 | 1.5 | 1.2 | 100.5 | 102.7 | pass | 2.08, 0.80 |
| lf_0.35 | T/2 | 0.75 | 0.2 | 99.6 | 98.13 | pass | 0.28, 0.11 |
| lf_0.35 | T/2 | 0.75 | 1.2 | 100.1 | 99.08 | pass | 2.09, 0.80 |
| lf_0.35 | T/2 | 1.5 | 0.2 | 100.3 | 104.7 | pass | 0.42, 0.16 |
| lf_0.35 | T/2 | 1.5 | 1.2 | 100.7 | 103.2 | pass | 2.08, 0.80 |
| lf_0.40 | T/2 | 0.75 | 0.2 | 100.1 | 98.74 | pass | 0.28, 0.11 |
| lf_0.40 | T/2 | 0.75 | 1.2 | 100.4 | 99.33 | pass | 2.09, 0.80 |
| lf_0.40 | T/2 | 1.5 | 0.2 | 97.84 | 105.9 | pass | 0.42, 0.16 |
| lf_0.40 | T/2 | 1.5 | 1.2 | 98.73 | 104.5 | pass | 2.08, 0.80 |
| lf_0.45 | T/2 | 0.75 | 0.2 | 98.66 | 100.1 | fail | 0.28, 0.11 |
| lf_0.45 | T/2 | 0.75 | 1.2 | 98.9 | 100.5 | fail | 2.09, 0.80 |
| lf_0.45 | T/2 | 1.5 | 0.2 | 99.45 | 107.8 | pass | 0.42, 0.16 |
| lf_0.45 | T/2 | 1.5 | 1.2 | 99.71 | 105.3 | pass | 2.08, 0.80 |
| lf_0.50 | T/2 | 0.75 | 0.2 | 100.2 | 100.8 | pass | 0.28, 0.11 |
| lf_0.50 | T/2 | 0.75 | 1.2 | 100.4 | 100 | fail | 2.09, 0.80 |
| lf_0.50 | T/2 | 1.5 | 0.2 | 97.42 | 105.3 | pass | 0.42, 0.16 |
| lf_0.50 | T/2 | 1.5 | 1.2 | 98.92 | 103.6 | pass | 2.08, 0.80 |
| lf_0.55 | T/2 | 0.75 | 0.2 | 100.2 | 101.4 | pass | 0.28, 0.11 |
| lf_0.55 | T/2 | 0.75 | 1.2 | 100.4 | 99.41 | pass | 2.09, 0.80 |
| lf_0.55 | T/2 | 1.5 | 0.2 | 94.77 | 105 | fail | 0.42, 0.16 |
| lf_0.55 | T/2 | 1.5 | 1.2 | 95.46 | 102.4 | fail | 2.08, 0.80 |
| lf_0.60 | T/2 | 0.75 | 0.2 | 99.08 | 103.6 | pass | 0.28, 0.11 |
| lf_0.60 | T/2 | 0.75 | 1.2 | 99.09 | 101.2 | pass | 2.09, 0.80 |
| lf_0.60 | T/2 | 1.5 | 0.2 | 93.5 | 106.5 | fail | 0.42, 0.16 |
| lf_0.60 | T/2 | 1.5 | 1.2 | 92.96 | 104.6 | fail | 2.08, 0.80 |
| lf_0.65 | T/2 | 0.75 | 0.2 | 100.1 | 105.5 | pass | 0.28, 0.11 |
| lf_0.65 | T/2 | 0.75 | 1.2 | 99.79 | 102.3 | pass | 2.09, 0.80 |
| lf_0.65 | T/2 | 1.5 | 0.2 | 97.23 | 99.35 | fail | 0.42, 0.16 |
| lf_0.65 | T/2 | 1.5 | 1.2 | 98.25 | 99.18 | fail | 2.08, 0.80 |
| lf_0.70 | T/2 | 0.75 | 0.2 | 100.5 | 108.7 | pass | 0.28, 0.11 |
| lf_0.70 | T/2 | 0.75 | 1.2 | 100 | 102.8 | pass | 2.09, 0.80 |
| lf_0.70 | T/2 | 1.5 | 0.2 | 96.35 | 90.48 | pass | 0.42, 0.16 |
| lf_0.70 | T/2 | 1.5 | 1.2 | 96.49 | 98.11 | fail | 2.08, 0.80 |
| lf_0.75 | T/2 | 0.75 | 0.2 | 100.5 | 109.8 | pass | 0.28, 0.11 |
| lf_0.75 | T/2 | 0.75 | 1.2 | 99.27 | 103.7 | pass | 2.09, 0.80 |
| lf_0.75 | T/2 | 1.5 | 0.2 | 90.72 | 41.15 | pass | 0.42, 0.16 |
| lf_0.75 | T/2 | 1.5 | 1.2 | 94.11 | 89.05 | pass | 2.08, 0.80 |
| lf_0.80 | T/2 | 0.75 | 0.2 | 98.95 | 110.8 | pass | 0.28, 0.11 |
| lf_0.80 | T/2 | 0.75 | 1.2 | 97.96 | 107.9 | pass | 2.09, 0.80 |
| lf_0.80 | T/2 | 1.5 | 1.2 | 82.07 | 53.74 | pass | 2.08, 0.80 |

## 1d Slotted cylinders: overshoots at half a period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phi_max | T/2 | 0.75 | 0.2 | 2.895e-05 | -1.338e-05 | fail | 0.28, 0.11 |
| phi_max | T/2 | 0.75 | 1.2 | 0.01779 | 0.08118 | pass | 2.09, 0.80 |
| phi_max | T/2 | 1.5 | 0.2 | -0.00337 | -0.001509 | fail | 0.42, 0.16 |
| phi_max | T/2 | 1.5 | 1.2 | 0.03025 | 0.06995 | pass | 2.08, 0.80 |
| phi_min | T/2 | 0.75 | 0.2 | -6.168e-16 | 1.656e-09 | pass | 0.28, 0.11 |
| phi_min | T/2 | 0.75 | 1.2 | -0.02274 | -0.05579 | pass | 2.09, 0.80 |
| phi_min | T/2 | 1.5 | 0.2 | -1.767e-09 | -3.856e-06 | pass | 0.42, 0.16 |
| phi_min | T/2 | 1.5 | 1.2 | -4.376e-14 | -0.0453 | pass | 2.08, 0.80 |

## 1e Mixing between correlated tracers at half a period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lo | T/2 | 0.75 | 0.2 | 2.975e-16 | 0 | pass | 0.28, 0.11 |
| lo | T/2 | 0.75 | 1.2 | 1.268e-16 | 6.86e-05 | pass | 2.09, 0.80 |
| lo | T/2 | 1.5 | 0.2 | 1.571e-14 | 5.78e-10 | pass | 0.42, 0.16 |
| lo | T/2 | 1.5 | 1.2 | 2.14e-16 | 0.000195 | pass | 2.08, 0.80 |
| lr | T/2 | 0.75 | 0.2 | 0.000166 | 0.000278 | pass | 0.28, 0.11 |
| lr | T/2 | 0.75 | 1.2 | 0.0001789 | 0.000311 | pass | 2.09, 0.80 |
| lr | T/2 | 1.5 | 0.2 | 0.001589 | 0.00188 | pass | 0.42, 0.16 |
| lr | T/2 | 1.5 | 1.2 | 0.001257 | 0.00129 | pass | 2.08, 0.80 |
| lu | T/2 | 0.75 | 0.2 | 5.44e-05 | 0.00022 | pass | 0.28, 0.11 |
| lu | T/2 | 0.75 | 1.2 | 6.777e-05 | 0.000198 | pass | 2.09, 0.80 |
| lu | T/2 | 1.5 | 0.2 | 0.0003584 | 1.84e-05 | fail | 0.42, 0.16 |
| lu | T/2 | 1.5 | 1.2 | 0.0002978 | 7.85e-05 | fail | 2.08, 0.80 |

## 1f Divergent flow: cosine bells, one period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | T | 1.5 | 0.2 | 0.02185 | 0.0608 | pass | 0.16, 0.04 |
| l2 | T | 1.5 | 1.2 | 0.009737 | 0.0664 | pass | 0.80, 0.20 |
| linf | T | 1.5 | 0.2 | 0.06924 | 0.118 | pass | 0.16, 0.04 |
| linf | T | 1.5 | 1.2 | 0.01633 | 0.121 | pass | 0.80, 0.20 |
| phi_max | T | 1.5 | 0.2 | -0.008849 | -0.13 | pass | 0.16, 0.04 |
| phi_max | T | 1.5 | 1.2 | -0.0124 | -0.0888 | pass | 0.80, 0.20 |
| phi_min | T | 1.5 | 0.2 | -0.003842 | 0 | fail | 0.16, 0.04 |
| phi_min | T | 1.5 | 1.2 | -0.003145 | -0.0313 | pass | 0.80, 0.20 |

## 3 Terminator chemistry: error of the total X + 2 X₂

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | 12 d | 1.25 | – | 0.0002285 | 0.00139 | pass | 1.04, 0.40 |
| l2 | 3 d | 1.25 | – | 5.223e-05 | 0.00217 | pass | 1.04, 0.40 |
| l2 | 6 d | 1.25 | – | 8.908e-05 | 0.00174 | pass | 1.04, 0.40 |
| l2 | 9 d | 1.25 | – | 0.0004742 | 0.00144 | pass | 1.04, 0.40 |
| linf | 12 d | 1.25 | – | 0.006563 | 0.0335 | pass | 1.04, 0.40 |
| linf | 3 d | 1.25 | – | 0.002489 | 0.0863 | pass | 1.04, 0.40 |
| linf | 6 d | 1.25 | – | 0.003776 | 0.0499 | pass | 1.04, 0.40 |
| linf | 9 d | 1.25 | – | 0.0472 | 0.0303 | fail | 1.04, 0.40 |

## Convergence rates (reported, not judged)

Least squares over the grids run, the same ones for both.

| CN | error | grids | ours | CAM-FV |
| --- | --- | --- | --- | --- |
| 0.2 | l2 | 3 | 3.67 | 1.40 |
| 0.2 | linf | 3 | 3.64 | 1.22 |
| 0.8 | l2 | 2 | 2.91 | 2.11 |
| 0.8 | linf | 2 | 2.86 | 1.69 |
| 1.2 | l2 | 3 | 3.00 | 2.00 |
| 1.2 | linf | 3 | 2.92 | 1.59 |

## Not run

- 1a at 0.125°, CN 1.2
- 1a at 0.25°, CN 0.2
- 1a at 0.25°, CN 0.8
- 1a at 0.25°, CN 1.2
- 1a at 0.5°, CN 0.2
- 1a at 0.5°, CN 0.8
- 1a at 0.5°, CN 1.2
- 1b at 0.5°, CN 0.2
- 2a at 1°
- 2b at 0.5°
- 2b at 1°
- 2b at 2°

![0a07477-colella_sekora-centred6-convergence](0a07477-colella_sekora-centred6-convergence.png)

![0a07477-colella_sekora-centred6-filaments](0a07477-colella_sekora-centred6-filaments.png)
