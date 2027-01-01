# Comparison with CAM-FV 0a07477

Tests 1a to 1f are those of Lauritzen et al. (2014), 2a and 2b those of Kent et al. (2014) and test 3 that of Lauritzen et al. (2015), against CAM-FV's shape-preserving runs. Ours: `centred4` with the limiter `colella_sekora`, Gauss–Legendre grid of the nearest spacing, same number of steps where it is published (not for 2a and 2b). A pass is at least as good as CAM-FV's published number to 1 part in 1000. For test 3, whose numbers are read from a figure, it is better by a factor of 1.25; within that factor is inconclusive.

| test | pass | fail | inconclusive |
| --- | --- | --- | --- |
| 1a Convergence: Gaussian hills, one period | 30 | 0 | 0 |
| 1b Resolution at which the error of the cosine bells reaches 0.033 | 2 | 0 | 0 |
| 1c Filaments: area above each threshold at half a period, % of the initial area | 45 | 14 | 0 |
| 1d Slotted cylinders: overshoots at half a period | 4 | 4 | 0 |
| 1e Mixing between correlated tracers at half a period | 6 | 6 | 0 |
| 1f Divergent flow: cosine bells, one period | 7 | 1 | 0 |
| 2a 3-D deformational flow (DCMIP 2012 test 1-1) | 5 | 13 | 0 |
| 2b Overturning circulation (DCMIP 2012 test 1-2) | 4 | 2 | 0 |
| 3 Terminator chemistry: error of the total X + 2 X₂ | 8 | 0 | 0 |
| **all** | 111 | 40 | 0 |

## 1a Convergence: Gaussian hills, one period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | T | 0.125 | 1.2 | 1.233e-05 | 0.000485 | pass | 2.09, 0.80 |
| l2 | T | 0.25 | 0.2 | 8.737e-05 | 0.005627 | pass | 0.42, 0.16 |
| l2 | T | 0.25 | 0.8 | 0.0001145 | 0.002775 | pass | 1.39, 0.53 |
| l2 | T | 0.25 | 1.2 | 9.56e-05 | 0.001789 | pass | 2.09, 0.80 |
| l2 | T | 0.5 | 0.2 | 0.001105 | 0.01809 | pass | 0.42, 0.16 |
| l2 | T | 0.5 | 0.8 | 0.001022 | 0.009144 | pass | 1.39, 0.53 |
| l2 | T | 0.5 | 1.2 | 0.0008172 | 0.006699 | pass | 2.09, 0.80 |
| l2 | T | 0.75 | 0.2 | 0.005409 | 0.03622 | pass | 0.28, 0.11 |
| l2 | T | 0.75 | 1.2 | 0.003038 | 0.01571 | pass | 2.09, 0.80 |
| l2 | T | 1 | 0.2 | 0.01403 | 0.0582 | pass | 0.42, 0.16 |
| l2 | T | 1 | 0.8 | 0.01031 | 0.03112 | pass | 1.39, 0.53 |
| l2 | T | 1 | 1.2 | 0.008097 | 0.02659 | pass | 2.09, 0.80 |
| l2 | T | 2 | 0.2 | 0.07694 | 0.1456 | pass | 0.42, 0.16 |
| l2 | T | 2 | 0.8 | 0.07008 | 0.1343 | pass | 1.39, 0.53 |
| l2 | T | 2 | 1.2 | 0.06117 | 0.1099 | pass | 2.08, 0.80 |
| linf | T | 0.125 | 1.2 | 2.294e-05 | 0.002519 | pass | 2.09, 0.80 |
| linf | T | 0.25 | 0.2 | 0.0001861 | 0.02016 | pass | 0.42, 0.16 |
| linf | T | 0.25 | 0.8 | 0.0002295 | 0.01088 | pass | 1.39, 0.53 |
| linf | T | 0.25 | 1.2 | 0.0001893 | 0.006687 | pass | 2.09, 0.80 |
| linf | T | 0.5 | 0.2 | 0.002319 | 0.04519 | pass | 0.42, 0.16 |
| linf | T | 0.5 | 0.8 | 0.002091 | 0.0287 | pass | 1.39, 0.53 |
| linf | T | 0.5 | 1.2 | 0.001671 | 0.01888 | pass | 2.09, 0.80 |
| linf | T | 0.75 | 0.2 | 0.0102 | 0.07622 | pass | 0.28, 0.11 |
| linf | T | 0.75 | 1.2 | 0.006129 | 0.0405 | pass | 2.09, 0.80 |
| linf | T | 1 | 0.2 | 0.02508 | 0.1108 | pass | 0.42, 0.16 |
| linf | T | 1 | 0.8 | 0.01972 | 0.07311 | pass | 1.39, 0.53 |
| linf | T | 1 | 1.2 | 0.01555 | 0.05747 | pass | 2.09, 0.80 |
| linf | T | 2 | 0.2 | 0.1314 | 0.2542 | pass | 0.42, 0.16 |
| linf | T | 2 | 0.8 | 0.1211 | 0.2354 | pass | 1.39, 0.53 |
| linf | T | 2 | 1.2 | 0.1058 | 0.1878 | pass | 2.08, 0.80 |

## 1b Resolution at which the error of the cosine bells reaches 0.033

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | T | 0.5 | 0.2 | 0.006068 | 0.033 | pass | 0.42, 0.16 |
| l2 | T | 0.75 | 1.2 | 0.009115 | 0.033 | pass | 2.09, 0.80 |

## 1c Filaments: area above each threshold at half a period, % of the initial area

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lf_0.10 | T/2 | 0.75 | 0.2 | 100 | 100 | pass | 0.28, 0.11 |
| lf_0.10 | T/2 | 0.75 | 1.2 | 100 | 93.65 | pass | 2.09, 0.80 |
| lf_0.10 | T/2 | 1.5 | 0.2 | 99.97 | 99.75 | pass | 0.42, 0.16 |
| lf_0.10 | T/2 | 1.5 | 1.2 | 100 | 89.46 | pass | 2.08, 0.80 |
| lf_0.15 | T/2 | 0.75 | 0.2 | 100.2 | 99.06 | pass | 0.28, 0.11 |
| lf_0.15 | T/2 | 0.75 | 1.2 | 100.5 | 100.2 | fail | 2.09, 0.80 |
| lf_0.15 | T/2 | 1.5 | 0.2 | 107.3 | 103.1 | fail | 0.42, 0.16 |
| lf_0.15 | T/2 | 1.5 | 1.2 | 105.6 | 104.2 | fail | 2.08, 0.80 |
| lf_0.20 | T/2 | 0.75 | 0.2 | 99.55 | 98.36 | pass | 0.28, 0.11 |
| lf_0.20 | T/2 | 0.75 | 1.2 | 99.75 | 99.64 | pass | 2.09, 0.80 |
| lf_0.20 | T/2 | 1.5 | 0.2 | 104 | 104.6 | pass | 0.42, 0.16 |
| lf_0.20 | T/2 | 1.5 | 1.2 | 103 | 104.6 | pass | 2.08, 0.80 |
| lf_0.25 | T/2 | 0.75 | 0.2 | 99.7 | 98.44 | pass | 0.28, 0.11 |
| lf_0.25 | T/2 | 0.75 | 1.2 | 99.92 | 99.53 | pass | 2.09, 0.80 |
| lf_0.25 | T/2 | 1.5 | 0.2 | 104.4 | 106.1 | pass | 0.42, 0.16 |
| lf_0.25 | T/2 | 1.5 | 1.2 | 103 | 104.3 | pass | 2.08, 0.80 |
| lf_0.30 | T/2 | 0.75 | 0.2 | 99.22 | 98.14 | pass | 0.28, 0.11 |
| lf_0.30 | T/2 | 0.75 | 1.2 | 99.32 | 99.71 | fail | 2.09, 0.80 |
| lf_0.30 | T/2 | 1.5 | 0.2 | 103.4 | 103.9 | pass | 0.42, 0.16 |
| lf_0.30 | T/2 | 1.5 | 1.2 | 101.7 | 102.7 | pass | 2.08, 0.80 |
| lf_0.35 | T/2 | 0.75 | 0.2 | 99.67 | 98.13 | pass | 0.28, 0.11 |
| lf_0.35 | T/2 | 0.75 | 1.2 | 100 | 99.08 | pass | 2.09, 0.80 |
| lf_0.35 | T/2 | 1.5 | 0.2 | 102.4 | 104.7 | pass | 0.42, 0.16 |
| lf_0.35 | T/2 | 1.5 | 1.2 | 101.6 | 103.2 | pass | 2.08, 0.80 |
| lf_0.40 | T/2 | 0.75 | 0.2 | 99.89 | 98.74 | pass | 0.28, 0.11 |
| lf_0.40 | T/2 | 0.75 | 1.2 | 100.5 | 99.33 | pass | 2.09, 0.80 |
| lf_0.40 | T/2 | 1.5 | 0.2 | 100.4 | 105.9 | pass | 0.42, 0.16 |
| lf_0.40 | T/2 | 1.5 | 1.2 | 100.3 | 104.5 | pass | 2.08, 0.80 |
| lf_0.45 | T/2 | 0.75 | 0.2 | 98.59 | 100.1 | fail | 0.28, 0.11 |
| lf_0.45 | T/2 | 0.75 | 1.2 | 98.88 | 100.5 | fail | 2.09, 0.80 |
| lf_0.45 | T/2 | 1.5 | 0.2 | 100.6 | 107.8 | pass | 0.42, 0.16 |
| lf_0.45 | T/2 | 1.5 | 1.2 | 100.2 | 105.3 | pass | 2.08, 0.80 |
| lf_0.50 | T/2 | 0.75 | 0.2 | 100.2 | 100.8 | pass | 0.28, 0.11 |
| lf_0.50 | T/2 | 0.75 | 1.2 | 100.4 | 100 | fail | 2.09, 0.80 |
| lf_0.50 | T/2 | 1.5 | 0.2 | 99.36 | 105.3 | pass | 0.42, 0.16 |
| lf_0.50 | T/2 | 1.5 | 1.2 | 99.89 | 103.6 | pass | 2.08, 0.80 |
| lf_0.55 | T/2 | 0.75 | 0.2 | 99.61 | 101.4 | pass | 0.28, 0.11 |
| lf_0.55 | T/2 | 0.75 | 1.2 | 99.96 | 99.41 | pass | 2.09, 0.80 |
| lf_0.55 | T/2 | 1.5 | 0.2 | 96.72 | 105 | pass | 0.42, 0.16 |
| lf_0.55 | T/2 | 1.5 | 1.2 | 95.82 | 102.4 | fail | 2.08, 0.80 |
| lf_0.60 | T/2 | 0.75 | 0.2 | 98.18 | 103.6 | pass | 0.28, 0.11 |
| lf_0.60 | T/2 | 0.75 | 1.2 | 99.09 | 101.2 | pass | 2.09, 0.80 |
| lf_0.60 | T/2 | 1.5 | 0.2 | 93.27 | 106.5 | fail | 0.42, 0.16 |
| lf_0.60 | T/2 | 1.5 | 1.2 | 93.82 | 104.6 | fail | 2.08, 0.80 |
| lf_0.65 | T/2 | 0.75 | 0.2 | 99.36 | 105.5 | pass | 0.28, 0.11 |
| lf_0.65 | T/2 | 0.75 | 1.2 | 99.71 | 102.3 | pass | 2.09, 0.80 |
| lf_0.65 | T/2 | 1.5 | 0.2 | 96.49 | 99.35 | fail | 0.42, 0.16 |
| lf_0.65 | T/2 | 1.5 | 1.2 | 98.21 | 99.18 | fail | 2.08, 0.80 |
| lf_0.70 | T/2 | 0.75 | 0.2 | 98.77 | 108.7 | pass | 0.28, 0.11 |
| lf_0.70 | T/2 | 0.75 | 1.2 | 99.22 | 102.8 | pass | 2.09, 0.80 |
| lf_0.70 | T/2 | 1.5 | 0.2 | 91.92 | 90.48 | pass | 0.42, 0.16 |
| lf_0.70 | T/2 | 1.5 | 1.2 | 95.24 | 98.11 | fail | 2.08, 0.80 |
| lf_0.75 | T/2 | 0.75 | 0.2 | 98.31 | 109.8 | pass | 0.28, 0.11 |
| lf_0.75 | T/2 | 0.75 | 1.2 | 99.27 | 103.7 | pass | 2.09, 0.80 |
| lf_0.75 | T/2 | 1.5 | 0.2 | 78.47 | 41.15 | pass | 0.42, 0.16 |
| lf_0.75 | T/2 | 1.5 | 1.2 | 87.67 | 89.05 | fail | 2.08, 0.80 |
| lf_0.80 | T/2 | 0.75 | 0.2 | 98.21 | 110.8 | pass | 0.28, 0.11 |
| lf_0.80 | T/2 | 0.75 | 1.2 | 97.96 | 107.9 | pass | 2.09, 0.80 |
| lf_0.80 | T/2 | 1.5 | 1.2 | 72.28 | 53.74 | pass | 2.08, 0.80 |

## 1d Slotted cylinders: overshoots at half a period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phi_max | T/2 | 0.75 | 0.2 | 0.03964 | -1.338e-05 | fail | 0.28, 0.11 |
| phi_max | T/2 | 0.75 | 1.2 | 0.05631 | 0.08118 | pass | 2.09, 0.80 |
| phi_max | T/2 | 1.5 | 0.2 | 0.04651 | -0.001509 | fail | 0.42, 0.16 |
| phi_max | T/2 | 1.5 | 1.2 | 0.06538 | 0.06995 | pass | 2.08, 0.80 |
| phi_min | T/2 | 0.75 | 0.2 | -0.04444 | 1.656e-09 | fail | 0.28, 0.11 |
| phi_min | T/2 | 0.75 | 1.2 | -0.06174 | -0.05579 | fail | 2.09, 0.80 |
| phi_min | T/2 | 1.5 | 0.2 | -9.317e-11 | -3.856e-06 | pass | 0.42, 0.16 |
| phi_min | T/2 | 1.5 | 1.2 | -1.118e-13 | -0.0453 | pass | 2.08, 0.80 |

## 1e Mixing between correlated tracers at half a period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lo | T/2 | 0.75 | 0.2 | 3.472e-06 | 0 | fail | 0.28, 0.11 |
| lo | T/2 | 0.75 | 1.2 | 1.361e-16 | 6.86e-05 | pass | 2.09, 0.80 |
| lo | T/2 | 1.5 | 0.2 | 8.938e-15 | 5.78e-10 | pass | 0.42, 0.16 |
| lo | T/2 | 1.5 | 1.2 | 8.076e-17 | 0.000195 | pass | 2.08, 0.80 |
| lr | T/2 | 0.75 | 0.2 | 0.000375 | 0.000278 | fail | 0.28, 0.11 |
| lr | T/2 | 0.75 | 1.2 | 0.0002418 | 0.000311 | pass | 2.09, 0.80 |
| lr | T/2 | 1.5 | 0.2 | 0.001869 | 0.00188 | pass | 0.42, 0.16 |
| lr | T/2 | 1.5 | 1.2 | 0.001428 | 0.00129 | fail | 2.08, 0.80 |
| lu | T/2 | 0.75 | 0.2 | 0.0002485 | 0.00022 | fail | 0.28, 0.11 |
| lu | T/2 | 0.75 | 1.2 | 0.0001157 | 0.000198 | pass | 2.09, 0.80 |
| lu | T/2 | 1.5 | 0.2 | 0.0002946 | 1.84e-05 | fail | 0.42, 0.16 |
| lu | T/2 | 1.5 | 1.2 | 0.0002682 | 7.85e-05 | fail | 2.08, 0.80 |

## 1f Divergent flow: cosine bells, one period

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | T | 1.5 | 0.2 | 0.01985 | 0.0608 | pass | 0.16, 0.04 |
| l2 | T | 1.5 | 1.2 | 0.01292 | 0.0664 | pass | 0.80, 0.20 |
| linf | T | 1.5 | 0.2 | 0.03079 | 0.118 | pass | 0.16, 0.04 |
| linf | T | 1.5 | 1.2 | 0.0231 | 0.121 | pass | 0.80, 0.20 |
| phi_max | T | 1.5 | 0.2 | -0.008739 | -0.13 | pass | 0.16, 0.04 |
| phi_max | T | 1.5 | 1.2 | -0.01292 | -0.0888 | pass | 0.80, 0.20 |
| phi_min | T | 1.5 | 0.2 | -0.00579 | 0 | fail | 0.16, 0.04 |
| phi_min | T | 1.5 | 1.2 | -0.002411 | -0.0313 | pass | 0.80, 0.20 |

## 2a 3-D deformational flow (DCMIP 2012 test 1-1)

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lo | 6 d | 1 | – | 7.99e-05 | 0 | fail | 2.61, 1.00, 0.13 |
| lr | 6 d | 1 | – | 0.001296 | 0.00104 | fail | 2.61, 1.00, 0.13 |
| lu | 6 d | 1 | – | 0.000457 | 0.000286 | fail | 2.61, 1.00, 0.13 |
| q1_l1 | 12 d | 1 | – | 0.1584 | 0.121 | fail | 2.61, 1.00, 0.13 |
| q1_l2 | 12 d | 1 | – | 0.1435 | 0.0998 | fail | 2.61, 1.00, 0.13 |
| q1_linf | 12 d | 1 | – | 0.3214 | 0.1923 | fail | 2.61, 1.00, 0.13 |
| q2_l1 | 12 d | 1 | – | 0.0005732 | 0.0005 | fail | 2.61, 1.00, 0.13 |
| q2_l2 | 12 d | 1 | – | 0.006796 | 0.0056 | fail | 2.61, 1.00, 0.13 |
| q2_linf | 12 d | 1 | – | 0.2883 | 0.1967 | fail | 2.61, 1.00, 0.13 |
| q3_l1 | 12 d | 1 | – | 0.02532 | 0.0236 | fail | 2.61, 1.00, 0.13 |
| q3_l2 | 12 d | 1 | – | 0.2591 | 0.2519 | fail | 2.61, 1.00, 0.13 |
| q3_linf | 12 d | 1 | – | 0.8159 | 0.8589 | pass | 2.61, 1.00, 0.13 |
| q4_l1 | 12 d | 1 | – | 0.00118 | 0.0011 | fail | 2.61, 1.00, 0.13 |
| q4_l2 | 12 d | 1 | – | 0.01337 | 0.013 | fail | 2.61, 1.00, 0.13 |
| q4_linf | 12 d | 1 | – | 0.3924 | 0.399 | pass | 2.61, 1.00, 0.13 |
| sum_l1 | 12 d | 1 | – | 5.077e-05 | 0.0001 | pass | 2.61, 1.00, 0.13 |
| sum_l2 | 12 d | 1 | – | 0.0005916 | 0.001 | pass | 2.61, 1.00, 0.13 |
| sum_linf | 12 d | 1 | – | 0.03022 | 0.0403 | pass | 2.61, 1.00, 0.13 |

## 2b Overturning circulation (DCMIP 2012 test 1-2)

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q1_l1 | 24 h | 0.5 | – | 0.004985 | 0.0124 | pass | 0.16, 0.75, 0.74 |
| q1_l1 | 24 h | 1 | – | 0.04106 | 0.0411 | pass | 0.16, 0.75, 0.74 |
| q1_l2 | 24 h | 0.5 | – | 0.007581 | 0.0159 | pass | 0.16, 0.75, 0.74 |
| q1_l2 | 24 h | 1 | – | 0.06348 | 0.0536 | fail | 0.16, 0.75, 0.74 |
| q1_linf | 24 h | 0.5 | – | 0.02979 | 0.0473 | pass | 0.16, 0.75, 0.74 |
| q1_linf | 24 h | 1 | – | 0.2107 | 0.1575 | fail | 0.16, 0.75, 0.74 |

## 3 Terminator chemistry: error of the total X + 2 X₂

| quantity | time | Δλ (°) | CN | ours | CAM-FV | verdict | max zonal, meridional (and vertical) Courant number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l2 | 12 d | 1.25 | – | 3.711e-05 | 0.00139 | pass | 1.04, 0.40 |
| l2 | 3 d | 1.25 | – | 7.81e-09 | 0.00217 | pass | 1.04, 0.40 |
| l2 | 6 d | 1.25 | – | 1.002e-05 | 0.00174 | pass | 1.04, 0.40 |
| l2 | 9 d | 1.25 | – | 6.46e-05 | 0.00144 | pass | 1.04, 0.40 |
| linf | 12 d | 1.25 | – | 0.0009534 | 0.0335 | pass | 1.04, 0.40 |
| linf | 3 d | 1.25 | – | 3.683e-07 | 0.0863 | pass | 1.04, 0.40 |
| linf | 6 d | 1.25 | – | 0.0007953 | 0.0499 | pass | 1.04, 0.40 |
| linf | 9 d | 1.25 | – | 0.003958 | 0.0303 | pass | 1.04, 0.40 |

## Convergence rates (reported, not judged)

Least squares over the grids run, the same ones for both.

| CN | error | grids | ours | CAM-FV |
| --- | --- | --- | --- | --- |
| 0.2 | l2 | 5 | 3.31 | 1.58 |
| 0.2 | linf | 5 | 3.19 | 1.23 |
| 0.8 | l2 | 4 | 3.11 | 1.86 |
| 0.8 | linf | 4 | 3.04 | 1.47 |
| 1.2 | l2 | 6 | 3.10 | 1.96 |
| 1.2 | linf | 6 | 3.08 | 1.56 |

## Not run

- 2b at 2°

![0a07477-colella_sekora-centred4-convergence](0a07477-colella_sekora-centred4-convergence.png)

![0a07477-colella_sekora-centred4-filaments](0a07477-colella_sekora-centred4-filaments.png)
