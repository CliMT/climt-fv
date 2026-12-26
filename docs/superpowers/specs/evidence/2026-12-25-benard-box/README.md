# The compressible Bénard box on `climt_fv.dycore`: what was measured

Prototype for [the plan](../../../plans/2026-12-25-benard-box.md); not model code. `box_on_dycore.py` is the physics on the dycore's public functions, the
other three files run it. Run with the repository and this folder on `PYTHONPATH`. Everything below was measured on 2026-12-25, on a shared machine under load.

## `box_checks.py space`: rates of change on rough states

```
kind    model            lattice    energy    mass      water   (over the sum of the sizes of the terms)
dry     hydrostatic      squares       7e-18     2e-17     0e+00
dry     hydrostatic      hexagons      4e-18     2e-17     0e+00
dry     non-hydrostatic  squares       2e-18     2e-17     0e+00
dry     non-hydrostatic  hexagons      7e-18     2e-17     0e+00
dilute  hydrostatic      squares       1e-17     2e-17     3e-17
dilute  hydrostatic      hexagons      4e-18     2e-17     6e-17
dilute  non-hydrostatic  squares       1e-17     2e-17     3e-17
dilute  non-hydrostatic  hexagons      6e-19     2e-17     6e-17
full    hydrostatic      squares       1e-17     3e-18     5e-18
full    hydrostatic      hexagons      2e-18     2e-17     1e-17
full    non-hydrostatic  squares       1e-17     3e-18     5e-18
full    non-hydrostatic  hexagons      3e-17     2e-17     1e-17
```

## `box_checks.py entropy`: exchange, production, and the formula of the design's section 6.1 (mW/m2/K)

```
dry: dS/dt = -336.364556 mW/m2/K; exchange + production differ by 2e-16 of the terms
  radiation                  -514.5208      0.0000
  sensible heat               174.7837      3.3725      3.3725
  friction                      0.0000      0.0000
  scheme: returned heat         0.0000      0.0000
  scheme: mixing                0.0000     -0.0000
full: dS/dt = 3257.557964 mW/m2/K; exchange + production differ by 3e-16 of the terms
  radiation                  -518.7722      0.0000
  sensible heat               190.0452      3.8511      3.8511
  friction                      0.0000      0.0000
  condensation                  0.0000    140.7244    140.7244
  re-evaporation                0.0000    557.0638    557.0638
  falling rain                429.2458   1424.1813
  evaporation                 995.0508     33.6935
  scheme: returned heat         0.0000      1.2974
  scheme: mixing                0.0000      1.1770
```

## `box_checks.py time`: energy not accounted for (W/m2)

```
12 x 12 x 12 cells of 667 m; W/m2 and kg/m2 not accounted for over 200 s; step in s
dry     hydrostatic      energy at 0.8, 0.4, 0.2 s: -5.78e-04 -6.39e-05 +3.18e-06  mass -3e-12 water +0e+00  rain 0 mm/day  largest w 0.0, wind 2.5 m/s  limit 1.16 s
dry     non-hydrostatic  energy at 0.8, 0.4, 0.2 s: -3.56e-04 -2.36e-05 +9.03e-06  mass -3e-12 water +0e+00  rain 0 mm/day  largest w 2.8, wind 1.5 m/s  limit 0.95 s
dilute  hydrostatic      energy at 0.8, 0.4, 0.2 s: -6.07e-03 -1.11e-03 -2.37e-04  mass -3e-12 water +0e+00  rain 1 mm/day  largest w 0.0, wind 8.8 m/s  limit 1.13 s
dilute  non-hydrostatic  energy at 0.8, 0.4, 0.2 s: +3.37e-02 +1.70e-02 +8.53e-03  mass -9e-13 water -3e-14  rain 222 mm/day  largest w 22.5, wind 12.6 m/s  limit 0.89 s
full    hydrostatic      energy at 0.8, 0.4, 0.2 s: +2.18e-02 +1.12e-02 +5.60e-03  mass +3e-12 water +0e+00  rain 438 mm/day  largest w 0.0, wind 6.1 m/s  limit 1.16 s
full    non-hydrostatic  energy at 0.8, 0.4, 0.2 s: +6.86e-02 +3.46e-02 +1.74e-02  mass +6e-12 water -3e-14  rain 791 mm/day  largest w 18.4, wind 11.9 m/s  limit 0.89 s
```

## `box_limits.py entropy`: the entropy budget over 200 s, terms taken at every, every 10th or every 40th step

```
dry   dt 0.8: change   172.4716 mW/m2/K, sizes of terms 1166.9; gap with every 1: -0.0022, every 10: -0.3194, every 40: -0.3835
dry   dt 0.4: change   172.4555 mW/m2/K, sizes of terms 1166.9; gap with every 1: -0.0011, every 10: -0.1589, every 40: -0.3565
   production friction 0.07, radiation 0.00, scheme: mixing 0.00, scheme: returned heat 7.68, sensible heat 7.75
full  dt 0.8: change 18478.4432 mW/m2/K, sizes of terms 19555.1; gap with every 1: -4.3715, every 10: -82.3988, every 40: -89.9959
full  dt 0.4: change 18476.4414 mW/m2/K, sizes of terms 19550.9; gap with every 1: -2.1795, every 10: -41.1805, every 40: -87.0742
   production condensation 136.40, evaporation 391.47, falling rain 3032.82, friction 4.72, radiation 0.00, re-evaporation 3951.18, scheme: mixing 1867.60, scheme: returned heat 1169.00, sensible heat 11.18
```

## `box_limits.py thin`: Nu of dry rolls in a thin layer (Boussinesq: 2.2656 full, 1.6124 hydrostatic)

`climt_fv.benard` itself gives 2.3030 and 1.6325 on the same 24 levels with the same `centred2` faces, so most of the difference from the reference is the grid's.

```
full Ra 10000 24^2 contrast 0.2: depth 3070 m, 14231 steps of 0.167 s, Nu 2.3054 (a quarter of the run earlier 2.3052)
full Ra 10000 24^2 contrast 0.1: depth 1535 m, 27406 steps of 0.087 s, Nu 2.3132 (a quarter of the run earlier 2.3131)
hydrostatic Ra 2000 24^2 contrast 0.2: depth 3070 m, 14942 steps of 0.238 s, Nu 1.6759 (a quarter of the run earlier 1.6759)
hydrostatic Ra 2000 24^2 contrast 0.1: depth 1535 m, 28923 steps of 0.123 s, Nu 1.6583 (a quarter of the run earlier 1.6583)
```

## `box_steady.py`: how long a box takes to come to a balance

The last column is the time since the start. "Air gains" is the energy the air still gains, W/m2; at balance it is 0.

```
strong full full | hour | W/m2: radiation, slab loses | rain, evaporation mm/day | air gains | returned heat | largest w, wind, T_s
  1.0  -22234.8    9221.4    338.2     94.1 -13013.4   41.60    12.9    4.5  299.87   14 s
  2.0  -20638.3   10476.2    353.9    130.1 -10162.1   43.84    15.7    4.3  299.67   26 s
  3.0  -19155.5   10156.6    315.0    150.5  -8998.9   43.38    13.9    4.1  299.44   37 s
  4.0  -17819.4    9875.6    282.5    165.0  -7943.8   77.10    20.1    6.5  299.18   49 s
  5.0  -16641.4    9650.7    254.5    175.9  -6990.7  102.56    17.6    5.3  298.90   60 s
  6.0  -15596.2    9535.2    233.4    183.5  -6061.0  100.39    15.8    7.9  298.60   71 s
  7.0  -14679.0    9551.0    220.4    187.6  -5127.9  159.44    20.7    7.6  298.28   83 s
  8.0  -13931.6    9644.5    212.3    190.5  -4287.0  149.90    17.8    6.1  297.95   94 s
  9.0  -13292.3    9720.8    206.0    191.4  -3571.5  170.61    18.5    7.4  297.62   108 s
 10.0  -12767.5    9879.5    204.8    190.6  -2888.0  177.17    19.5   11.0  297.28   120 s
 11.0  -12318.6    9832.8    196.4    189.2  -2485.8  254.83    26.4    9.2  296.93   132 s
 12.0  -11950.3    9877.7    193.6    187.4  -2072.6  252.65    27.2   13.3  296.58   144 s
 13.0  -11640.5    9897.8    190.5    184.7  -1742.8  236.27    22.1    9.7  296.23   156 s
 14.0  -11365.5    9869.7    186.9    182.0  -1495.9  268.23    22.6   11.6  295.88   168 s
 15.0  -11137.6    9765.2    180.5    179.1  -1372.4  255.89    20.2   13.1  295.53   180 s
 16.0  -10926.3    9789.4    179.8    176.2  -1136.9  267.53    25.4   10.6  295.19   191 s
 17.0  -10751.5    9713.8    176.0    173.4  -1037.7  205.22    19.0    8.4  294.84   201 s
 18.0  -10579.7    9736.2    176.1    170.1   -843.4  317.65    25.8   12.1  294.50   211 s
 19.0  -10433.8    9557.2    168.2    167.4   -876.6  275.30    26.5   10.3  294.16   221 s
 20.0  -10297.1    9532.9    167.2    164.2   -764.2  286.87    23.9   14.6  293.82   230 s
 21.0  -10172.8    9479.8    164.5    160.9   -693.0  272.46    17.9   13.3  293.48   238 s
 22.0  -10051.2    9274.1    156.0    158.1   -777.2  271.30    24.5    9.9  293.15   248 s
 23.0   -9942.5    9305.9    157.5    155.1   -636.5  257.87    21.4   12.2  292.82   256 s
 24.0   -9826.4    9249.3    156.0    151.9   -577.1  291.91    24.2   12.2  292.49   265 s
```

```
strong dry hydrostatic | hour | W/m2: radiation, slab loses | rain, evaporation mm/day | air gains | returned heat | largest w, wind, T_s
  1.0  -21211.3    1049.6      0.0      0.0 -20161.7   18.43     0.0    3.4  299.96   10 s
  2.0  -18210.1    2220.0      0.0      0.0 -15990.1   48.86     0.0    5.7  299.88   18 s
  3.0  -15833.4    3179.8      0.0      0.0 -12653.6   80.76     0.0    6.3  299.77   26 s
  4.0  -13953.8    3954.9      0.0      0.0  -9998.9  129.27     0.0   10.3  299.63   34 s
  5.0  -12469.3    4574.6      0.0      0.0  -7894.6  145.66     0.0    9.3  299.46   42 s
  6.0  -11297.3    5067.3      0.0      0.0  -6229.9  173.38     0.0   10.8  299.28   51 s
  7.0  -10372.2    5451.5      0.0      0.0  -4920.8  196.81     0.0   10.2  299.08   58 s
  8.0   -9640.8    5747.4      0.0      0.0  -3893.4  231.43     0.0   11.1  298.88   66 s
  9.0   -9061.9    5978.2      0.0      0.0  -3083.7  267.49     0.0    9.7  298.66   74 s
 10.0   -8602.9    6153.1      0.0      0.0  -2449.8  256.43     0.0   11.3  298.44   82 s
 11.0   -8237.8    6288.1      0.0      0.0  -1949.7  261.86     0.0    9.9  298.21   89 s
 12.0   -7946.4    6384.3      0.0      0.0  -1562.1  286.03     0.0    9.6  297.98   98 s
 13.0   -7712.8    6457.0      0.0      0.0  -1255.7  262.75     0.0   11.7  297.75   106 s
 14.0   -7523.9    6502.6      0.0      0.0  -1021.3  262.19     0.0   11.1  297.52   115 s
 15.0   -7369.7    6534.6      0.0      0.0   -835.1  298.92     0.0   14.6  297.28   123 s
 16.0   -7242.9    6550.2      0.0      0.0   -692.7  229.98     0.0   10.4  297.04   131 s
 17.0   -7136.9    6554.3      0.0      0.0   -582.6  289.39     0.0   13.6  296.81   139 s
 18.0   -7047.2    6550.2      0.0      0.0   -497.0  262.17     0.0   11.5  296.57   148 s
 19.0   -6970.4    6542.5      0.0      0.0   -427.8  268.81     0.0   11.5  296.34   155 s
 20.0   -6903.9    6530.0      0.0      0.0   -373.9  234.38     0.0   12.5  296.10   164 s
 21.0   -6845.0    6516.4      0.0      0.0   -328.6  277.71     0.0   13.5  295.87   171 s
 22.0   -6794.6    6515.8      0.0      0.0   -278.8  289.17     0.0   13.5  295.63   179 s
 23.0   -6751.3    6510.0      0.0      0.0   -241.3  272.17     0.0   13.8  295.40   187 s
 24.0   -6713.4    6500.5      0.0      0.0   -212.9  270.15     0.0   14.9  295.16   195 s
```

```
weak full hydrostatic | hour | W/m2: radiation, slab loses | rain, evaporation mm/day | air gains | returned heat | largest w, wind, T_s
  2.0    -159.4      85.3      0.0      9.0    -74.1    0.08     0.0    1.7  298.15   12 s
  4.0    -159.1      75.5      0.0      7.8    -83.6    0.03     0.0    1.3  298.15   22 s
  6.0    -158.9      67.2      0.0      6.7    -91.7    0.04     0.0    1.2  298.15   31 s
  8.0    -158.7     115.6      2.1      7.1    -43.1    1.48     0.0    5.8  298.15   40 s
 10.0    -158.6     134.9      2.5      8.0    -23.7    0.45     0.0    4.5  298.15   49 s
 12.0    -158.4      98.4      1.1      7.2    -60.1    1.55     0.0    7.1  298.15   58 s
 14.0    -158.4     127.5      2.5      6.8    -30.8    0.65     0.0    5.6  298.15   68 s
 16.0    -158.6     385.4     13.7      6.9    226.8    1.59     0.0   10.5  298.15   77 s
 18.0    -158.8     174.8      4.2      7.2     16.0    1.21     0.0   12.8  298.15   86 s
 20.0    -158.8     149.4      3.2      6.7     -9.4    1.66     0.0    9.9  298.15   95 s
 22.0    -158.9     258.4      8.1      6.5     99.5    2.93     0.0   10.5  298.15   105 s
 24.0    -159.1     238.1      7.1      6.8     79.0    1.53     0.0   12.0  298.15   116 s
 26.0    -159.2     234.7      6.9      6.9     75.5    0.71     0.0   15.7  298.15   125 s
 28.0    -159.4     183.8      4.9      6.4     24.5    0.58     0.0   14.4  298.15   134 s
 30.0    -159.3     162.6      4.0      6.3      3.3    0.66     0.0   13.8  298.15   144 s
 32.0    -159.5     332.9     11.4      6.5    173.4    1.46     0.0   14.8  298.15   153 s
 34.0    -159.7     127.7      2.4      6.4    -32.0    0.98     0.0   12.2  298.15   163 s
 36.0    -159.6     112.8      1.9      6.1    -46.8    0.70     0.0   11.4  298.15   172 s
 38.0    -159.4     124.9      2.6      5.8    -34.5    0.94     0.0   10.1  298.15   181 s
 40.0    -159.5     252.9      8.2      5.8     93.4    1.26     0.0   16.6  298.15   190 s
 42.0    -159.8     308.5     10.6      5.9    148.7    2.13     0.0   13.9  298.15   199 s
 44.0    -160.2     397.5     14.4      6.0    237.3    1.72     0.0   14.9  298.15   207 s
 46.0    -160.6     202.5      5.8      6.0     41.9    1.43     0.0   16.9  298.15   215 s
 48.0    -160.5     114.5      2.0      5.9    -46.0    1.07     0.0   16.9  298.15   223 s
```

## `box_checks.py cost`

```
dry  (24, 24, 24)   hydrostatic    27.6 ms a step; max_stable_dt 1.41 s
dry  (24, 24, 24)   full           37.5 ms a step; max_stable_dt 0.60 s
dry  (40, 1, 128)   hydrostatic    12.6 ms a step; max_stable_dt 3.99 s
dry  (40, 1, 128)   full           17.4 ms a step; max_stable_dt 0.39 s
full (24, 24, 24)   hydrostatic    38.6 ms a step; max_stable_dt 1.40 s
full (24, 24, 24)   full           46.0 ms a step; max_stable_dt 0.60 s
full (40, 1, 128)   hydrostatic    16.8 ms a step; max_stable_dt 3.97 s
full (40, 1, 128)   full           23.7 ms a step; max_stable_dt 0.39 s
```

## The same on the dycore with pull request 12

Everything above was measured on `main` at c92d90b. Pull request 12 (commit 3ce34d0) weights the pressure between two layers by mass. With it the
space checks still close to round-off and the instantaneous entropy check prints the same. `box_steady.py` and `cost` were not repeated. The others:

```
12 x 12 x 12 cells of 667 m; W/m2 and kg/m2 not accounted for over 200 s; step in s
dry     hydrostatic      energy at 0.8, 0.4, 0.2 s: -5.79e-04 -6.41e-05 +3.18e-06  mass -2e-12 water +0e+00  rain 0 mm/day  largest w 0.0, wind 2.4 m/s  limit 1.16 s
dry     non-hydrostatic  energy at 0.8, 0.4, 0.2 s: -3.48e-04 -2.27e-05 +9.09e-06  mass -3e-12 water +0e+00  rain 0 mm/day  largest w 2.8, wind 1.5 m/s  limit 0.95 s
dilute  hydrostatic      energy at 0.8, 0.4, 0.2 s: -6.02e-03 -1.10e-03 -2.39e-04  mass -4e-12 water +0e+00  rain 1 mm/day  largest w 0.0, wind 9.4 m/s  limit 1.13 s
dilute  non-hydrostatic  energy at 0.8, 0.4, 0.2 s: +2.23e-02 +1.14e-02 +5.73e-03  mass +6e-12 water +6e-14  rain 209 mm/day  largest w 21.9, wind 12.4 m/s  limit 0.89 s
full    hydrostatic      energy at 0.8, 0.4, 0.2 s: +2.24e-02 +1.14e-02 +5.75e-03  mass -3e-12 water -1e-13  rain 441 mm/day  largest w 0.0, wind 5.9 m/s  limit 1.16 s
full    non-hydrostatic  energy at 0.8, 0.4, 0.2 s: +8.02e-02 +4.05e-02 +2.03e-02  mass +5e-12 water -9e-14  rain 795 mm/day  largest w 16.8, wind 12.2 m/s  limit 0.90 s
```

```
dry   dt 0.8: change   173.2364 mW/m2/K, sizes of terms 1167.7; gap with every 1: -0.0022, every 10: -0.3165, every 40: -0.3608
dry   dt 0.4: change   173.2204 mW/m2/K, sizes of terms 1167.7; gap with every 1: -0.0011, every 10: -0.1584, every 40: -0.3487
   production friction 0.07, radiation 0.00, scheme: mixing 0.00, scheme: returned heat 7.90, sensible heat 7.76
full  dt 0.8: change 18564.3614 mW/m2/K, sizes of terms 19641.5; gap with every 1: -4.5148, every 10: -83.5656, every 40: -87.1225
full  dt 0.4: change 18562.3279 mW/m2/K, sizes of terms 19637.2; gap with every 1: -2.2521, every 10: -41.7537, every 40: -86.7532
   production condensation 139.30, evaporation 394.83, falling rain 3048.94, friction 4.75, radiation 0.00, re-evaporation 4044.20, scheme: mixing 1857.89, scheme: returned heat 1123.99, sensible heat 11.18
```

```
full Ra 10000 24^2 contrast 0.2: depth 3070 m, 14231 steps of 0.167 s, Nu 2.3053 (a quarter of the run earlier 2.3052)
full Ra 10000 24^2 contrast 0.1: depth 1535 m, 27406 steps of 0.087 s, Nu 2.3132 (a quarter of the run earlier 2.3131)
```

```
hydrostatic Ra 2000 24^2 contrast 0.2: depth 3070 m, 14942 steps of 0.238 s, Nu 1.6759 (a quarter of the run earlier 1.6759)
hydrostatic Ra 2000 24^2 contrast 0.1: depth 1535 m, 28923 steps of 0.123 s, Nu 1.6583 (a quarter of the run earlier 1.6583)
```
