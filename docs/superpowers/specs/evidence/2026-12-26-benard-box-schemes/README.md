# The compressible Bénard box: does the scheme or the flow set the returned heat?

Evidence for [the page](../../../../benard_hierarchy.md), section 7; not model code. `scheme_or_flow.py` starts from the spun-up states of
`scripts/experiments/benard_stress_test.py` (`debug_data/benard/`, not in the repository; the script makes missing ones). Its docstring says what
it does. Measured on 2026-12-26 at commit 58949bf, on efficiency cores, in about 7 minutes. "full" before the comma is vapour and rain with weight.

```
returned heat, W/m2: at the spun-up state, in the run
dry, full model: centred2  -0.4, 0.3; upwind3  316.2, 308.9; upwind3 monotone 353.5, 297.5; upwind5  184.2, 303.5; weno5z  437.7, 313.2; kinetic energy of u and v 7.63e+04 J/m2; drag of the ground 8.8
dry, hydrostatic: centred2  -0.5, 0.3; upwind3  272.1, 287.7; upwind3 monotone 297.1, 289.0; upwind5  172.1, 282.1; weno5z  345.7, 292.7; kinetic energy of u and v 8.35e+04 J/m2; drag of the ground 11.5
dilute, full model: centred2  -0.4, 0.1; upwind3  340.5, 314.7; upwind3 monotone 365.8, 313.9; upwind5  195.0, 309.0; weno5z  487.5, 324.1; kinetic energy of u and v 9.89e+04 J/m2
dilute, hydrostatic: centred2  -0.4, -0.1; upwind3  220.5, 192.3; upwind3 monotone 240.7, 207.1; upwind5  142.9, 179.9; weno5z  286.7, 197.0; kinetic energy of u and v 8.11e+04 J/m2
full, full model: centred2  -0.3, 0.1; upwind3  314.5, 306.3; upwind3 monotone 338.7, 304.2; upwind5  183.8, 298.2; weno5z  444.6, 317.1; kinetic energy of u and v 9.45e+04 J/m2; drag of the ground 6.9
full, hydrostatic: centred2  -0.3, 0.2; upwind3  161.2, 184.3; upwind3 monotone 176.1, 190.4; upwind5  103.0, 174.9; weno5z  204.4, 182.6; kinetic energy of u and v 6.45e+04 J/m2; drag of the ground 6.7

vapour with weight, hydrostatic, last half hour of 1 h with each scheme
centred2 : kinetic energy of u and v 597 kJ/m2, growing by 175 W/m2; returned heat 1 W/m2, 'upwind3' would return 12920; mixing x 300 K with a floor of 1e-30: -3192, 1e-20: -1980, 1e-10: -768, 1e-06: -283 W/m2; cells without vapour 33.8%
upwind3 : kinetic energy of u and v 72 kJ/m2, growing by -5 W/m2; returned heat 184 W/m2, 'upwind3' would return 184; mixing x 300 K with a floor of 1e-30: -3, 1e-20: 59, 1e-10: 120, 1e-06: 145 W/m2; cells without vapour 1.1%
upwind3 monotone: kinetic energy of u and v 75 kJ/m2, growing by -0 W/m2; returned heat 181 W/m2, 'upwind3' would return 159; mixing x 300 K with a floor of 1e-30: 214, 1e-20: 214, 1e-10: 214, 1e-06: 214 W/m2; cells without vapour 0.0%
upwind5 : kinetic energy of u and v 85 kJ/m2, growing by 2 W/m2; returned heat 174 W/m2, 'upwind3' would return 284; mixing x 300 K with a floor of 1e-30: -186, 1e-20: -70, 1e-10: 46, 1e-06: 93 W/m2; cells without vapour 1.7%
weno5z : kinetic energy of u and v 57 kJ/m2, growing by 7 W/m2; returned heat 172 W/m2, 'upwind3' would return 141; mixing x 300 K with a floor of 1e-30: 194, 1e-20: 195, 1e-10: 196, 1e-06: 197 W/m2; cells without vapour 0.0%
```

- A scheme takes from one flow 0.57 to 1.43 times what `upwind3` takes, but in its own flow 0.94 to 1.04 times (`upwind5` and `weno5z`).
- With `centred2` the winds gain what the other schemes return as heat.
- The mixing part of the entropy budget depends on `climt_fv.benard.entropy._SHARE_FLOOR` (1e-20) wherever transport has left the vapour at zero or
  below. That can change its sign for `upwind5` and `upwind3`, not for `centred2`, and it changes nothing with the monotone limiter.
