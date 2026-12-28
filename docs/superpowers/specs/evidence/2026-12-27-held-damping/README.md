# Damping held over a step with acoustic sub-steps, and one cure for it and for sheared wind

27 December 2026. Two questions: the code review's CW-01 and PLP-04 (damping that is held over a step makes horizontal sound
grow), and issue 136 (sound grows in sheared wind). Nothing here is in the package; the choice is open.

## The answer

- **Held damping does not make sound grow in the package as it is.** The effect is real, but the off-centring of the vertical
  solve, 0.1 by default, damps the same waves more. With `off_centring=0` they do grow.
- **Sheared wind does, from about 0.62 of the limit.** The default step is 0.8 of it.
- **One cure removes both:** let the pressure that drives the wind run ahead by 0.05 of its change over the sub-step. It stops the
  growth in shear, stops the runs that failed, and leaves accuracy and gravity waves as they were.

## Held damping

Friction at the rate σ, held over a step in which a sound wave turns by the angle ω Δt, multiplies the wave's area by

    1 − (σ/ω) sin(ω Δt)

Up to half a turn this damps, beyond it feeds. At the limit of the split step the shortest horizontal wave turns by 5.6 radians, at
0.8 of it by 4.5, so waves beyond half a turn are there from 0.56 of the limit on. So far the review is right.

It then takes a wave with no vertical motion, which off-centring cannot damp. In the model off-centring does damp these waves, as the
last column shows, so they must move the layers up and down. I take the lid, a surface of constant pressure, to be the reason, but
have not derived it. *Measured* on the whole step of the model (`scan.py`), ln growth per step at 0.8 of the limit of the fastest-growing wave beyond half a turn:

| | held, as in the package | at every stage | held, `off_centring=0` |
|---|---|---|---|
| density current, 200 m, 75 m²/s | −2.9×10⁻³ | −4.4×10⁻³ | **+1.3×10⁻³** |
| box over a slab, 1 km, radiation 6 h | −4.0×10⁻³ | −4.1×10⁻³ | +7×10⁻⁷ |
| the same, 200 m | −1.6×10⁻³ | −1.7×10⁻³ | +1.1×10⁻⁵ |
| the same, 50 m | −5.6×10⁻⁴ | −5.7×10⁻⁴ | +9×10⁻⁶ |
| the same, 10 km | −2.4×10⁻² | −2.4×10⁻² | +3.0×10⁻⁴ |

The review gives +8.7×10⁻⁴ for the density current and +1.5×10⁻⁴ for the box of 10 km. Those are the size of the right column, not of
the left one. Its +7.3×10⁻⁴ for a slab under cells of 50 m I could not reproduce, in either column. The margin is smallest in fine
cells: from 10 km to 50 m it falls by a factor of 40.

What this does not show: damping much stronger than in these cases can win over off-centring. Conduction and viscosity between plates
did (`../2026-12-27-plates-substeps`), which is why they went to the stages.

## Sheared wind and the cure

In a sub-step the pressure pushes the wind twice, half before and half after the layers have moved. The cure changes the second push:

    p  →  p + 2 G (p − p at the start of the sub-step)

The change of the pressure is that of the divergence, so this damps divergence, and so sound; other split-explicit models do the same.
Isothermal air in 10 layers, cells of 1 km, wind from 60 m/s in the top layer to −20 m/s in the lowest; ln growth per step of the
fastest-growing sound:

| share of the limit | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|
| G = 0, as in the package | −0.004 | **+0.015** | **+0.023** | **+0.028** |
| G = 0.05 | −0.020 | −0.019 | −0.015 | −0.012 |
| G = 0.1 | −0.031 | −0.026 | −0.022 | −0.020 |

In cells of 500 m and 2 km the same: growth of up to 0.028 and 0.011 with G = 0, none with G = 0.05 at any share up to 0.9.

*Whole runs* (`runs.py shear`), the run between plates at Ra 10⁶ that failed, 2400 s, 3 kinds of noise, at 0.91 of the limit. The part
of w that changes sign with every step, which is this sound:

| G = 0 | G = 0.05 | G = 0.1 |
|---|---|---|
| fails; 23 m/s; 16 m/s | 0.005 m/s in all three | 0.005 m/s in all three |

*Accuracy* (`runs.py accuracy`), Ra 10⁴ after 300 s against short explicit steps, at 0.8 of the limit:

| G | error of w | error of the heat through the lid | energy not accounted for |
|---|---|---|---|
| 0 | 7.0×10⁻⁵ | 3.7×10⁻⁶ | 0.010 W/m² |
| 0.05 | 7.0×10⁻⁵ | 5×10⁻⁷ | 0.012 W/m² |
| 0.1 | 7.0×10⁻⁵ | 2.7×10⁻⁶ | 0.012 W/m² |
| 0.2 | 7.1×10⁻⁵ | 9.2×10⁻⁶ | 0.011 W/m² |

*Gravity waves.* `docs/acoustic_substeps.md` rejected this damping because gravity waves grow with it. That was without off-centring.
With 0.1 of it, ln growth per step of all slow waves, at 0.8 of the limit:

| isothermal air | G = 0 | G = 0.05 | G = 0.1 | G = 0.2 |
|---|---|---|---|---|
| at rest | round-off | round-off | 1.4×10⁻⁶ | 1.9×10⁻⁴ |
| wind of 20 m/s | round-off | round-off | round-off | 8.7×10⁻⁵ |
| wind from 60 to −20 m/s | round-off | round-off | round-off | 3.6×10⁻⁵ |

So 0.05 is enough, and 0.1 is already more than is good.

## Recommendation

Take the damping with G = 0.05, as a field of `DycoreConfig` beside `off_centring`. The other ways:

| | held damping | sheared wind | cost |
|---|---|---|---|
| **G = 0.05** | cured with a margin | cured | one more pressure kept per sub-step; results with sub-steps change |
| limit of 0.56 instead of 0.8 | cured | cured | steps 1.4 times shorter for every run with sub-steps |
| all damping at the stages | cured | **stays** | processes evaluated three times per step |
| only a warning in the documents | needs nothing | stays | users must choose `safety=.5` |

**Not tested:** squares and hexagons, moist air, uneven layers, tilted ground, wind stronger than 60 m/s, and JAX gradients through the
changed sub-step. These belong to the work of building it.

## Files

`scan.py` the growth of all waves, from the derivative of the model's whole step; `runs.py` whole runs and accuracy; `run_all.sh`,
`run_runs.sh` everything (some hours on six efficiency cores of a busy machine); `output/` what they printed.
