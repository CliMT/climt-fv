# The runaway threshold of a saturated column

How much sunlight can a wet planet absorb before its ground warms without end? `climt_fv.column` answers this for a single column of grey gas, in seconds.

**The idea.** The ground warms until the planet emits what it absorbs:

    C dT/dt = S − OLR(T)

T is the temperature of the ground, S the absorbed sunlight and OLR(T) the emission to space of the column above it. Warmer air holds more vapour, and vapour hides the ground. So OLR(T) does not rise for ever: it has a peak and then falls to the emission of pure steam. If S is below the peak, there is a cool steady state. If S is above it, there is none. The peak is the **runaway threshold**.

## Finding it

```python
import numpy as np
from climt_fv import column

config, params = column.cases.ding_pierrehumbert(dry_mass=1e4, levels=240)      # kg/m2 of dry air
top = column.threshold(params, config)
print(f"highest emission {top.olr:.1f} W/m2, over a ground at {top.t_ground:.1f} K")
assert abs(top.olr - 256.5) < .3

t_ground = np.array([280., 300., 320., 360., 420.])
emission = column.olr(t_ground, params, config)
assert np.all(emission < top.olr)
```

This is the case of Ding and Pierrehumbert (2016, ApJ 822, 24), who find 258 W/m² at 320 K, and 210 W/m² at high temperature (211.5 here, at 420 K). `column.profile` gives pressure, temperature and vapour at every level, and `column.Params` takes any planet, opacity and humidity.

## What the column assumes

The structure is prescribed. It is what convection would bring about, not the result of a convection scheme.

1. **Temperature** follows the saturated pseudoadiabat up from the ground, for any share of vapour (`climt_fv.dycore.moist`). It is never lower than the skin of a grey gas, (OLR / 2σ)^¼.
2. **Vapour** is `humidity` times saturation. Above the cold trap it keeps the share it has there.
3. **Pressure** at the ground is the one with which the column holds the given mass of dry air.
4. **Emission** is that of the ground and of every layer, each dimmed by the optical depth above it (`climt_fv.grey`): OLR = σT⁴ exp(−τ) at the ground + ∫ σT⁴ exp(−τ) dτ.

## Thresholds

W/m², and the temperature of the ground there, with 240 levels:

| Dry air, kg/m² | Humidity 1 | 0.8 | 0.6 |
|---|---|---|---|
| 62.1 | 209.4 at 281 K | 217.5 at 284 K | none |
| 1000 | 228.6 at 287 K | 235.8 at 289 K | 246.0 at 293 K |
| 3000 | 241.5 at 299 K | 249.0 at 300 K | 259.2 at 301 K |
| 10⁴ | 256.5 at 318 K | 264.7 at 318 K | 275.8 at 319 K |

Dry air raises the threshold, and so does drier air.

**Not every column exists.** "None" in the table does not say that a planet with this air cannot run away. On a saturated pseudoadiabat the pressure is at least the saturation pressure, so at humidity 0.6 at least 0.4 of the molecules are dry air. With only 62.1 kg/m² of dry air that is impossible above 282 K, and the emission still rises there. `olr` and `profile` give NaN for such columns, and `threshold` raises an error if it finds no peak before them. Real steam below saturation can have a lower pressure, but then it does not lie on a saturated pseudoadiabat, and this column cannot describe it.

## What moves the threshold

At the peak, the emission does not change with the temperature of the ground. So a small change of any parameter moves the threshold by as much as it changes the emission at the temperature of the peak:

    d(threshold)/da = ∂OLR/∂a    at the peak, for every parameter a

One reverse pass of JAX gives it for all parameters, and for the humidity of every level:

    top, gradient = column.threshold_gradient(params, config)

`gradient` has the fields of `params`, each in its own unit; it needs 64-bit JAX. From it, in W/m² at humidity 1:

| Dry air, kg/m² | Twice the dry air | Humidity 10 % lower | Vapour 10 % more opaque |
|---|---|---|---|
| 62.1 | +3.2 | +3.5 | −3.3 |
| 1000 | +7.5 | +3.1 | −3.2 |
| 3000 | +8.5 | +3.3 | −3.3 |
| 10⁴ | +8.6 | +3.6 | −3.6 |

These are slopes, times the change. The thresholds above confirm the first column: from 3000 to 10⁴ kg/m² they rise by 8.6 W/m² per doubling.

**A trap.** With a sharp tropopause the gradient agreed with tiny changes of the dry air to nine digits, and was wrong by a factor of 3 for a change of 1 %: the tropopause jumped from one level to the next. `Params.rounding` rounds it over 4 K. If you change the column, test its gradients with changes of 1 and 10 %.

## What it leaves out

Real thresholds need more than grey gas, which has no window and no pressure broadening. There are no clouds and no ice, and all sunlight reaches the ground. The structure is prescribed, so the column cannot say which humidity or which stratosphere a planet will have. With the top at 1 Pa the emission is within 0.05 W/m² of that with a top at 0.001 Pa.
