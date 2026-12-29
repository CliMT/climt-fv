# The runaway threshold of a saturated column

How much sunlight can a wet planet absorb before its ground warms without end? `climt_fv.column` answers this for a single column of grey gas, in seconds.

**The idea.** The ground warms until the planet emits what it absorbs:

    C dT/dt = S − OLR(T)

T is the temperature of the ground, S the absorbed sunlight and OLR(T) the emission to space of the column above it. Warmer air holds more vapour, and vapour hides the ground. So OLR(T) does not rise for ever: it has a peak and then falls to the emission of pure steam. If S is below the peak, there is a cool steady state. If S is above it, there is none. The peak is the **runaway threshold**. (With very little dry air, up to about 20 kg/m², there is no peak: the emission rises to that of steam, 207 W/m² here, and this limit is the threshold. `threshold` then raises an error that says so; read the limit from `olr` at a high temperature.)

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
2. **Vapour** is `humidity` times saturation. Above the cold trap it keeps the share it has there. The trap is the smallest share on the way up, so a dry layer in mid-air dries everything above it.
3. **Pressure** at the ground is the one with which the column holds the given mass of dry air.
4. **Emission** is that of the ground and of every layer, each dimmed by the optical depth above it (`climt_fv.grey`): OLR = σT⁴ exp(−τ) at the ground + ∫ σT⁴ exp(−τ) dτ. The background has a **fixed optical depth**, however much air there is.

## Thresholds

W/m², and the temperature of the ground there, with 240 levels:

| Dry air, kg/m² | Humidity 1 | 0.8 | 0.6 |
|---|---|---|---|
| 62.1 | 209.4 at 281 K | 217.5 at 284 K | none |
| 1000 | 228.6 at 287 K | 235.8 at 289 K | 246.0 at 293 K |
| 3000 | 241.5 at 299 K | 249.0 at 300 K | 259.2 at 301 K |
| 10⁴ | 256.5 at 318 K | 264.7 at 318 K | 275.8 at 319 K |

Drier air raises the threshold, since there is less vapour to hide the ground.

**Dry air raises it only because the background is thinned.** The table keeps the optical depth of the background at 1.2, as the published cases do, so each kg of air absorbs less when there is more of it. If each kg absorbs the same, twice the dry air comes with twice the background, and the threshold of thick air stays where it is:

```python
twice = params._replace(dry_mass=2 * params.dry_mass)
twice_all = twice._replace(grey=params.grey._replace(tau_background=2 * params.grey.tau_background))
between = (260., 380.)
print(f"twice the dry air: {column.threshold(twice, config, between).olr - top.olr:+.1f} W/m2; "
      f"and twice the background: {column.threshold(twice_all, config, between).olr - top.olr:+.1f} W/m2")
assert abs(column.threshold(twice_all, config, between).olr - top.olr) < .5
```

The reason: once the ground is hidden, the emission depends only on the pseudoadiabat, T(p). More dry air below only changes which ground temperature belongs to which pseudoadiabat. The highest emission over all of them stays.

**Not every column exists.** "None" in the table does not say that a planet with this air cannot run away. On a saturated pseudoadiabat the pressure is at least the saturation pressure, so at humidity 0.6 at least 0.4 of the molecules are dry air. With only 62.1 kg/m² of dry air that is impossible above 282 K, and the emission still rises there. `olr` and `profile` give NaN for such columns, and `threshold` raises an error if it finds no peak before them. Real steam below saturation can have a lower pressure, but then it does not lie on a saturated pseudoadiabat, and this column cannot describe it.

## What moves the threshold

At the peak, the emission does not change with the temperature of the ground. So a small change of any parameter moves the threshold by as much as it changes the emission at the temperature of the peak:

    d(threshold)/da = ∂OLR/∂a    at the peak, for every parameter a

One reverse pass of JAX gives it for all parameters, and for the humidity of every level:

    top, gradient = column.threshold_gradient(params, config)

`gradient` has the fields of `params`, each in its own unit; it needs 64-bit JAX. For `dry_mass`, m · d(threshold)/dm is 12.4 W/m² at 10⁴ kg/m², so a doubling should give 12.4 ln 2 = 8.6. It gives 8.4. Thresholds computed again after real changes, minus those above at humidity 1, in W/m²:

| Dry air, kg/m² | Twice the dry air, same background | Twice both | Humidity 0.9 | Vapour 10 % more opaque |
|---|---|---|---|---|
| 62.1 | +3.6 | +0.1 | +3.7 | −3.1 |
| 1000 | +8.0 | +0.2 | +3.3 | −3.0 |
| 3000 | +8.6 | +0.2 | +3.5 | −3.1 |
| 10⁴ | +8.4 | +0.2 | +3.8 | −3.4 |

The gradient by the humidity of a single level has a spike at the cold trap, because that one level sets the vapour of the whole stratosphere. Do not read it as the effect of that layer's own humidity.

**A trap.** With a sharp tropopause the gradient agreed with tiny changes of the dry air to nine digits, and was wrong by a factor of 3 for a change of 1 %: the tropopause jumped from one level to the next. `Params.rounding` rounds it over 4 K. That is not free: against a rounding of 0.25 K it lowers the threshold by 0.7 W/m² at 10⁴ kg/m², 0.5 at 1000 and 0.1 at 62.1. If you change the column, test its gradients with changes of 1 and 10 %.

## What it leaves out

Real thresholds need more than grey gas, which has no window and no pressure broadening. There are no clouds and no ice, and all sunlight reaches the ground. The structure is prescribed, so the column cannot say which humidity or which stratosphere a planet will have. With the top at 1 Pa the emission is within 0.05 W/m² of that with a top at 0.001 Pa.
