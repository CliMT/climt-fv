"""Published columns: ``cases.<name>(...) -> (config, params)``."""

from climt_fv.column.model import Config, Params
from climt_fv.grey import Grey
from climt_fv.planet import Planet


def ding_pierrehumbert(dry_mass=1e4, humidity=1., levels=480):
    """The saturated column of Ding and Pierrehumbert (2016), *Convection in condensible-rich atmospheres*, ApJ 822, 24:
    water vapour of .1 m2/kg over a background of optical depth 1.2, at 9.8 m/s2.

    With 1e4 kg/m2 of dry air they find a peak of 258 W/m2 at 320 K, and 210 W/m2 at high temperature; with 62.1 kg/m2 a
    steady state at 279.89 K under 208.5 W/m2. The constants of water and dry air, the top at 1 Pa and the rounding of
    the tropopause over 4 K are ours."""
    planet = Planet.earth()._replace(g0=9.8, t_ref=273.16, latent_ref=2.5e6)
    grey = Grey(kappa_vap=.1, tau_background=1.2, stefan_boltzmann=5.670374e-8)
    params = Params(planet, grey, e_ref=611.66, dry_mass=dry_mass, humidity=humidity, p_top=1., rounding=4.)
    return Config(levels), params
