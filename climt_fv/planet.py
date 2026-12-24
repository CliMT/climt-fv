"""Constants of a planet and its air, passed to the models and never imported as literals."""

from typing import NamedTuple


class Planet(NamedTuple):
    """SI units; heat capacities and gas constants are per kg. Traced under JAX."""

    radius: float           # m
    omega: float            # rotation rate, 1/s
    g0: float               # gravity at the reference radius, m/s2
    r_dry: float            # gas constant of dry air, J/kg/K
    cp_dry: float           # heat capacity of dry air at constant pressure, J/kg/K
    r_vap: float            # gas constant of vapour, J/kg/K
    cp_vap: float           # heat capacity of vapour at constant pressure, J/kg/K
    cp_cond: float          # heat capacity of condensate, J/kg/K
    latent_ref: float       # latent heat of condensation at t_ref, J/kg
    t_ref: float            # reference temperature, K
    p_ref: float            # reference pressure, Pa

    @classmethod
    def earth(cls):
        """Earth with water as the condensing species."""
        return cls(radius=6.371e6, omega=7.292e-5, g0=9.81, r_dry=287., cp_dry=1004., r_vap=461.5,
                   cp_vap=1860., cp_cond=4186., latent_ref=2.5e6, t_ref=300., p_ref=1e5)

    def diluted(self):
        """Vapour with the gas constant and heat capacity of dry air, condensate with its heat capacity.

        Vapour then changes nothing but its own budget. Condensate still loads the air: it has weight and no volume.
        The latent heat stays, and no longer varies with temperature.
        """
        return self._replace(r_vap=self.r_dry, cp_vap=self.cp_dry, cp_cond=self.cp_dry)
