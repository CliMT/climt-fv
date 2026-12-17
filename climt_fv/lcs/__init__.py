"""The book's linear continuously stratified (LCS) model on climt-fv's shallow water.

McCreary & Shetye, *Observations and dynamics of circulations in the North
Indian Ocean*: each vertical mode is a linear 1½-layer shallow-water run
(``domain``), ``driver`` runs several modes to common frame times, and
``waves`` builds the initial states of the free-wave experiments.
"""

from climt_fv.lcs.domain import (BETA_EQ, BOOK_SPONGE, MIN_CELLS_PER_DEFORMATION_RADIUS,
                                 MIN_CELLS_PER_EQUATORIAL_RADIUS, MODE1, OMEGA, RE, RHO0, SMOOTH_SPONGE, Domain,
                                 G, Mode, h_from_p, p_from_h, sea_level)
from climt_fv.lcs.driver import CELL_STEPS_BUDGET, ModeRun, book_frame, estimate, run_mode, run_modes
from climt_fv.lcs.waves import (coastal_kelvin, cosine_bump, equatorial_kelvin, free_wave_fields, group_velocity,
                                hermite_function, k_of_omega, omega_of_k, rossby_packet, yanai_k, yanai_packet)

__all__ = ["BETA_EQ", "BOOK_SPONGE", "CELL_STEPS_BUDGET", "MIN_CELLS_PER_DEFORMATION_RADIUS",
           "MIN_CELLS_PER_EQUATORIAL_RADIUS", "MODE1", "OMEGA", "RE", "RHO0", "SMOOTH_SPONGE", "Domain", "G",
           "Mode", "ModeRun", "book_frame", "coastal_kelvin", "cosine_bump", "equatorial_kelvin", "estimate",
           "free_wave_fields", "group_velocity", "h_from_p", "hermite_function", "k_of_omega", "omega_of_k",
           "p_from_h", "rossby_packet", "run_mode", "run_modes", "sea_level", "yanai_k", "yanai_packet"]
