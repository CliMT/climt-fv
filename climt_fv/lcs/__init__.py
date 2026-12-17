"""The book's linear continuously stratified (LCS) model on climt-fv's shallow water.

McCreary & Shetye, *Observations and dynamics of circulations in the North
Indian Ocean*: each vertical mode is a linear 1½-layer shallow-water run
(``domain``), and ``driver`` runs several modes to common frame times.
"""

from climt_fv.lcs.domain import (BETA_EQ, BOOK_SPONGE, MODE1, OMEGA, RE, RHO0, SMOOTH_SPONGE, Domain,
                                 G, Mode, h_from_p, p_from_h, sea_level)
from climt_fv.lcs.driver import CELL_STEPS_BUDGET, ModeRun, book_frame, estimate, run_mode, run_modes

__all__ = ["BETA_EQ", "BOOK_SPONGE", "CELL_STEPS_BUDGET", "MODE1", "OMEGA", "RE", "RHO0", "SMOOTH_SPONGE",
           "Domain", "G", "Mode", "ModeRun", "book_frame", "estimate", "h_from_p", "p_from_h", "run_mode",
           "run_modes", "sea_level"]
