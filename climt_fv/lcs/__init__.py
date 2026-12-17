"""The book's linear continuously stratified (LCS) model on climt-fv's shallow water.

McCreary & Shetye, *Observations and dynamics of circulations in the North
Indian Ocean*: each vertical mode is a linear 1½-layer shallow-water run
(``domain``).
"""

from climt_fv.lcs.domain import (BETA_EQ, BOOK_SPONGE, G, MODE1, OMEGA, RE, RHO0, SMOOTH_SPONGE,
                                 Domain, Mode, h_from_p, p_from_h, sea_level)

__all__ = ["BETA_EQ", "BOOK_SPONGE", "Domain", "G", "MODE1", "Mode", "OMEGA", "RE", "RHO0",
           "SMOOTH_SPONGE", "h_from_p", "p_from_h", "sea_level"]
