"""Physical constants and reference epochs used throughout rsvps."""

AU_M: float = 1.495978707e11
"""Astronomical unit [m]."""

DAY_S: float = 86400.0
"""Day [s]."""

DAYS_PER_YEAR: float = 365.25
"""Julian year [d]."""

MJUP_MSUN: float = 9.547919e-4
"""Jupiter mass in solar masses (IAU 2015 nominal GM ratio)."""

DR4_REF_EPOCH_MJD: float = 57936.375
"""Gaia DR4 reference epoch J2017.5 as MJD (TCB). Positions, and the orbital
phase of an astrometric fit, are defined at this epoch."""
