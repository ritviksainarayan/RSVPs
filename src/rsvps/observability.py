"""When can the target be observed?

RV dates are chosen from a regular grid of dates; this module says which of
them are usable. :func:`observable_from_site` is the realistic test (target
high enough while the sky is dark, from a given observatory);
:func:`observable` is a site-independent Sun-elongation cut.
"""
from __future__ import annotations

import contextlib
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, get_sun
from astropy.time import Time

__all__ = ["SITES", "candidate_dates", "observable", "observable_from_site"]


@contextlib.contextmanager
def _quiet_future_dates():
    """astropy warns ("dubious year") for dates beyond its leap-second table,
    which is every date a campaign is planned for; the effect on a Sun
    position is far below anything that matters here."""
    from erfa import ErfaWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ErfaWarning)
        yield

SITES: dict[str, tuple[float, float]] = {
    "paranal": (-24.627, -70.404),        # VLT (ESPRESSO)
    "la_silla": (-29.257, -70.738),       # ESO 3.6 m (HARPS)
    "las_campanas": (-29.015, -70.692),   # Magellan (PFS)
    "kitt_peak": (31.958, -111.600),      # WIYN (NEID)
    "mauna_kea": (19.826, -155.474),      # Keck (HIRES, KPF)
    "la_palma": (28.757, -17.885),        # TNG (HARPS-N)
}
"""(latitude, longitude) in degrees of some RV observatories; longitude is
positive east. Rounded to planning accuracy."""


def observable(t_mjd: np.ndarray, ra: float, dec: float, min_elong: float = 60.0) -> np.ndarray:
    """True where the target is at least ``min_elong`` degrees from the Sun.

    Parameters
    ----------
    t_mjd
        Dates (MJD).
    ra, dec
        Target position [deg].
    min_elong
        Minimum Sun-target separation [deg].
    """
    with _quiet_future_dates():
        sun = get_sun(Time(t_mjd, format="mjd"))
    # compare plain RA/Dec directions: separating an ICRS target from a GCRS
    # Sun makes astropy transform frames and gives wrong elongations
    sun = SkyCoord(sun.ra, sun.dec, frame="icrs")
    tgt = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
    return tgt.separation(sun).deg > min_elong


def observable_from_site(
    t_mjd: np.ndarray,
    ra: float,
    dec: float,
    lat: float,
    lon: float,
    min_alt: float = 30.0,
    max_sun_alt: float = -18.0,
    min_hours: float = 1.0,
    step_min: float = 10.0,
    return_hours: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """True for each date on which the target can be observed from a site.

    A date qualifies if, during the UTC day starting at ``floor(t_mjd)``, the
    target is above ``min_alt`` with the Sun below ``max_sun_alt`` for at
    least ``min_hours``.

    Parameters
    ----------
    t_mjd
        Dates (MJD); only the integer part is used.
    ra, dec
        Target position [deg].
    lat, lon
        Site latitude and longitude [deg]; longitude is positive east
        (Kitt Peak is -111.6). See :data:`SITES`.
    min_alt
        Minimum target altitude [deg]; 30 is airmass 2.
    max_sun_alt
        Maximum Sun altitude [deg]: -18 is astronomical night, -12 nautical
        twilight.
    min_hours
        Minimum time per night meeting both conditions.
    step_min
        Time step of the check [min].
    return_hours
        Also return the hours observable on each date.

    Returns
    -------
    mask : numpy.ndarray of bool
    hours : numpy.ndarray
        Only with ``return_hours``.

    Notes
    -----
    Altitudes are from spherical trigonometry (no refraction, UT1 = UTC),
    good to a small fraction of a degree, which is ample for planning.
    """
    day = np.floor(np.atleast_1d(np.asarray(t_mjd, float)))
    mjd = day[:, None] + (np.arange(0.0, 1440.0, step_min) / 1440.0)[None, :]
    gmst = 280.46061837 + 360.98564736629 * (mjd - 51544.5)       # deg, at UTC ~ UT1
    lst = np.radians(gmst + lon)
    phi = np.radians(lat)

    def altitude(ra_rad, dec_rad):
        return np.degrees(np.arcsin(np.sin(phi) * np.sin(dec_rad)
                                    + np.cos(phi) * np.cos(dec_rad) * np.cos(lst - ra_rad)))

    with _quiet_future_dates():
        sun = get_sun(Time(mjd, format="mjd", scale="utc"))
    good = ((altitude(np.radians(ra), np.radians(dec)) > min_alt)
            & (altitude(sun.ra.rad, sun.dec.rad) < max_sun_alt))
    hours = good.sum(axis=1) * step_min / 60.0
    mask = hours >= min_hours
    return (mask, hours) if return_hours else mask


def candidate_dates(
    t_mjd: np.ndarray,
    ra: float,
    dec: float,
    site: str | tuple[float, float],
    t_start: float | None = None,
    t_end: float | None = None,
    every: int = 1,
    **kwargs,
) -> np.ndarray:
    """Indices of the grid dates on which the target is observable.

    Parameters
    ----------
    t_mjd
        Date grid (MJD).
    ra, dec
        Target position [deg].
    site
        A key of :data:`SITES` or a ``(latitude, longitude)`` pair [deg,
        longitude positive east].
    t_start, t_end
        Campaign window (MJD); dates outside it are never candidates.
    every
        Keep every ``every``-th observable date. Thinning speeds up the
        search in proportion and costs little while the remaining spacing is
        much shorter than the orbital period.
    **kwargs
        Passed to :func:`observable_from_site` (``min_alt``, ``max_sun_alt``,
        ``min_hours``).

    Returns
    -------
    numpy.ndarray of int
        Grid indices, increasing.

    Raises
    ------
    ValueError
        If no date qualifies, which usually means the target never rises
        high enough from this site.
    """
    t = np.asarray(t_mjd, float)
    if isinstance(site, str):
        if site not in SITES:
            raise KeyError(f"unknown site {site!r}; known: {sorted(SITES)}, or pass (lat, lon)")
        site = SITES[site]
    lat, lon = site
    inside = np.ones(len(t), bool)
    if t_start is not None:
        inside &= t >= t_start
    if t_end is not None:
        inside &= t <= t_end
    ok = np.zeros(len(t), bool)
    if inside.any():
        ok[inside] = observable_from_site(t[inside], ra, dec, lat, lon, **kwargs)
    if not ok.any():
        raise ValueError(f"the target (Dec = {dec:+.1f} deg) is not observable from latitude "
                         f"{lat:+.1f} deg on any of the {int(inside.sum())} dates in the window; "
                         "check the site, or relax min_alt / max_sun_alt / min_hours")
    return np.flatnonzero(ok)[::every]
