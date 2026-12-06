"""Posterior draws to orbital elements, companion masses and RV curves.

The astrometric model is in angular units and has no masses. This module
turns its draws into physical quantities:

* :func:`elements` reads the draws into plain numpy arrays;
* :func:`rv_semiamp` and :func:`predict_rv` give the star's RV curve under the
  dark-companion assumption (the photocentre is the star);
* :func:`companion_mass` and :func:`param_table` add an assumed primary mass.

Astrometry cannot tell an orbit from its *mirror*
``(omega, Omega) -> (omega + 180 deg, Omega + 180 deg)``: the sky motion is
identical and the RV curve has the opposite sign. Functions here take a
``mirror`` flag that appends the mirror of every draw.
"""
from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .constants import AU_M, DAY_S, DAYS_PER_YEAR, DR4_REF_EPOCH_MJD, MJUP_MSUN

__all__ = [
    "companion_mass",
    "elements",
    "kepler_rv",
    "param_table",
    "predict_rv",
    "rv_semiamp",
]

type Elements = Mapping[str, np.ndarray]


def _np(x: Any) -> np.ndarray:
    """Plain float array from an array or a unxt Quantity."""
    return np.asarray(getattr(x, "value", x), float)


def elements(samples: Any) -> dict[str, np.ndarray]:
    """Orbital elements of every posterior draw as numpy arrays.

    Parameters
    ----------
    samples
        ``harv.Samples`` from :func:`rsvps.fit` or :func:`rsvps.fit_joint`
        (``Fit.samples``).

    Returns
    -------
    dict
        One array per key, one entry per draw:

        ``P_day``
            period [d]
        ``e``
            eccentricity
        ``tperi``
            time of periastron [d since the fit's reference epoch]
        ``omega``, ``Omega``
            argument of periastron of the star and longitude of the ascending
            node [rad]
        ``cos_i``
            cosine of the inclination
        ``a0_mas``
            semi-major axis of the star's (photocentre's) orbit [mas], signed
            as harv returns it: a negative value is the same orbit as
            ``|a0|`` with ``omega + pi``
        ``plx``
            parallax [mas]
        ``pmra``, ``pmdec``
            proper motion [mas/yr]
    """
    P = _np(samples["period"])
    return dict(
        P_day=P, e=_np(samples["eccentricity"]),
        tperi=_np(samples["phase_peri"]) * P,
        omega=_np(samples["arg_peri"]), Omega=_np(samples["lon_asc_node"]),
        cos_i=_np(samples["cos_i"]), a0_mas=_np(samples["semi_major_axis"]),
        plx=_np(samples["parallax"]),
        pmra=_np(samples["pmra"]), pmdec=_np(samples["pmdec"]),
    )


@functools.cache
def _sincos_f():
    """JIT-compiled (sin f, cos f) from mean anomaly, using harv's solver so
    that predicted curves match the model of the joint fit exactly."""
    import jax

    jax.config.update("jax_enable_x64", True)      # must precede `import harv`
    from harv.kepler.orbits import true_anomaly_from_mean
    from unxt import Q

    @jax.jit
    def f(M, e):
        return jax.vmap(lambda m, ee: true_anomaly_from_mean(Q(m, "rad"), ee))(M, e)

    return f


def rv_semiamp(el: Elements) -> np.ndarray:
    """RV semi-amplitude K [m/s] of the star for a dark companion.

    ``K = 2 pi a0 sin(i) / (P sqrt(1 - e^2) parallax)``, the same tie harv
    uses in its joint model. The result carries the sign of ``a0_mas``.
    """
    sin_i = np.sqrt(1 - el["cos_i"] ** 2)
    a_m = el["a0_mas"] / el["plx"] * AU_M
    return 2 * np.pi * a_m * sin_i / (el["P_day"] * DAY_S * np.sqrt(1 - el["e"] ** 2))


def predict_rv(
    el: Elements,
    t_mjd: np.ndarray,
    ref_epoch_mjd: float = DR4_REF_EPOCH_MJD,
    mirror: bool = True,
) -> np.ndarray:
    """Stellar RV [m/s] about the barycentre at ``t_mjd`` for every draw.

    Parameters
    ----------
    el
        Elements from :func:`elements`.
    t_mjd
        Times, MJD (TCB), shape ``(T,)``.
    ref_epoch_mjd
        Reference epoch of the fit the elements came from
        (``Fit.ref_epoch_mjd``). A joint fit moves it; pass the fit's value.
    mirror
        Append the mirror orbit of every draw (RV of opposite sign). Use
        ``True`` for an astrometry-only fit and ``False`` for a joint fit,
        whose draws already have the sign the RVs chose.

    Returns
    -------
    numpy.ndarray
        Shape ``(N, T)``, or ``(2N, T)`` with ``mirror``: rows ``N..2N-1`` are
        the mirrors of rows ``0..N-1``. No systemic velocity is included.
    """
    t = np.asarray(t_mjd, float) - ref_epoch_mjd
    M = 2 * np.pi * (t[None, :] - el["tperi"][:, None]) / el["P_day"][:, None]
    sin_f, cos_f = (np.asarray(x) for x in _sincos_f()(M, el["e"]))
    w = el["omega"][:, None]
    rv = rv_semiamp(el)[:, None] * (np.cos(w) * cos_f - np.sin(w) * sin_f
                                    + el["e"][:, None] * np.cos(w))
    return np.concatenate([rv, -rv]) if mirror else rv


def companion_mass(el: Elements, m1: float | np.ndarray) -> np.ndarray:
    """Companion mass [Msun] from the star's orbit and a primary mass.

    Solves ``m2^3 / (m1 + m2)^2 = a_star^3 / P^2`` (AU, yr, Msun) by fixed-point
    iteration, with ``a_star = |a0| / parallax``.

    Parameters
    ----------
    el
        Elements from :func:`elements`.
    m1
        Primary mass [Msun], a scalar or one value per draw.
    """
    f = (np.abs(el["a0_mas"]) / el["plx"]) ** 3 / (el["P_day"] / DAYS_PER_YEAR) ** 2
    m1 = np.broadcast_to(np.asarray(m1, float), f.shape)
    m2 = np.cbrt(f * m1 ** 2)
    for _ in range(100):
        m2 = np.cbrt(f * (m1 + m2) ** 2)
    return m2


def param_table(
    el: Elements,
    m1: float = 1.0,
    m1_err: float = 0.05,
    mirror: bool = True,
    seed: int = 0,
    ref_epoch_mjd: float = DR4_REF_EPOCH_MJD,
) -> pd.DataFrame:
    """Physical parameters of every draw, rows aligned with :func:`predict_rv`.

    Parameters
    ----------
    el
        Elements from :func:`elements`.
    m1, m1_err
        Primary mass and its uncertainty [Msun]. Each draw gets its own
        primary mass from ``Normal(m1, m1_err)`` (floored at 0.05 Msun), so the
        spread of ``m2_mjup`` includes the stellar-mass uncertainty. It
        affects only ``m1_msun``, ``m2_mjup`` and ``a_au``. ``m1_err=0`` uses
        ``m1`` exactly.
    mirror
        Append the mirror of every draw (``omega`` and ``Omega`` + 180 deg,
        ``mirror`` column true). Use the same value as in :func:`predict_rv`.
    seed
        Seed of the primary-mass draws.
    ref_epoch_mjd
        Reference epoch of the fit (``Fit.ref_epoch_mjd``).

    Returns
    -------
    pandas.DataFrame
        Columns ``P_day``, ``e``, ``tperi_mjd``, ``inc_deg``, ``omega_deg``,
        ``Omega_deg``, ``a0_mas`` (positive), ``plx`` [mas], ``pmra``,
        ``pmdec`` [mas/yr], ``m1_msun``, ``m2_mjup``, ``a_au`` (relative
        semi-major axis), ``K_ms`` (positive) and ``mirror``.
    """
    rng = np.random.default_rng(seed)
    n = len(el["P_day"])
    m1s = np.clip(rng.normal(m1, m1_err, n), 0.05, None) if m1_err > 0 else np.full(n, float(m1))
    m2 = companion_mass(el, m1s)
    # harv's sign freedom: a0 < 0 is the same orbit as |a0| with omega + pi
    flip = np.where(el["a0_mas"] < 0, np.pi, 0.0)
    df = pd.DataFrame(dict(
        P_day=el["P_day"], e=el["e"], tperi_mjd=el["tperi"] + ref_epoch_mjd,
        inc_deg=np.degrees(np.arccos(el["cos_i"])),
        omega_deg=np.degrees((el["omega"] + flip) % (2 * np.pi)),
        Omega_deg=np.degrees(el["Omega"] % (2 * np.pi)),
        a0_mas=np.abs(el["a0_mas"]), plx=el["plx"], pmra=el["pmra"], pmdec=el["pmdec"],
        m1_msun=m1s, m2_mjup=m2 / MJUP_MSUN,
        a_au=np.cbrt((m1s + m2) * (el["P_day"] / DAYS_PER_YEAR) ** 2),
        K_ms=np.abs(rv_semiamp(el)), mirror=False,
    ))
    if not mirror:
        return df
    mir = df.copy()
    mir["omega_deg"] = (mir["omega_deg"] + 180) % 360
    mir["Omega_deg"] = (mir["Omega_deg"] + 180) % 360
    mir["mirror"] = True
    return pd.concat([df, mir], ignore_index=True)


def kepler_rv(
    lnP: np.ndarray, e: np.ndarray, M0: np.ndarray, w: np.ndarray, lnK: np.ndarray,
    t_rel: np.ndarray,
) -> np.ndarray:
    """Keplerian RV curves in pure numpy.

    ``RV = K [cos(w + f) + e cos(w)]`` with mean anomaly
    ``M = M0 + 2 pi t_rel / P``.

    Parameters
    ----------
    lnP, e, M0, w, lnK
        Arrays of shape ``(S,)``: log period [ln d], eccentricity, mean
        anomaly at ``t_rel = 0`` [rad], argument of periastron [rad] and log
        semi-amplitude [ln m/s].
    t_rel
        Times [d] relative to the epoch of ``M0``, shape ``(T,)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(S, T)`` [m/s]. Kepler's equation is solved by 40 Newton
        steps, enough for ``e`` up to 0.995.
    """
    e = e[:, None]
    M = (M0[:, None] + 2 * np.pi * t_rel[None, :] / np.exp(lnP)[:, None] + np.pi) % (2 * np.pi) - np.pi
    E = M + 0.85 * e * np.sign(np.sin(M))
    for _ in range(40):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return np.exp(lnK)[:, None] * (np.cos(w[:, None] + f) + e * np.cos(w[:, None]))
