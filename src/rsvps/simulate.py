"""Simulate Gaia DR4 epoch astrometry of a star with one dark companion.

Optional: needs the ``sim`` extra (``pip install "rsvps[sim]"``), which
brings ``astromet`` (orbit and noise model), ``scanninglaw`` (Gaia data gaps)
and ``requests`` (GOST queries).

The scanning law comes from ESA's Gaia Observation Forecast Tool (GOST),
queried once per sky position and cached. The output is a CCD-level CSV in
the DR4 pre-release format that :func:`rsvps.data.load_dr4_transits` reads,
plus a JSON file with the true orbit.

Example
-------
>>> truth = simulate(".", csv_name="dr4_sim.csv", truth_name="dr4_sim_truth.json",
...                  period=7.0, m2=10.0, e=0.3, seed=1)        # doctest: +SKIP
>>> rv = true_rv(truth, t_mjd)                                  # doctest: +SKIP

Conventions
-----------
``inc``, ``Omega`` and ``omega`` given to :func:`make_orbit` are astromet's
inputs and do not follow the convention of the fit. Use
:func:`conventional_elements` to get the angles the fit should recover.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.time import Time

from .constants import MJUP_MSUN

__all__ = [
    "DR4_END",
    "DR4_START",
    "conventional_elements",
    "default_cache_dir",
    "gost_transits",
    "make_orbit",
    "simulate",
    "true_rv",
]


def _need(module: str):
    """Import an optional dependency of the ``sim`` extra."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"rsvps.simulate needs {module!r}; install it with "
                          'pip install "rsvps[sim]"') from exc


def default_cache_dir() -> Path:
    """Directory of cached GOST forecasts: ``$RSVPS_CACHE_DIR/gost`` if that
    variable is set, else ``~/.cache/rsvps/gost``."""
    base = os.environ.get("RSVPS_CACHE_DIR")
    return (Path(base) if base else Path.home() / ".cache" / "rsvps") / "gost"


# Gaia DR4 data-collection window (first 66 months of the nominal mission)
DR4_START, DR4_END = "2014-07-25T10:31:26", "2020-01-20T22:00:00"


def gost_transits(ra: float, dec: float, t0: str = DR4_START, t1: str = DR4_END,
                  cache_dir: str | os.PathLike[str] | None = None,
                  drop_gaps: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predicted Gaia field-of-view transits of (ra, dec) from GOST.

    Queries the Gaia Observation Forecast Tool (gaia.esac.esa.int/gost) once and
    caches the CSV. GOST does not know about data gaps, so by default transits
    falling in the known astrometric gaps (scanninglaw's Astrometry_dr3 list,
    which runs through the DR4 window) are removed.

    Returns (t [jyear, TCB], phi [rad], f_al), with phi the scan angle
    (0 = north, pi/2 = east), i.e. the convention astromet uses, and f_al
    Gaia's along-scan parallax factor (AL parallax shift = parallax * f_al).
    """
    cache_dir = default_cache_dir() if cache_dir is None else Path(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    fname = os.path.join(cache_dir, f"gost_{ra:.6f}_{dec:+.6f}_{t0[:10]}_{t1[:10]}.csv")
    if not os.path.exists(fname):
        requests = _need("requests")
        url = "https://gaia.esac.esa.int/gost/"
        s = requests.Session()
        s.get(url + "index.jsp", timeout=60)
        r = s.post(url + "GostServlet", timeout=600, files={
            "inputmode": (None, "single"), "srcra": (None, str(ra)),
            "srcdec": (None, str(dec)), "serviceCode": (None, "1"),
            "from": (None, t0), "to": (None, t1)})
        job = r.text.split("Submitted with id ")[1].split("<")[0].strip()
        sid = s.cookies["JSESSIONID"]
        for _ in range(60):
            s.get(url + "result.jsp", timeout=120)
            csv = s.get(url + f"export.jsp?id={sid}/{job}&format=csv", timeout=120).text
            if csv.startswith("Target"):
                break
            time.sleep(5)
        else:
            raise RuntimeError("GOST query did not return results")
        with open(fname, "w") as f:
            f.write(csv)

    g = pd.read_csv(fname, skipinitialspace=True)
    t_utc = Time(list(g["ObservationTimeAtGaia[UTC]"]), format="isot", scale="utc")
    t = t_utc.tcb.jyear
    phi = g["scanAngle[rad]"].to_numpy()
    fal = g["parallaxFactorAlongScan"].to_numpy()

    if drop_gaps:
        scanninglaw = _need("scanninglaw")
        tcbgaia2obmt = _need("scanninglaw.map").tcbgaia2obmt
        gaps = pd.read_csv(os.path.join(os.path.dirname(scanninglaw.__file__),
                                        "data", "Astrometry_dr3.csv"))
        obmt = tcbgaia2obmt(t_utc.tcb.jd - 2455197.5)  # TCB days since J2010
        bad = np.zeros(len(t), bool)
        for b, e in zip(gaps["tbeg"], gaps["tend"], strict=True):
            bad |= (obmt > b) & (obmt < e)
        t, phi, fal = t[~bad], phi[~bad], fal[~bad]

    o = np.argsort(t)
    return t[o], phi[o], fal[o]


def make_orbit(
    period=1.0,          # yr
    m1=1.0,              # Msun, primary mass
    e=0.1,               # eccentricity
    m2=1.0,              # MJup, companion mass
    l=0.0,               # light ratio L2/L1
    inc=60.0,            # deg, inclination
    Omega=0.0,           # deg, longitude of ascending node
    omega=0.0,           # deg, argument of periastron
    tperi=None,          # jyear, time of periastron passage (None = random)
    ra=45.0, dec=45.0,   # deg
    dist=100.0,          # pc, distance
    pmrac=0.0, pmdec=0.0,  # mas/yr
    epoch=2017.5,        # reference epoch for ra/dec (DR4 = 2017.5; DR3 = 2016.0)
    rng=None,            # np.random.Generator or seed, used if tperi is None
):
    """Build an ``astromet.params`` object for a star with one companion.

    Parameters
    ----------
    period
        Orbital period [yr].
    m1
        Primary mass [Msun].
    e
        Eccentricity.
    m2
        Companion mass [MJup].
    l
        Light ratio L2/L1 (0 for a dark companion).
    inc, Omega, omega
        Inclination, longitude of the ascending node and argument of
        periastron [deg] **in astromet's convention**, which differs from the
        one the fit uses; see :func:`conventional_elements`.
    tperi
        Time of periastron [Julian year]; random if ``None``.
    ra, dec
        Sky position [deg]. A new position triggers one GOST query in
        :func:`simulate`.
    dist
        Distance [pc].
    pmrac, pmdec
        Proper motion [mas/yr].
    epoch
        Reference epoch of the position [Julian year]; 2017.5 for DR4.
    rng
        ``numpy.random.Generator`` or seed for the random ``tperi``.

    Notes
    -----
    The relative semi-major axis follows from Kepler's third law,
    ``a = (m1 (1 + q) P^2)^(1/3)`` [AU, Msun, yr], with ``q = m2 / m1``.
    """
    astromet = _need("astromet")
    if tperi is None:  # uniform orbital phase at the reference epoch
        tperi = epoch + np.random.default_rng(rng).uniform(0, period)
    q = m2 * MJUP_MSUN / m1
    a = (m1 * (1 + q) * period**2) ** (1 / 3)
    ps = astromet.params()

    # astrometric (centre-of-mass) parameters
    ps.ra, ps.dec = ra, dec
    ps.parallax = 1000.0 / dist  # mas
    ps.pmrac, ps.pmdec = pmrac, pmdec
    ps.epoch = epoch

    # binary parameters
    ps.period = period
    ps.a = a
    ps.e = e
    ps.q = q
    ps.l = l
    ps.tperi = tperi
    ps.vtheta, ps.vphi, ps.vomega = astromet.viewing_angles(
        np.radians(Omega), np.radians(inc), np.radians(omega)
    )

    astromet.totalmass(ps)  # fills ps.totalmass [Msun]; equals m1 (1 + q) by construction
    return ps


N_AF = 9          # astrometric-field CCDs per transit
CCD_DT_S = 4.86   # s between successive CCD crossings


def simulate(out_dir: str | os.PathLike[str], G: float = 10.0, seed: int = 0, source_id: int = 1,
             csv_name: str = "dr4.csv", truth_name: str = "truth.json", **orbit_kw: Any) -> dict[str, Any]:
    """Simulate DR4 epoch astrometry and write it to disk.

    Parameters
    ----------
    out_dir
        Output directory (created if needed).
    G
        G magnitude; sets the per-CCD along-scan error through
        ``astromet.sigma_ast``.
    seed
        Fixes the noise and, unless ``tperi`` is given, the orbital phase.
    source_id
        Value of the ``source_id`` column.
    csv_name, truth_name
        File names of the CCD-level CSV and the truth JSON.
    **orbit_kw
        The orbit, passed to :func:`make_orbit`.

    Returns
    -------
    dict
        The truth, as written to ``truth_name``: period, masses, astromet's
        input angles, time of periastron, parallax, proper motion, position.

    Notes
    -----
    Each transit has ten CCD rows (the sky mapper, never used by AGIS, and
    nine astrometric-field CCDs). Transit times, scan angles and parallax
    factors come from GOST with the known data gaps removed.
    """
    astromet = _need("astromet")
    rng = np.random.default_rng(seed)
    orbit_kw.setdefault("rng", rng)
    ps = make_orbit(**orbit_kw)
    t_obs, phi_obs, fal_obs = gost_transits(ps.ra, ps.dec)
    sig_ccd = float(astromet.sigma_ast(G))
    n_tr, n_ccd = len(t_obs), N_AF + 1

    t_ccd = t_obs[:, None] + np.arange(n_ccd)[None, :] * CCD_DT_S / 86400 / 365.25
    tt = t_ccd.ravel()
    ra_all, dec_all = astromet.track(tt, ps)
    cra_all, cdec_all = astromet.track(tt, ps, comOnly=True)
    psi, fal = np.repeat(phi_obs, n_ccd), np.repeat(fal_obs, n_ccd)
    eta = ((ps.pmrac * (tt - ps.epoch) + ra_all - cra_all) * np.sin(psi)
           + (ps.pmdec * (tt - ps.epoch) + dec_all - cdec_all) * np.cos(psi)
           + ps.parallax * fal)
    sm = np.arange(n_tr * n_ccd) % n_ccd == 0     # SM row: noisier, never used
    err = np.where(sm, 3 * sig_ccd, sig_ccd)
    used = ~sm
    ref_mjd = Time(ps.epoch, format="jyear", scale="tcb").mjd
    dr4 = pd.DataFrame(dict(
        source_id=source_id,
        transit_id=np.repeat(1_000_000 + np.arange(n_tr), n_ccd),
        epoch=Time(tt, format="jyear", scale="tcb").mjd,
        scan_pos_angle=np.degrees(psi), parallax_factor_al=fal,
        centroid_pos_al=eta + rng.normal(0, 1, len(tt)) * err,
        centroid_pos_error_al=err, ipd_error_al=err / 1.4,
        used_by_agis_al=np.where(used, "true", "false"),
        outlier_flag=(~used).astype(int)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, csv_name), "w") as f:
        f.write("# SIMULATED Gaia DR4 epoch astrometry (not real data), generated by rsvps.simulate.\n"
                f"# Reference point for centroid_pos_al: ra0 = {ps.ra:.9f} deg, "
                f"dec0 = {ps.dec:.9f} deg\n#   at J{ps.epoch} (MJD {ref_mjd}).\n"
                f"# G = {G:g}, per-CCD sigma_AL = {sig_ccd:.4f} mas.\n#\n")
        dr4.to_csv(f, index=False, float_format="%.9f")

    m1 = orbit_kw.get("m1", 1.0)
    truth = dict(
        source_id=source_id, period_yr=ps.period, period_day=ps.period * 365.25,
        a_au=ps.a, e=ps.e, m1_msun=m1, m2_mjup=orbit_kw.get("m2", 1.0),
        m2_msun=ps.q * m1, inc_deg=orbit_kw.get("inc", 60.0),
        Omega_deg=orbit_kw.get("Omega", 0.0), omega_deg=orbit_kw.get("omega", 0.0),
        tperi_mjd=Time(ps.tperi, format="jyear", scale="tcb").mjd,
        ra=ps.ra, dec=ps.dec, plx_mas=ps.parallax, pmra=ps.pmrac, pmdec=ps.pmdec,
        ref_epoch_mjd=ref_mjd, G=G, sigma_al_ccd_mas=sig_ccd, n_transits=n_tr, seed=seed)
    with open(os.path.join(out_dir, truth_name), "w") as f:
        json.dump(truth, f, indent=2)
    return truth


def _orbit_of(truth: dict[str, Any]):
    """astromet params of the orbit in a truth dict."""
    return make_orbit(
        period=truth["period_yr"], m1=truth["m1_msun"], e=truth["e"],
        m2=truth["m2_mjup"], inc=truth["inc_deg"], Omega=truth["Omega_deg"],
        omega=truth["omega_deg"], dist=1000.0 / truth["plx_mas"],
        tperi=Time(truth["tperi_mjd"], format="mjd", scale="tcb").jyear)


def true_rv(truth: dict[str, Any], t_mjd: np.ndarray) -> np.ndarray:
    """Stellar RV [m/s] about the barycentre of the system in a truth dict
    (as written by :func:`simulate`) at MJD (TCB) `t_mjd`."""
    astromet = _need("astromet")
    ps = _orbit_of(truth)
    tj = Time(np.asarray(t_mjd, float), format="mjd", scale="tcb").jyear
    return astromet.radial_velocity(np.atleast_1d(tj), ps, source="primary")


def conventional_elements(truth: dict[str, Any]) -> dict[str, float]:
    """(i, Omega, omega) [deg] of the *star's* orbit in the usual convention,
    which is the one harv fits: Omega is the position angle (North through
    East) of the ascending node, the node where the star moves away from us;
    omega runs from that node to periastron in the direction of motion;
    i < 90 deg is counter-clockwise on the sky.

    The `inc`, `Omega`, `omega` given to `make_orbit` are astromet's inputs
    and do not follow this convention, so the values are measured from the
    simulated sky track and RV curve instead.
    """
    astromet = _need("astromet")
    ps = _orbit_of(truth)
    e = ps.e
    ts = ps.tperi + np.linspace(0, ps.period, 400, endpoint=False)
    ra, dec = astromet.track(ts, ps)
    ra0, dec0 = astromet.track(ts, ps, comOnly=True)
    M = 2 * np.pi * (ts - ps.tperi) / ps.period
    E = M.copy()
    for _ in range(60):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    XY = np.column_stack([np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)])
    (B, G), (A, F) = (np.linalg.lstsq(XY, y, rcond=None)[0] for y in (ra - ra0, dec - dec0))
    wpO, wmO = np.arctan2(B - F, A + G), np.arctan2(-B - F, A - G)
    omega, Omega = 0.5 * (wpO + wmO), 0.5 * (wpO - wmO)
    u_, v_ = 0.5 * (A ** 2 + B ** 2 + F ** 2 + G ** 2), A * G - B * F
    inc = np.arccos(v_ / (u_ + np.sqrt(max(u_ ** 2 - v_ ** 2, 0.0))))
    # astrometry leaves (omega, Omega) + 180 deg open; the RV sign settles it
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    shape = np.cos(omega + f) + e * np.cos(omega)
    if np.sum(shape * astromet.radial_velocity(ts, ps, source="primary")) < 0:
        omega, Omega = omega + np.pi, Omega + np.pi
    return dict(inc_deg=float(np.degrees(inc)), Omega_deg=float(np.degrees(Omega) % 360),
                omega_deg=float(np.degrees(omega) % 360))
