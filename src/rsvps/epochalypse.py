"""Add-on: read systems from the epochalypse catalog.

The epochalypse catalog (Yahalomi et al. 2026) is simulated Gaia DR4 epoch
astrometry for about five million real stars with injected companions. This
module reads one system into the transit table the rest of RSVPs uses, and
rebuilds its true orbit and true RV curve, so that a whole
fit-design-observe-refit experiment can be run against a known answer.

Optional: needs the ``epochalypse`` extra
(``pip install "rsvps[epochalypse]"``: ``pyarrow`` and ``jaxoplanet``)
and a local copy of the catalog. Point RSVPs at it with :func:`set_root`, the
``RSVPS_EPOCHALYPSE_DIR`` environment variable, or the ``root`` argument of
each function; the default is ``./epochalypse``.

Catalog conventions (from ``src/epochalypse/astrometry.py`` in its repository)
------------------------------------------------------------------------------
* One row per field-of-view transit, already reduced (no CCD rows).
* ``obs_time_tcb`` in JD (TCB), ``scan_pos_angle`` in radians.
* Positions relative to the DR4 reference epoch JD 2457936.875
  (= MJD 57936.375, :data:`rsvps.constants.DR4_REF_EPOCH_MJD`), with no
  position offset injected.
* The reflex motion is jaxoplanet's ``central_position`` (x = North,
  y = East), entered as ``al = -(x cos psi + y sin psi)``, i.e. the sky track
  rotated by 180 deg about the line of sight. The RV is unchanged by that
  rotation, so the true RV is jaxoplanet's ``radial_velocity``
  (positive = receding).
* Truth units: ``sma`` [AU], ``mass_pl`` [MJup], ``period`` [yr],
  ``inc``/``Omega``/``omega``/``M_anom`` [deg]; time of periastron
  ``t_p = -M_anom / n`` relative to the reference epoch.

In the convention of the fit the catalog angles are ``i = inc``,
``omega = omega`` and ``Omega = Omega - 180 deg``;
:func:`conventional_elements` measures them from the injected sky track and
RV sign rather than assuming this.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import DAYS_PER_YEAR

__all__ = [
    "characterization",
    "conventional_elements",
    "find_shard",
    "get_root",
    "load_system",
    "set_root",
    "star_info",
    "true_rv",
    "true_sky",
    "truth_summary",
]

JD_MJD = 2400000.5
REF_JD = 2457936.875
MJUP_IN_MSUN = 9.545942e-4          # astropy value, as in epochalypse/constants.py
RSUN_M = 6.957e8
N_SHARDS = 320

_ROOT: Path | None = None


def set_root(path: str | os.PathLike[str] | None) -> None:
    """Set the catalog directory for this session (``None`` to unset)."""
    global _ROOT
    _ROOT = None if path is None else Path(path).expanduser()


def get_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the catalog directory.

    Order: the ``root`` argument, :func:`set_root`, the environment variable
    ``RSVPS_EPOCHALYPSE_DIR``, then ``./epochalypse``.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist.
    """
    if root is not None:
        p = Path(root).expanduser()
    elif _ROOT is not None:
        p = _ROOT
    elif os.environ.get("RSVPS_EPOCHALYPSE_DIR"):
        p = Path(os.environ["RSVPS_EPOCHALYPSE_DIR"]).expanduser()
    else:
        p = Path("epochalypse")
    if not p.is_dir():
        raise FileNotFoundError(
            f"epochalypse catalog not found at {p.resolve()}. Download it with the catalog's "
            "download_catalog.sh, then call rsvps.epochalypse.set_root(path) or set "
            "RSVPS_EPOCHALYPSE_DIR")
    return p


def _shard(root: Path, population: str, rank: int, kind: str) -> Path:
    return (root / "data" / "simulated_astrometry" / population
            / f"{kind}_rank{rank:05d}_of_{N_SHARDS:05d}.parquet")


def characterization(
    population: str = "1_companion_high_snr",
    columns: list[str] | None = None,
    root: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """The catalog's periodogram characterization table of a population.

    One row per system, including the injected ``period_1`` [yr], ``ecc_1``,
    ``mass_pl_1`` [MJup] and ``n_transits_dr4``. Use it to pick systems, for
    example orbits longer than the DR4 baseline:

    >>> cat = characterization()                                      # doctest: +SKIP
    >>> cat.query("period_1 > 5.5 and ecc_1 < 0.3")                   # doctest: +SKIP

    Parameters
    ----------
    population
        ``"1_companion"``, ``"2_companion"``, ``"0_companion"`` or a
        ``"*_high_snr"`` subset.
    columns
        Columns to read (all if ``None``).
    root
        Catalog directory; see :func:`get_root`.
    """
    path = get_root(root) / "periodograms" / f"characterization_{population}.parquet"
    return pd.read_parquet(path, columns=columns)


def find_shard(source_id: int | str, population: str = "1_companion",
               root: str | os.PathLike[str] | None = None) -> int:
    """Shard number holding ``source_id``, from the characterization table."""
    import pyarrow.parquet as pq
    path = get_root(root) / "periodograms" / f"characterization_{population}.parquet"
    # the id column is int64 in some tables and a string in others
    typ = pq.read_schema(path).field("gaia_source_id").type
    key = int(source_id) if str(typ).startswith(("int", "uint")) else str(source_id)
    row = pd.read_parquet(path, columns=["gaia_source_id", "shard"],
                          filters=[("gaia_source_id", "==", key)])
    if row.empty:
        raise KeyError(f"{source_id} not in {population}")
    return int(row["shard"].iloc[0])


def star_info(source_id: int | str, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The star's row of ``stars.csv`` as a dict.

    These are real Gaia DR3 values: ``ra``, ``dec`` [deg], photometry, and
    the DR3 RVS summary columns where the star has them.
    """
    base = get_root(root)
    sid = str(source_id)
    idx = pd.read_parquet(base / "data" / "index" / "stars_index.parquet",
                          filters=[("gaia_source_id", "==", sid)])
    if idx.empty:
        raise KeyError(f"{sid} not in stars_index")
    row = int(idx["row"].iloc[0])           # 0-based data row of stars.csv
    star = pd.read_csv(base / "data" / "stars.csv", skiprows=range(1, row + 1),
                       nrows=1, dtype={"gaia_source_id": str}, low_memory=False).iloc[0]
    if str(star["gaia_source_id"]) != sid:
        raise RuntimeError(f"stars.csv row {row} is {star['gaia_source_id']}, not {sid}")
    return star.to_dict()


def load_system(
    source_id: int | str,
    population: str = "1_companion",
    shard: int | None = None,
    root: str | os.PathLike[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read one system.

    Parameters
    ----------
    source_id
        ``gaia_source_id`` of the system.
    population
        Catalog population holding the epoch shards.
    shard
        Shard number, if known (saves one lookup).
    root
        Catalog directory; see :func:`get_root`.

    Returns
    -------
    tab : pandas.DataFrame
        Transit table (:data:`rsvps.data.TRANSIT_COLUMNS`, plus ``transit_id``
        and ``n_ccd``), ready for :func:`rsvps.fit`.
    truth : dict
        The system's row of the truth table (catalog units and conventions).
    """
    base = get_root(root)
    sid = str(source_id)
    shard = find_shard(sid, population, base) if shard is None else int(shard)
    flt = [("gaia_source_id", "==", sid)]
    ep = pd.read_parquet(_shard(base, population, shard, "epochs"), filters=flt)
    tr = pd.read_parquet(_shard(base, population, shard, "truths"), filters=flt)
    if ep.empty or tr.empty:
        raise KeyError(f"{sid} not in shard {shard} of {population}")
    ep = ep.sort_values("obs_time_tcb").reset_index(drop=True)
    tab = pd.DataFrame(dict(
        transit_id=np.arange(len(ep)),
        epoch=ep["obs_time_tcb"].to_numpy(float) - JD_MJD,               # MJD TCB
        scan_pos_angle=np.degrees(ep["scan_pos_angle"].to_numpy(float)),  # deg
        parallax_factor_al=ep["parallax_factor_al"].to_numpy(float),
        centroid_pos_al=ep["centroid_pos_al"].to_numpy(float),
        centroid_pos_error_al=ep["centroid_pos_error_al"].to_numpy(float),
        n_ccd=1))
    return tab, tr.iloc[0].to_dict()


def _body(truth: dict[str, Any], k: int = 1):
    """jaxoplanet body for companion k of a truth row, times in days from REF_JD."""
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from jaxoplanet.orbits.keplerian import Central, System
    except ImportError as exc:
        raise ImportError("the true orbit needs jaxoplanet; install it with "
                          'pip install "rsvps[epochalypse]"') from exc

    P = truth[f"period_{k}"] * DAYS_PER_YEAR
    sysm = System(Central(mass=jnp.asarray(truth["mass_st_msun"]),
                          radius=jnp.asarray(truth["radius_st_rsun"])))
    sysm = sysm.add_body(
        period=jnp.asarray(P), eccentricity=jnp.asarray(truth[f"ecc_{k}"]),
        inclination=jnp.asarray(np.radians(truth[f"inc_{k}"])),
        omega_peri=jnp.asarray(np.radians(truth[f"omega_{k}"])),
        asc_node=jnp.asarray(np.radians(truth[f"Omega_{k}"])),
        time_peri=jnp.asarray(-np.radians(truth[f"M_anom_{k}"]) / (2 * np.pi / P)),
        mass=jnp.asarray(truth[f"mass_pl_{k}"] * MJUP_IN_MSUN))
    return sysm.bodies[0]


def true_sky(truth: dict[str, Any], t_mjd: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Star's reflex offset ``(dra*, ddec)`` [mas] at ``t_mjd``, as injected in
    the catalog."""
    import jax.numpy as jnp
    body = _body(truth, k)
    t = jnp.asarray(np.asarray(t_mjd, float) + JD_MJD - REF_JD)
    x, y, _ = body.central_position(t)
    s = 4.650467e-03 * truth["parallax_mas"]          # R_sun -> AU -> mas
    return -np.asarray(y) * s, -np.asarray(x) * s


def true_rv(truth: dict[str, Any], t_mjd: np.ndarray, k: int = 1) -> np.ndarray:
    """Star's true reflex RV [m/s] at ``t_mjd`` (positive = receding), without
    systemic velocity."""
    import jax.numpy as jnp
    body = _body(truth, k)
    t = jnp.asarray(np.asarray(t_mjd, float) + JD_MJD - REF_JD)
    return np.asarray(body.radial_velocity(t)) * RSUN_M / 86400.0


def conventional_elements(truth: dict[str, Any], k: int = 1) -> dict[str, float]:
    """Angles of the star's orbit in the convention the fit uses.

    Measured from the injected sky track (a Thiele-Innes fit) and the sign of
    the true RV, not converted by formula.

    Returns
    -------
    dict
        ``inc_deg``, ``Omega_deg``, ``omega_deg``, ``a0_mas`` (angular
        semi-major axis of the star's orbit), ``tp_mjd`` (time of periastron)
        and ``ti_fit_resid_mas`` (largest residual of the Thiele-Innes fit; it
        should be tiny).
    """
    P, e = truth[f"period_{k}"] * DAYS_PER_YEAR, truth[f"ecc_{k}"]
    tp = -np.radians(truth[f"M_anom_{k}"]) / (2 * np.pi / P)          # days from REF
    ts = tp + np.linspace(0, P, 400, endpoint=False)
    t_mjd = ts + REF_JD - JD_MJD
    ra, dec = true_sky(truth, t_mjd, k)
    M = 2 * np.pi * (ts - tp) / P
    E = M.copy()
    for _ in range(60):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    XY = np.column_stack([np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)])
    (B, G), (A, F) = (np.linalg.lstsq(XY, y, rcond=None)[0] for y in (ra, dec))
    wpO, wmO = np.arctan2(B - F, A + G), np.arctan2(-B - F, A - G)
    omega, Omega = 0.5 * (wpO + wmO), 0.5 * (wpO - wmO)
    u_, v_ = 0.5 * (A ** 2 + B ** 2 + F ** 2 + G ** 2), A * G - B * F
    inc = np.arccos(v_ / (u_ + np.sqrt(max(u_ ** 2 - v_ ** 2, 0.0))))
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    if np.sum((np.cos(omega + f) + e * np.cos(omega)) * true_rv(truth, t_mjd, k)) < 0:
        omega, Omega = omega + np.pi, Omega + np.pi
    resid = np.hypot(ra - XY @ [B, G], dec - XY @ [A, F]).max()
    return dict(inc_deg=float(np.degrees(inc)), Omega_deg=float(np.degrees(Omega) % 360),
                omega_deg=float(np.degrees(omega) % 360),
                a0_mas=float(np.sqrt(u_ + np.sqrt(max(u_ ** 2 - v_ ** 2, 0)))),
                tp_mjd=float(tp + REF_JD - JD_MJD), ti_fit_resid_mas=float(resid))


def truth_summary(truth: dict[str, Any], k: int = 1) -> dict[str, float]:
    """The true values under the column names of :func:`rsvps.orbits.param_table`.

    Returns ``P_day``, ``e``, ``m2_mjup``, ``m1_msun``, ``plx`` [mas] and the
    conventional angles ``inc_deg``, ``omega_deg``, ``Omega_deg``, so that
    truth and posterior can be compared column by column.
    """
    std = conventional_elements(truth, k)
    return dict(P_day=float(truth[f"period_{k}"] * DAYS_PER_YEAR), e=float(truth[f"ecc_{k}"]),
                m2_mjup=float(truth[f"mass_pl_{k}"]), m1_msun=float(truth["mass_st_msun"]),
                plx=float(truth["parallax_mas"]), inc_deg=std["inc_deg"],
                omega_deg=std["omega_deg"], Omega_deg=std["Omega_deg"])
