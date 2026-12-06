"""Gaia DR4 epoch astrometry: loading, reduction to transits, single-star fit.

Everything downstream works on a *transit table*: a :class:`pandas.DataFrame`
with one row per field-of-view transit and the columns in
:data:`TRANSIT_COLUMNS`. This module builds that table from an archive-style
CCD-level CSV; other sources (your own files, the epochalypse add-on) only
need to produce the same columns.

The CCD reduction follows the Octofitter DR4 pre-release documentation: the
transit position is the median of the CCD positions AGIS used, and its error
is a bootstrap of that median, floored at ``median(ipd_error_al) / sqrt(n)``.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DAYS_PER_YEAR, DR4_REF_EPOCH_MJD

__all__ = [
    "TRANSIT_COLUMNS",
    "as_transits",
    "check_transits",
    "five_parameter_fit",
    "load_dr4_ccd",
    "load_dr4_transits",
    "reduce_transits",
    "single_star_residuals",
    "target_coords",
]

TRANSIT_COLUMNS: tuple[str, ...] = (
    "epoch",
    "scan_pos_angle",
    "parallax_factor_al",
    "centroid_pos_al",
    "centroid_pos_error_al",
)
"""Columns every transit table must have.

``epoch`` is MJD (TCB); ``scan_pos_angle`` is in degrees (0 = north,
90 = east); ``parallax_factor_al`` is Gaia's along-scan parallax factor;
``centroid_pos_al`` and ``centroid_pos_error_al`` are the along-scan position
and its error in mas, relative to the reference position at the reference
epoch."""

type PathLike = str | os.PathLike[str]


def load_dr4_ccd(path: PathLike) -> pd.DataFrame:
    """Read a CCD-level DR4 epoch-astrometry CSV, keeping the rows AGIS used.

    Parameters
    ----------
    path
        CSV with one row per CCD observation. Lines starting with ``#`` are
        comments. Required columns: ``source_id``, ``transit_id``, ``epoch``,
        ``scan_pos_angle``, ``parallax_factor_al``, ``centroid_pos_al``,
        ``ipd_error_al`` and ``used_by_agis_al``.

    Returns
    -------
    pandas.DataFrame
        The rows with ``used_by_agis_al`` true.
    """
    ccd = pd.read_csv(path, comment="#")
    used = ccd["used_by_agis_al"]
    if used.dtype != bool:
        used = used.astype(str).str.lower() == "true"
    return ccd[used].reset_index(drop=True)


def reduce_transits(ccd: pd.DataFrame, n_boot: int = 256) -> dict[int, pd.DataFrame]:
    """Reduce CCD rows to one along-scan measurement per transit.

    Parameters
    ----------
    ccd
        CCD-level table from :func:`load_dr4_ccd`.
    n_boot
        Bootstrap resamples used for the error of the median position.

    Returns
    -------
    dict
        ``{source_id: transit table}``. Besides :data:`TRANSIT_COLUMNS` each
        table has ``transit_id`` and ``n_ccd``. The bootstrap is seeded with
        the source id, so the reduction is reproducible.
    """
    out: dict[int, pd.DataFrame] = {}
    for sid, src in ccd.groupby("source_id"):
        rng = np.random.default_rng(int(sid))
        rows = []
        for tid, tr in src.groupby("transit_id", sort=True):
            pos = tr["centroid_pos_al"].to_numpy(float)
            n = len(pos)
            floor = np.median(tr["ipd_error_al"]) / np.sqrt(n)
            if n == 1:
                err = float(tr["ipd_error_al"].iloc[0])
            else:
                boot = np.median(rng.choice(pos, (n_boot, n)), axis=1)
                err = max(boot.std(ddof=1), floor)
            rows.append(dict(
                transit_id=tid, epoch=tr["epoch"].mean(),
                scan_pos_angle=tr["scan_pos_angle"].iloc[0],
                parallax_factor_al=tr["parallax_factor_al"].iloc[0],
                centroid_pos_al=np.median(pos), centroid_pos_error_al=err, n_ccd=n))
        out[int(sid)] = pd.DataFrame(rows)
    return out


def load_dr4_transits(path: PathLike, source_id: int | str | None = None) -> pd.DataFrame:
    """Transit table of one source from a CCD-level DR4 CSV.

    Parameters
    ----------
    path
        CCD-level CSV (see :func:`load_dr4_ccd`).
    source_id
        Which source to return. May be omitted if the file holds exactly one.

    Raises
    ------
    ValueError
        If ``source_id`` is omitted and the file holds several sources.
    KeyError
        If ``source_id`` is not in the file.
    """
    d = reduce_transits(load_dr4_ccd(path))
    if source_id is None:
        if len(d) != 1:
            raise ValueError(f"{path} holds {len(d)} sources; pass source_id "
                             f"(one of {sorted(d)[:5]}{'...' if len(d) > 5 else ''})")
        (tab,) = d.values()
        return tab
    if int(source_id) not in d:
        raise KeyError(f"source {source_id} not in {path}")
    return d[int(source_id)]


def check_transits(tab: pd.DataFrame) -> pd.DataFrame:
    """Validate a transit table and return it with a fresh integer index.

    Raises
    ------
    ValueError
        If a required column is missing, a value is not finite, an error is
        not positive, or there are fewer than six transits (the single-star
        model alone has five parameters).
    """
    missing = [c for c in TRANSIT_COLUMNS if c not in tab.columns]
    if missing:
        raise ValueError(f"transit table lacks columns {missing}; "
                         f"required: {list(TRANSIT_COLUMNS)}")
    vals = tab[list(TRANSIT_COLUMNS)].to_numpy(float)
    if not np.isfinite(vals).all():
        raise ValueError("transit table has non-finite values")
    if (tab["centroid_pos_error_al"].to_numpy(float) <= 0).any():
        raise ValueError("centroid_pos_error_al must be positive")
    if len(tab) < 6:
        raise ValueError(f"only {len(tab)} transits; at least 6 are needed")
    return tab.reset_index(drop=True)


def as_transits(data: pd.DataFrame | PathLike, source_id: int | str | None = None) -> pd.DataFrame:
    """Transit table from either a table or the path of a CCD-level CSV.

    A relative path is resolved against the current working directory.
    """
    if isinstance(data, pd.DataFrame):
        return check_transits(data)
    return check_transits(load_dr4_transits(Path(data), source_id))


def target_coords(path: PathLike) -> tuple[float, float]:
    """(ra, dec) in degrees of the reference point, read from the header
    comment ``ra0 = ... deg, dec0 = ... deg`` that :func:`rsvps.simulate.simulate`
    writes.

    Raises
    ------
    ValueError
        If the header has no such line.
    """
    with open(path) as f:
        head = "".join(line for line in f if line.startswith("#"))
    m = re.search(r"ra0 = ([\d.+-]+) deg, dec0 = ([\d.+-]+) deg", head)
    if m is None:
        raise ValueError(f"no 'ra0 = ... deg, dec0 = ... deg' comment in {path}")
    return float(m.group(1)), float(m.group(2))


def _design_matrix(tab: pd.DataFrame, ref_epoch_mjd: float) -> np.ndarray:
    psi = np.radians(tab["scan_pos_angle"].to_numpy(float))
    dt = (tab["epoch"].to_numpy(float) - ref_epoch_mjd) / DAYS_PER_YEAR
    s, c = np.sin(psi), np.cos(psi)
    return np.column_stack([s, c, dt * s, dt * c, tab["parallax_factor_al"].to_numpy(float)])


def five_parameter_fit(
    tab: pd.DataFrame, ref_epoch_mjd: float = DR4_REF_EPOCH_MJD,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted linear single-star fit to the along-scan positions.

    The model for transit *k* is

    ``eta_k = dra sin(psi_k) + ddec cos(psi_k) + pmra dt_k sin(psi_k)
    + pmdec dt_k cos(psi_k) + parallax f_k``

    with ``dt_k`` in years since ``ref_epoch_mjd``.

    Returns
    -------
    params : numpy.ndarray
        ``[dra, ddec (mas), pmra, pmdec (mas/yr), parallax (mas)]``.
    cov : numpy.ndarray
        Their 5 x 5 covariance.
    chi2 : float
        Chi-square of the fit (``len(tab) - 5`` degrees of freedom).

    Notes
    -----
    RSVPs uses the parallax to set the widths of the orbit-size and
    proper-motion priors, and the chi-square as the no-companion reference.
    """
    X = _design_matrix(tab, ref_epoch_mjd)
    y = tab["centroid_pos_al"].to_numpy(float)
    w = 1.0 / tab["centroid_pos_error_al"].to_numpy(float)
    cov = np.linalg.inv((X * w[:, None]).T @ (X * w[:, None]))
    p = cov @ (X * w[:, None]).T @ (y * w)
    chi2 = float((((y - X @ p) * w) ** 2).sum())
    return p, cov, chi2


def single_star_residuals(
    tab: pd.DataFrame, ref_epoch_mjd: float = DR4_REF_EPOCH_MJD,
) -> np.ndarray:
    """Along-scan residuals [mas] from :func:`five_parameter_fit`: what the
    single-star model leaves, i.e. the orbit plus noise."""
    p, _, _ = five_parameter_fit(tab, ref_epoch_mjd)
    return tab["centroid_pos_al"].to_numpy(float) - _design_matrix(tab, ref_epoch_mjd) @ p
