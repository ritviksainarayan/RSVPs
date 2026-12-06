"""A small simulated system shipped with the package, for tutorials and tests.

One star with one dark companion, simulated with :mod:`rsvps.simulate`
(astromet orbit, GOST scanning law): P = 7 yr, e = 0.3, a 10 MJup companion
around a 1 Msun star at 100 pc, G = 10, 90 transits of ten CCD rows each.
The period is longer than the DR4 baseline, which is the case RSVPs is for.

This is not real Gaia data.
"""
from __future__ import annotations

import json
from importlib import resources
from typing import Any

import pandas as pd

__all__ = ["example_path", "load_example", "example_true_rv"]

_CSV, _TRUTH, _RV = "dr4_sim.csv", "dr4_sim_truth.json", "dr4_sim_true_rv.csv"


def example_path(name: str = _CSV):
    """Path of a bundled file (``"dr4_sim.csv"`` or ``"dr4_sim_truth.json"``)
    as a context manager, as :func:`importlib.resources.as_file` returns it."""
    return resources.as_file(resources.files(__name__) / name)


def load_example() -> tuple[pd.DataFrame, dict[str, Any]]:
    """The bundled system.

    Returns
    -------
    tab : pandas.DataFrame
        Transit table, ready for :func:`rsvps.fit`.
    truth : dict
        The true orbit as :func:`rsvps.simulate.simulate` wrote it, plus:

        ``ra``, ``dec``
            sky position [deg]
        ``P_day``, ``e``, ``m2_mjup``, ``plx``
            the true values under the column names of
            :func:`rsvps.orbits.param_table`
        ``inc_deg_fit``
            the inclination in the convention of the fit (astromet, the
            simulator, defines it with the opposite handedness:
            ``180 - inc_deg``)
    """
    from ..data import load_dr4_transits, target_coords

    with example_path(_CSV) as csv:
        tab = load_dr4_transits(csv)
        ra, dec = target_coords(csv)
    truth = json.loads((resources.files(__name__) / _TRUTH).read_text())
    truth.update(ra=ra, dec=dec, P_day=truth["period_day"], plx=truth["plx_mas"],
                 inc_deg_fit=180.0 - truth["inc_deg"])
    return tab, truth


def example_true_rv(t_mjd, truth: dict[str, Any] | None = None):
    """True stellar RV [m/s] of the bundled system at ``t_mjd`` (MJD), without
    systemic velocity.

    Between MJD 56000 and 66000 (2012 to 2039) this interpolates a curve
    stored with the package (computed with :func:`rsvps.simulate.true_rv` on a
    2-day grid; the interpolation error is about 0.002 m/s) and needs nothing
    extra. Outside that range it calls the simulator, which needs the ``sim``
    extra.
    """
    import numpy as np

    t = np.asarray(t_mjd, float)
    curve = pd.read_csv(resources.files(__name__) / _RV)
    grid = curve["t_mjd"].to_numpy()
    if t.size and grid[0] <= t.min() and t.max() <= grid[-1]:
        return np.interp(t, grid, curve["rv_ms"].to_numpy())
    from ..simulate import true_rv

    if truth is None:
        _, truth = load_example()
    return true_rv(truth, t)
