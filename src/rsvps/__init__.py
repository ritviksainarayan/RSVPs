"""RSVPs: Radial-velocity Scheduling Via Posteriors.

Plan radial-velocity follow-up of orbits found in Gaia epoch astrometry:

1. fit one dark companion to the epoch astrometry (:func:`fit`);
2. predict the stellar RV curve of every posterior draw
   (:meth:`Fit.predict_rv`);
3. choose the RV dates that best pin down the orbit
   (:class:`SolutionDesign`), among the dates the target is observable
   (:func:`candidate_dates`);
4. fit astrometry and RVs together (:func:`fit_joint`).

The names below are loaded on first use, so ``import rsvps`` is fast and the
numpy-only parts (design, observability, data) work without importing JAX.

Submodules: :mod:`rsvps.data`, :mod:`rsvps.fitting`, :mod:`rsvps.orbits`,
:mod:`rsvps.design`, :mod:`rsvps.observability`, :mod:`rsvps.plotting`,
:mod:`rsvps.datasets`, and the optional :mod:`rsvps.simulate` and
:mod:`rsvps.epochalypse`.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from ._version import __version__

_SUBMODULES = ("constants", "data", "datasets", "design", "epochalypse", "fitting",
               "observability", "orbits", "plotting", "simulate")

_EXPORTS = {
    # fitting
    "Fit": "fitting", "fit": "fitting", "fit_joint": "fitting", "Q": "fitting", "dist": "fitting",
    # orbits
    "elements": "orbits", "predict_rv": "orbits", "param_table": "orbits",
    "companion_mass": "orbits", "rv_semiamp": "orbits", "kepler_rv": "orbits",
    # design
    "SolutionDesign": "design", "even_epochs": "design", "DEFAULT_TOL": "design",
    # observability
    "candidate_dates": "observability", "observable_from_site": "observability",
    "SITES": "observability",
    # data
    "load_dr4_transits": "data", "five_parameter_fit": "data", "check_transits": "data",
    "TRANSIT_COLUMNS": "data",
    # datasets
    "load_example": "datasets",
    # constants
    "DR4_REF_EPOCH_MJD": "constants",
}

__all__ = ["__version__", *_SUBMODULES, *_EXPORTS]


def __getattr__(name: str):
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    elif name in _SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:  # so that type checkers and IDEs see the lazy names
    from . import (
        constants,
        data,
        datasets,
        design,
        epochalypse,
        fitting,
        observability,
        orbits,
        plotting,
        simulate,
    )
    from .constants import DR4_REF_EPOCH_MJD
    from .data import TRANSIT_COLUMNS, check_transits, five_parameter_fit, load_dr4_transits
    from .datasets import load_example
    from .design import DEFAULT_TOL, SolutionDesign, even_epochs
    from .fitting import Fit, Q, dist, fit, fit_joint
    from .observability import SITES, candidate_dates, observable_from_site
    from .orbits import (
        companion_mass,
        elements,
        kepler_rv,
        param_table,
        predict_rv,
        rv_semiamp,
    )
