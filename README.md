# RSVPs

**R**adial-velocity **S**cheduling **V**ia **P**osterior**s**: plan radial-velocity (RV)
follow-up of orbits found in Gaia epoch astrometry.

Gaia DR4 epoch astrometry reveals stars that wobble because of an unseen companion. When the
orbit is longer than the 5.5-year DR4 baseline, the astrometry alone leaves period,
eccentricity and companion mass poorly known. A handful of precise RVs can settle them, if
they are taken at the right times. RSVPs answers three questions:

1. **What does the astrometry allow?** Fit one dark companion and get posterior draws of the
   orbit, with the stellar RV curve each draw predicts.
2. **When should I observe?** Score any set of dates by how well RVs taken on them would pin
   the orbit down, and search for the best set among the nights the target is observable from
   your site.
3. **What do I know afterwards?** Fit astrometry and RVs together, including the multi-modal
   posteriors that precise RVs leave behind.

```python
import numpy as np
import rsvps

tab, truth = rsvps.load_example()                       # a bundled simulated system
res = rsvps.fit(tab, period_min=2.5 * 365.25)           # astrometric fit (harv)

t = np.arange(61406.0, 61406.0 + 5 * 365.25, 8.0)      # MJD grid over a 5-year campaign
cand = rsvps.candidate_dates(t, truth["ra"], truth["dec"], "kitt_peak")
sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=1.0, sigma=5.0)
chosen, _ = sd.choose(10)                              # the 10 best dates
print(sd.score(chosen), sd.ceiling())                  # (bits, P(pinned)); best possible

rv = ...                                               # your measurements on t[chosen], m/s
joint = rsvps.fit_joint(res, t[chosen], rv, 5.0)        # astrometry + RVs
print(joint.summary(m1=1.0))
```

## Install

Python 3.12 or newer.

```bash
pip install -e .                    # from a clone of this repository
pip install -e ".[plot]"            # + matplotlib figures
pip install -e ".[sim]"             # + simulate DR4 epoch astrometry (astromet, GOST)
pip install -e ".[epochalypse]"     # + the epochalypse catalog add-on
pip install -e ".[all,test,docs]"   # everything
```

The fits run on [harv](https://github.com/adrn/harv) (JAX). No GPU is needed.

## Documentation

The `docs/` folder is a Sphinx site (Markdown pages, API reference from the docstrings):

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html      # then open docs/_build/html/index.html
```

`.readthedocs.yaml` builds the same site on Read the Docs.

Start with `docs/quickstart.md` and `docs/concepts.md`. `examples/quickstart.py` runs the
whole pipeline on the bundled system, and `examples/rv_followup.ipynb` is the same as a
notebook with figures.

## What is in the box

| Module | Purpose |
|---|---|
| `rsvps.data` | read DR4 epoch astrometry, reduce CCD rows to transits, single-star fit |
| `rsvps.fitting` | `fit` (astrometry) and `fit_joint` (astrometry + RVs) |
| `rsvps.orbits` | posterior draws to elements, companion masses, RV curves |
| `rsvps.design` | `SolutionDesign`: score and choose RV dates |
| `rsvps.observability` | which dates the target is observable from a site |
| `rsvps.plotting` | RV curve families, posterior comparisons, schedules |
| `rsvps.simulate` | simulate DR4 epoch astrometry (optional) |
| `rsvps.epochalypse` | read the epochalypse catalog and its true orbits (optional add-on) |
| `rsvps.datasets` | a bundled simulated system |

## Tests

```bash
pip install -e ".[test,plot,sim]"
pytest -m "not slow"      # seconds
pytest                    # adds small real fits: about half a minute
```

## Status

Alpha. The design criterion has been checked against full joint fits on a small number of
simulated systems only; see `docs/validation.md` for what has and has not been tested.

## License

MIT.
