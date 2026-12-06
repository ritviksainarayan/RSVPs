# Epochalypse add-on

The **epochalypse** catalog (Yahalomi et al. 2026, *Preparing for the Gaia DR4 Epochalypse*) is
simulated Gaia DR4 epoch astrometry for about five million real main-sequence stars, with zero,
one or two injected companions. `rsvps.epochalypse` reads one of its systems into the RSVPs transit
table and rebuilds its true orbit and true RV curve.

This is what makes a closed-loop test possible on realistic data: fit the astrometry, design the
RVs, "observe" the true orbit on the chosen dates, refit, and compare with the injected truth.
The catalog itself has no RVs; the true RV curve is computed from the injected orbit.

## Setup

```bash
pip install -e ".[epochalypse]"       # pyarrow and jaxoplanet
```

Download the catalog with the `download_catalog.sh` script from its repository
(<https://github.com/dyahalomi/epochalypse>). The tables are about 13.5 GB; the epoch shards of
the one-companion population come on top of that, and all three populations unpack to 28.6 GB.

Tell RSVPs where it is, in any one of these ways:

```python
from rsvps import epochalypse as epx

epx.set_root("/data/epochalypse")                 # for this session
```

```bash
export RSVPS_EPOCHALYPSE_DIR=/data/epochalypse     # for every session
```

or pass `root="/data/epochalypse"` to each function. Without any of these, `./epochalypse` is
used.

The expected layout is the one the download script creates:

```
epochalypse/
  data/stars.csv
  data/index/stars_index.parquet
  data/simulated_astrometry/1_companion/epochs_rank00000_of_00320.parquet ...
  periodograms/characterization_1_companion.parquet ...
```

## Pick a system

```python
cat = epx.characterization("1_companion_high_snr")
long = cat.query("period_1 > 5.5 and ecc_1 < 0.3")[
    ["gaia_source_id", "n_transits_dr4", "period_1", "ecc_1", "mass_pl_1"]]
```

`period_1` is in years and `mass_pl_1` in Jupiter masses. Orbits longer than the 5.5-year DR4
baseline are the interesting ones for RV follow-up.

## Load it

```python
sid = "5479540308694377984"
tab, truth = epx.load_system(sid)          # transit table, truth row
star = epx.star_info(sid)                  # the star's real Gaia DR3 row
ra, dec = star["ra"], star["dec"]
M1 = truth["mass_st_msun"]

true = epx.truth_summary(truth)            # P_day, e, m2_mjup, m1_msun, plx, inc_deg, omega_deg, Omega_deg
```

`tab` goes straight into `rsvps.fit`. The catalog's epochs are already one per transit, so there
is no CCD reduction.

`truth_summary` returns the true values under the column names of `Fit.param_table`, with the
angles in the convention of the fit, so truth and posterior can be compared column by column.

## The true RV

```python
rv_true = epx.true_rv(truth, t_mjd)        # m/s, positive = receding, no systemic velocity
```

A complete experiment:

```python
import numpy as np
import rsvps

res = rsvps.fit(tab, period_min=2.5 * 365.25, n_prior=25_000_000)
cand = rsvps.candidate_dates(t, ra, dec, "paranal")
sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=M1, sigma=5.0)
chosen, _ = sd.choose(10)

rng = np.random.default_rng(1)
rv_obs = epx.true_rv(truth, t[chosen]) + 5.0 * rng.standard_normal(10) + 1234.0
joint = rsvps.fit_joint(res, t[chosen], rv_obs, 5.0)
print(joint.summary(m1=M1).assign(truth=[true["P_day"], true["e"], true["m2_mjup"],
                                         true["inc_deg"], true["plx"], np.nan]))
```

## Conventions

The catalog's conventions differ from the fit's in three ways that the reader handles for you:

| Quantity | Catalog | RSVPs |
|---|---|---|
| time | JD (TCB) | MJD (TCB) |
| scan angle | radians | degrees |
| sky track | jaxoplanet's `central_position`, entered rotated by 180° about the line of sight | as injected |

In the convention of the fit the catalog angles are \(i\) = `inc`, \(\omega\) = `omega`,
\(\Omega\) = `Omega` − 180°. `epx.conventional_elements(truth)` does not rely on that formula: it
measures the angles from the injected sky track and the sign of the true RV, and returns the
largest residual of that fit (`ti_fit_resid_mas`) as a check. `epx.true_sky(truth, t_mjd)` gives
the injected reflex motion.

In development, the reader's true sky track reproduced the injected along-scan positions of a
test system to 1e-13 mas, and its true RV was checked to 1e-5 m/s.

## Two-companion systems

`load_system(sid, population="2_companion")` and `true_rv(truth, t, k=2)` are written to handle
them, one companion at a time, but this has not been tested. The RSVPs fits assume one companion,
so these systems are for testing what goes wrong, not for routine use.

## Scope

This module is specific to the epochalypse catalog's file layout and conventions (320 shards per
population, the column names above). It is kept separate from the core so that the rest of RSVPs
does not depend on it.
