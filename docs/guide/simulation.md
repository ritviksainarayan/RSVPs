# Simulating data

`rsvps.simulate` makes DR4-like epoch astrometry of a star with one dark companion, with a known
answer. It needs the `sim` extra (`pip install -e ".[sim]"`: astromet, scanninglaw, requests).

```python
from rsvps import simulate

truth = simulate.simulate(
    "sim_out", G=10.0, seed=0, csv_name="dr4_sim.csv", truth_name="dr4_sim_truth.json",
    period=7.0,          # yr
    m1=1.0,              # Msun
    m2=10.0,             # MJup
    e=0.3,
    inc=60.0, Omega=0.0, omega=90.0,     # deg, astromet's conventions (see below)
    dist=100.0,          # pc
    pmrac=8.0, pmdec=-12.0,              # mas/yr
    ra=45.0, dec=45.0)                   # deg
```

This writes `sim_out/dr4_sim.csv`, a CCD-level file in the DR4 pre-release format, and
`sim_out/dr4_sim_truth.json`. Then:

```python
import rsvps

tab = rsvps.load_dr4_transits("sim_out/dr4_sim.csv")
ra, dec = rsvps.data.target_coords("sim_out/dr4_sim.csv")
rv_true = simulate.true_rv(truth, t_mjd)          # stellar RV [m/s], no systemic velocity
```

The system bundled with the package (`rsvps.load_example()`) was made with exactly the call
above.

## What is simulated

- **The orbit**: astromet, with the companion dark (`l=0`).
- **The scanning law**: transit times, scan angles and parallax factors from ESA's Gaia
  Observation Forecast Tool (GOST) for the DR4 window (25 July 2014 to 20 January 2020), with
  the known data gaps removed (scanninglaw's DR3 astrometry gap list, which runs through the DR4
  window).
- **The measurements**: ten CCD rows per transit, one sky-mapper row (never used by AGIS) and
  nine astrometric-field rows 4.86 s apart, each with Gaussian noise of `astromet.sigma_ast(G)`.

`seed` fixes the noise and, unless you pass `tperi`, the orbital phase.

## GOST queries and the cache

GOST is queried over the network once per sky position, which can take a minute, and the answer
is cached in `~/.cache/rsvps/gost` (or `$RSVPS_CACHE_DIR/gost`). Later simulations at the
same position are offline.

## Angle conventions

!!! warning
    `inc`, `Omega` and `omega` passed to `simulate` are **astromet's inputs** and do not follow
    the convention of the fit. Do not compare them with the posterior directly.

`simulate.conventional_elements(truth)` returns the angles the fit should recover. It measures
them from the simulated sky track and RV curve (a Thiele-Innes fit, with the RV sign settling
the mirror), so it does not depend on getting a conversion formula right:

```python
std = simulate.conventional_elements(truth)       # inc_deg, Omega_deg, omega_deg
```

For the inclination the relation is `180 - inc`.

## Limits

The simulation is a single dark companion with white Gaussian noise. There are no attitude or
calibration systematics, no outliers, no blended sources and no second companion. The
[epochalypse catalog](epochalypse.md) uses Gaia's own noise terms for real stars and is the
better test of realism.
