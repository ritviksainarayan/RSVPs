# RV curves and masses

The astrometric fit returns orbits in angular units. This page covers turning them into physical
parameters and RV curves.

## Parameter table

```python
post = res.param_table(m1=1.0, m1_err=0.05)
```

One row per RV curve. For an astrometric fit that is every draw twice: the draw, then its
[mirror](../concepts.md#the-mirror-orbit) (`mirror` column true).

| Column | Unit | Meaning |
|---|---|---|
| `P_day` | d | period |
| `e` | | eccentricity |
| `tperi_mjd` | MJD | time of periastron |
| `inc_deg` | deg | inclination |
| `omega_deg` | deg | argument of periastron of the star |
| `Omega_deg` | deg | position angle of the ascending node |
| `a0_mas` | mas | semi-major axis of the star's orbit on the sky |
| `plx` | mas | parallax |
| `pmra`, `pmdec` | mas/yr | proper motion |
| `m1_msun` | M_sun | primary mass of this row |
| `m2_mjup` | M_J | companion mass |
| `a_au` | AU | relative semi-major axis |
| `K_ms` | m/s | RV semi-amplitude of the star |
| `mirror` | | true for the mirror rows |

Mirror rows differ from their originals only in `omega_deg` and `Omega_deg` (both + 180°).

### `m1` and `m1_err`

The companion mass solves

\[
\frac{m_2^3}{(m_1+m_2)^2} = \frac{a_\star^3}{P^2}\qquad(\mathrm{AU},\ \mathrm{yr},\ M_\odot),
\]

so it needs the primary mass. Each row gets its own primary mass drawn from a normal
distribution with mean `m1` and standard deviation `m1_err` (never below 0.05 M_sun), which puts
the stellar-mass uncertainty into the spread of `m2_mjup`. Roughly, a fractional error \(x\) on
the primary mass adds \(\tfrac{2}{3}x\) to the companion mass.

`m1_err` affects only `m1_msun`, `m2_mjup` and `a_au`. Period, eccentricity, angles, `K_ms` and
the RV curves do not depend on the stellar mass. `m1_err=0` uses `m1` exactly.

### `mirror`

`res.param_table()` and `res.predict_rv()` use `mirror=None`, which means: mirrors for an
astrometric fit, no mirrors for a joint fit. Override it only with a reason:

```python
post = res.param_table(m1=1.0, mirror=False)    # one row per draw, e.g. for histograms
```

For histograms of period, eccentricity, mass or inclination the mirrors add nothing (they have
identical values), so `mirror=False` halves the table. For anything involving RV curves or
\(\omega\), \(\Omega\), keep them.

## RV curves

```python
import numpy as np

t = np.arange(56800.0, 63000.0, 4.0)        # MJD
rv = res.predict_rv(t)                       # (8000, len(t)) m/s for 4000 draws
```

Rows align with `res.param_table()`: row *j* of `rv` is the curve of row *j* of the table, and
rows 4000 to 7999 are the mirrors, equal to minus rows 0 to 3999.

The curves are about the barycentre: no systemic velocity is included. Real RVs have an
arbitrary zero point, which RSVPs always marginalises. To compare curves with measurements by
eye, shift each curve by its own best-fit offset; `rsvps.plotting.plot_rv_family` does this.

The semi-amplitude assumes a dark companion
([the tie](../concepts.md#the-dark-companion-tie)).

## Working with the raw draws

```python
el = res.elements()     # dict of numpy arrays: P_day, e, tperi, omega, Omega, cos_i, a0_mas, plx, pmra, pmdec
```

`rsvps.orbits` has the functions behind the methods (`elements`, `predict_rv`, `param_table`,
`companion_mass`, `rv_semiamp`) for when you want to work on a subset of draws. They take the
reference epoch explicitly: pass `fit.ref_epoch_mjd`, because a joint fit moves it.

`rsvps.orbits.kepler_rv` is a plain numpy Keplerian, used by the design model.
