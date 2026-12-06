# Data

Everything in RSVPs starts from a **transit table**: a pandas DataFrame with one row per Gaia
field-of-view transit.

## The transit table

| Column | Unit | Meaning |
|---|---|---|
| `epoch` | MJD (TCB) | time of the transit |
| `scan_pos_angle` | deg | scan direction: 0 = north, 90 = east |
| `parallax_factor_al` | | along-scan parallax factor |
| `centroid_pos_al` | mas | along-scan position, relative to the reference position at the reference epoch |
| `centroid_pos_error_al` | mas | its uncertainty |

These five are required (`rsvps.TRANSIT_COLUMNS`). Extra columns are ignored. The reference epoch
is J2017.5, `rsvps.DR4_REF_EPOCH_MJD = 57936.375`.

Each transit measures the star's position along one direction only. For a single star,

$$
\eta_k = \Delta\alpha^{*}\sin\psi_k + \Delta\delta\cos\psi_k
+ \mu_{\alpha^{*}}\,\Delta t_k\sin\psi_k + \mu_{\delta}\,\Delta t_k\cos\psi_k + \varpi f_k ,
$$

with $\psi_k$ the scan angle, $f_k$ the parallax factor and $\Delta t_k$ the time since the
reference epoch.

`rsvps.check_transits(tab)` validates a table (columns present, finite values, positive errors,
at least six transits) and is called by `rsvps.fit`.

## From a DR4 CCD-level file

The archive's epoch astrometry has one row per CCD, about nine per transit.
`rsvps.load_dr4_transits` reads such a CSV and reduces it:

```python
import rsvps

tab = rsvps.load_dr4_transits("my_source.csv")                 # a file with one source
tab = rsvps.load_dr4_transits("many.csv", source_id=123456)    # pick one of several
```

The file needs the columns `source_id`, `transit_id`, `epoch`, `scan_pos_angle`,
`parallax_factor_al`, `centroid_pos_al`, `ipd_error_al` and `used_by_agis_al`. Lines starting
with `#` are comments.

The reduction, for each transit:

1. keep the CCD rows with `used_by_agis_al` true;
2. take the **median** of their positions as the transit position;
3. take as its error the standard deviation of that median over 256 bootstrap resamples, but not
   less than `median(ipd_error_al) / sqrt(n)`.

This is the reduction described in the Octofitter DR4 pre-release documentation. The bootstrap is
seeded with the source id, so the same file always gives the same table.

:::{admonition} Column names
:class: warning
The reader was written against the DR4 pre-release format and simulated files. Check the
column names and units of the real archive product against the table above before relying
on it, in particular that `scan_pos_angle` is in degrees and `epoch` in MJD.
:::

## From your own arrays

Any source of along-scan measurements works. Build the table yourself:

```python
import pandas as pd

tab = pd.DataFrame(dict(
    epoch=t_mjd,                      # MJD (TCB)
    scan_pos_angle=psi_deg,           # degrees, 0 = north, 90 = east
    parallax_factor_al=f_al,
    centroid_pos_al=eta_mas,
    centroid_pos_error_al=sigma_mas,
))
tab = rsvps.check_transits(tab)
```

## The single-star fit

`rsvps.five_parameter_fit(tab)` fits the single-star model above by weighted least squares and
returns the parameters, their covariance and the chi-square.
`rsvps.data.single_star_residuals(tab)` returns what that model leaves: the orbit plus noise.

```python
import numpy as np

p, cov, chi2 = rsvps.five_parameter_fit(tab)
print(f"parallax = {p[4]:.3f} mas, chi2 = {chi2:.0f} for {len(tab) - 5} degrees of freedom")
resid = rsvps.data.single_star_residuals(tab)
```

A chi-square far above the number of degrees of freedom is the sign of a companion. RSVPs uses
the fitted parallax to set the widths of the orbit-size and proper-motion priors; the parallax is
still a free parameter of the orbit fit.

## The bundled example

`rsvps.load_example()` returns the transit table and the true orbit of a simulated system shipped
with the package: a 10 M_J companion on a 7-year, e = 0.3 orbit around a 1 M_sun star at 100 pc,
G = 10, 90 transits. It is not real Gaia data. `rsvps.datasets.example_true_rv(t_mjd)` gives its
true RV curve.

## Other sources

- [Simulate your own system](simulation.md).
- [Read a system of the epochalypse catalog](epochalypse.md).
