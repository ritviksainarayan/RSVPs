# Figures

`rsvps.plotting` needs matplotlib (`pip install -e ".[plot]"`). Every function returns the
matplotlib object it drew on and never calls `plt.show()`, so you can restyle or save the
result.

```python
from rsvps import plotting
```

## RV curve family

```python
import numpy as np

t_long = np.arange(56800.0, t_start + 10 * 365.25, 8.0)

# what the astrometry allows: grey curves, both mirror signs
ax = plotting.plot_rv_family(res, t_long, true_rv=true_curve, campaign=(t_start, t_end))

# what astrometry + RVs allow: coloured by period, with the measurements
ax = plotting.plot_rv_family(joint, t_long, rv_t_mjd=t[chosen], rv_obs=rv_obs, rv_err=5.0,
                             true_rv=true_curve, campaign=(t_start, t_end))
```

When measurements are given, every curve is shifted by its own best-fit offset to them, and so
is the true curve. The RV zero point is arbitrary, so this is the fair comparison: the curves
agree where the data are and fan out where they are not. The time span of the Gaia epochs and
the campaign are shaded.

`true_rv` is the true curve evaluated on the same times, if you have one (simulations).

!!! note "Stale state"
    The measured RVs, the joint fit and the true curve must belong to the same system and the
    same schedule. In a notebook, after changing the system or rerunning the design, rerun the
    cells that simulate the RVs and fit them before plotting. Measurements that do not sit on
    the true curve are the symptom.

## Comparing posteriors

```python
fig = plotting.plot_posteriors(
    {"designed": joint.param_table(m1=M1), "even": joint_even.param_table(m1=M1)},
    truth=dict(P_day=truth["P_day"], e=truth["e"], m2_mjup=truth["m2_mjup"]),
    cols=("P_day", "e", "m2_mjup"))
```

One panel per column. All histograms in a panel share bins and show the fraction of draws per
bin. Each table's median is a dashed line and its 16th to 84th percentile range is shaded; the
truth is a black line. The period is shown in years unless `period_in_years=False`.

The axis range is the central 99% of the tables named in `range_from` (default: all of them). To
show a much wider posterior for context without flattening the narrow ones, leave it out of
`range_from`:

```python
fig = plotting.plot_posteriors(
    {"designed": post_j, "even": post_even, "astrometry only": res.param_table(m1=M1, mirror=False)},
    range_from=["designed", "even"])
```

## Schedules

```python
ax = plotting.plot_schedule(t, {"designed": chosen, "even": even}, cand=cand)
```

One row of ticks per schedule, with the candidate dates in grey behind. Seasons show up as gaps.

## Orbital angles

```python
fig = plotting.plot_orbit_angles(inc_deg=55, Omega_deg=60, omega_deg=65, e=0.3)
```

Two views of the star's orbit, on the sky and in perspective, with \(i\), \(\Omega\) and
\(\omega\) drawn in. Useful for explaining the [conventions](../conventions.md).
