# Quickstart

The whole pipeline on the simulated system that ships with RSVPs. The same steps are in
`examples/quickstart.py` (a script) and `examples/rv_followup.ipynb` (a notebook with figures).

The system: a 10 M_J companion on a 7-year orbit with e = 0.3 around a 1 M_sun star at 100 pc.
Seven years is longer than the 5.5 years of DR4, so Gaia sees only part of the orbit.

:::{admonition} Run time
:class: note
With the settings below, on a laptop: the astrometric fit about a minute, the date search
about four, the joint fit about two. `python examples/quickstart.py --quick` uses reduced
settings (output shown at the end of this page).
:::

## 0. Data

```python
import numpy as np
from astropy.time import Time
import rsvps

tab, truth = rsvps.load_example()
M1 = truth["m1_msun"]
```

`tab` is a [transit table](guide/data.md): one row per Gaia transit, with the along-scan
position, its error, the scan angle and the parallax factor. For your own source use
`rsvps.load_dr4_transits("file.csv")`.

## 1. Fit the astrometry

```python
res = rsvps.fit(tab, seed=0, n_prior=25_000_000, period_min=2.5 * 365.25)
print(res.summary(m1=M1))
```

`period_min` restricts the prior to periods above 2.5 years. That is an assumption: drop it (and
use `n_prior=50_000_000`) if the orbit could be short. See
[Astrometric fit](guide/astrometric-fit.md#cutting-short-periods).

`res.summary` prints the 16th, 50th and 84th percentiles of period, eccentricity, companion
mass, inclination, parallax and RV semi-amplitude.

## 2. Candidate dates

```python
t_start = Time("2027-01-01").mjd
t = np.arange(t_start, t_start + 5 * 365.25, 8.0)          # one date every 8 days for 5 years
cand = rsvps.candidate_dates(t, truth["ra"], truth["dec"], "kitt_peak")
```

`t` is the date grid of the campaign and `cand` the indices of the dates on which the target is
up in a dark sky from the site ([Observability](guide/observability.md)).

## 3. Choose the dates

```python
sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=M1, sigma=5.0)   # 5 m/s per RV
chosen, hist = sd.choose(10)
even = rsvps.even_epochs(cand, 10)

print("astrometry alone:", sd.prior_prob)
print("designed:", sd.score(chosen))        # (bits, P(pinned))
print("even:    ", sd.score(even))
print("ceiling: ", sd.ceiling())
print([Time(t[i], format="mjd").iso[:10] for i in chosen])
```

**P(pinned)** is the expected share of the posterior, after the RVs, that lies within 10% in
period, 0.05 in eccentricity and 15% in mass of the true orbit. **bits** is the gain of that
probability over the astrometry alone, on a log2 scale. The **ceiling** is the score with an RV
on every candidate date. [Concepts](concepts.md) explains all three.

## 4. Observe

Here the "observation" is simulated from the true orbit: true RV plus noise plus an arbitrary
zero point. With real data, this is where your measurements come in.

```python
rng = np.random.default_rng(1)
rv_obs = rsvps.datasets.example_true_rv(t[chosen]) + 5.0 * rng.standard_normal(10) + 1234.0
```

## 5. Fit astrometry and RVs together

```python
joint = rsvps.fit_joint(res, t[chosen], rv_obs, 5.0, seed=0)
print(joint, joint.info["converged"])
print(joint.summary(m1=M1))
```

Check `converged`. [Joint fit](guide/joint-fit.md) explains the three samplers behind it.

## 6. Look at it

```python
from rsvps import plotting          # pip install -e ".[plot]"

t_long = np.arange(56800.0, t_start + 10 * 365.25, 8.0)
true_curve = rsvps.datasets.example_true_rv(t_long)

plotting.plot_rv_family(res, t_long, true_rv=true_curve, campaign=(t[0], t[-1]))
plotting.plot_rv_family(joint, t_long, rv_t_mjd=t[chosen], rv_obs=rv_obs, rv_err=5.0,
                        true_rv=true_curve, campaign=(t[0], t[-1]))
plotting.plot_posteriors({"astrometry + RVs": joint.param_table(m1=M1),
                          "astrometry only": res.param_table(m1=M1, mirror=False)},
                         truth=truth, range_from=["astrometry only"], bands=False)
```

## Output of the quick run

`python examples/quickstart.py --quick` (6 RVs, fewer prior draws and mixture components)
prints:

```{literalinclude} _quickstart_output.txt
:language: text
```

Reading it:

- **Astrometry alone** fixes the parallax and the companion mass (the star is bright and
  nearby), but the period is uncertain by a factor of about three and the eccentricity is
  anywhere from 0.2 to 0.7. Only 4% of the posterior is within the tolerance of the truth.
- **Design**: six RVs over five years are predicted to raise that to about 0.6. Designed and
  even dates are close, and the ceiling is 0.75, so this campaign is near what the window
  allows.
- **Joint fit**: the RVs left only 7 of the astrometric draws effective, so NUTS ran; its chains
  disagreed (r_hat = 1.31) and the importance step corrected them (`NUTS + importance`,
  converged). The period is now known to about 1%: 2597 d against a true 2557 d, which is 1.5
  sigma high for this noise realisation. The companion mass is 11.1 ± 0.6 M_J, about 2 sigma
  above the true 10; the astrometry alone already gave 11.1.

The whole quick run took 1 minute 45 seconds on a 10-core laptop at low priority.

These numbers come from reduced settings and one noise realisation. The full settings above
take longer and were not run for this page.

## Next

- [Concepts](concepts.md), before trusting a schedule.
- [Choosing dates](guide/design.md): tolerances, constraints, campaign planning.
- Your own data: [Data](guide/data.md).
