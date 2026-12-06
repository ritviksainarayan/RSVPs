# Choosing dates

`rsvps.SolutionDesign` scores sets of RV dates and searches for the best one. Read
[Concepts](../concepts.md) first for what the scores mean.

## Build the design

```python
import rsvps

sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=1.0, m1_err=0.05, sigma=5.0)
```

- `res`: the astrometric fit.
- `t`: the date grid (MJD); `cand`: indices of the candidate dates
  ([Observability](observability.md)).
- `m1`, `m1_err`: primary mass and uncertainty, for the companion mass.
- `sigma`: RV uncertainty per measurement, in m/s.

Setting up takes 5 to 10 seconds. It is the same as
`rsvps.SolutionDesign(res.param_table(m1, m1_err), t, cand, sigma=5.0)`.

### Tolerance

The tolerance defines "the same solution". The default is

```python
rsvps.DEFAULT_TOL == dict(P_day=0.10, e=0.05, m2_mjup=0.15)
```

10% in period, 0.05 in eccentricity (absolute) and 15% in companion mass. Set it to what you
need to know:

```python
sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=1.0, sigma=5.0,
                                  tol=dict(P_day=0.05, e=0.10, m2_mjup=0.10))
```

The eccentricity tolerance is usually the hardest to meet: eccentricity often stays broad after
the RVs when period and mass are already well determined. If you care about the mass and not
the eccentricity, loosen `e`.

## Score a schedule

```python
bits, prob = sd.score(epochs)     # epochs: indices into t
```

- `prob` is **P(pinned)**: the expected posterior probability within the tolerance of the truth.
- `bits` is the mean log2 gain of that probability over the astrometry alone.

Reference points:

```python
sd.prior_prob                 # P(pinned) with no RVs at all
sd.ceiling()                  # an RV on every candidate date: the best this campaign can do
even = rsvps.even_epochs(cand, 10)
sd.score(even)                # the same number of dates, evenly spread
```

A random schedule for comparison:

```python
import numpy as np
rng = np.random.default_rng(0)
rand = np.array([sd.score(rng.choice(cand, 10, replace=False)) for _ in range(40)])
np.median(rand, axis=0)
```

One score takes about 0.1 s.

## Search

```python
chosen, hist = sd.choose(10)
```

`chosen` is the sorted list of grid indices; `t[chosen]` are the dates. `hist` holds the score
after each pick, the last entry being the final score.

The search is greedy:

1. the first two dates are chosen together, by trying all pairs of `n_pair` (default 30) evenly
   spaced candidates. A single RV carries no information when the zero point is unknown;
2. dates are added one at a time, each the best given those already chosen;
3. `n_refine` passes (default 1) replace each date in turn by the best candidate with the others
   held fixed.

It is deterministic. For 10 dates and about 100 candidates it takes a few minutes; the time
grows with the number of candidates times the number of dates. Thin the candidates
(`candidate_dates(..., every=2)`) to speed it up.

Options:

```python
chosen, hist = sd.choose(10, min_sep_days=20.0)      # at least 20 days between dates
more, _ = sd.choose(4, existing=chosen)              # 4 more dates around ones already fixed
chosen, hist = sd.choose(10, verbose=True)           # print the score after each pick
```

`existing` holds dates fixed while choosing others. It does not use measurements already taken;
see [RVs already in hand](#rvs-already-in-hand).

## Reading the output

A typical report:

```
astrometry alone:  P(pinned) = 0.002
designed   5.00 bits, P(pinned) = 0.15
even       4.82 bits, P(pinned) = 0.14
random     3.81 bits, P(pinned) = 0.08  (median of 40)
ceiling    6.03 bits, P(pinned) = 0.28  (an RV on all 173 candidate dates)
```

- The RVs help a great deal: the probability of the right solution rises by about 5 bits, a
  factor of 30.
- Designed and even dates are close. Random dates are clearly worse.
- The ceiling is 0.28: even with an RV on every candidate night this campaign would not pin the
  orbit to the default tolerance. A longer window is the remedy, not better dates.

Treat differences of a few hundredths in P(pinned), or a tenth of a bit, as ties.

## Planning the campaign, not only the dates

Because a score takes a tenth of a second, the design answers campaign-level questions quickly.
Rebuild it for each window or precision and compare ceilings and even schedules:

```python
for years in (3, 5, 8):
    t = np.arange(t_start, t_start + years * 365.25, 8.0)
    cand = rsvps.candidate_dates(t, ra, dec, "paranal")
    for sigma in (5.0, 20.0):
        sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=M1, sigma=sigma)
        print(years, sigma, sd.score(rsvps.even_epochs(cand, 10))[1], sd.ceiling()[1])
```

On the one system where this was done, the baseline dominated: ten RVs at 20 m/s over eight
years were predicted to do better than twenty at 5 m/s over three
([table](../validation.md#baseline-number-of-rvs-and-precision)).

## A quick posterior

```python
draws, n_eff = sd.posterior(chosen, rv_obs)       # dict with P_day, e, m2_mjup
```

Given measured RVs on grid dates, this samples the design model's own posterior in milliseconds.
It is useful for trying many schedules or noise realisations. It is **not** a substitute for
[`fit_joint`](joint-fit.md): in the one comparison made it reproduced the ridge and the
long-period alias but was biased low in eccentricity by 0.1 to 0.15. `n_eff` is the effective
number of mixture components carrying the result; a value of a few means it is rough.

## RVs already in hand

The design assumes all RVs are in the future. If you already have RVs, run `rsvps.fit_joint`
first and build the design from the joint posterior:

```python
joint = rsvps.fit_joint(res, rv_t, rv, rv_err)
sd = rsvps.SolutionDesign(joint.param_table(m1=M1), t, cand, sigma=5.0)   # no mirrors: the RVs chose
```

This makes the procedure sequential. It follows from the method but has not been tested. The
design gives the new RVs their own zero point, separate from that of the old ones, which is
conservative if they come from the same instrument.

## Settings

| Argument | Default | Effect |
|---|---|---|
| `n_comp` | 2000 | mixture components (a random subset of the rows). More is finer and slower. |
| `n_mc` | 300 | pseudo-truths averaged over. More gives less noise in the score. |
| `n_neigh` | 64 | neighbours behind each local covariance |
| `h` | 0.7 | bandwidth factor of the local covariance |
| `seed` | 1 | components, pseudo-truths and noise |

Varying `n_neigh` and `h` changed the widths of the quick posterior by tens of per cent in
tests, but not the qualitative picture. For a faster, rougher design use `n_comp=600`,
`n_mc=120`.

The same pseudo-truths and noise are used for every schedule scored by one `SolutionDesign`, so
differences between schedules are not blurred by Monte Carlo noise. Scores from two designs
built with different seeds, grids or settings are not comparable to that precision.

## The older criterion

`rsvps.design.greedy_epochs` maximises the sample-based information gain
(`rsvps.design.mutual_information`). With precise RVs it saturates and cannot rank schedules
([why](../concepts.md#why-the-obvious-design-criterion-fails)); on the test system the dates it
chose scored like random ones. It is kept for comparison.
