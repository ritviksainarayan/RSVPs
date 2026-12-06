# Joint fit

```python
joint = rsvps.fit_joint(res, rv_t_mjd, rv_ms, rv_err_ms)
print(joint)                       # Fit(kind='joint', ...)
print(joint.info["converged"])
print(joint.summary(m1=1.0))
```

`rsvps.fit_joint` fits the astrometry of `res` (from `rsvps.fit`) together with stellar RVs.

- `rv_t_mjd`: times (MJD). `rv_ms`: values in m/s. `rv_err_ms`: errors in m/s, a scalar or one
  per RV.
- Any constant offset in the RVs is absorbed: one systemic velocity is fitted, with a Gaussian
  prior of width `sigma_vsys_kms` (default 100 km/s).
- The RV semi-amplitude is tied to the astrometric orbit
  ([dark companion](../concepts.md#the-dark-companion-tie)), so the RVs also decide between each
  orbit and its mirror.

The result is a `Fit` with `kind="joint"`. Its `param_table`, `predict_rv` and `summary` work as
for an astrometric fit, without mirrors.

## Three samplers

The joint posterior can be anything from nearly as broad as the astrometric one (a few imprecise
RVs) to a few narrow, separate solutions (many precise RVs). No single sampler handles both, so
`fit_joint` escalates:

**1. Reweighting.** Every astrometric draw and its mirror is weighted by the RV likelihood,
with the offset marginalised. If at least `min_ess` (default 150) draws remain effective, they
are resampled and nothing else is needed. This is exact, takes a second, and is the right
method while the posterior is broad. `sampler: "reweighted"`.

**2. NUTS.** Otherwise the RVs have narrowed the posterior so much that the astrometric draws
are too sparse. 16 NUTS chains are started from astrometric draws picked with a tempered RV
likelihood, so that they spread over every region the RVs allow. If the chains agree
(\(\hat R < 1.05\)), done. `sampler: "NUTS"`.

**3. Importance sampling from the chains.** If the chains disagree, the usual reason is that
they sit in **separate solutions**. NUTS explores each but cannot move between them, so it
cannot say how probable each is, and running longer does not help. The chains are then used as
a proposal: a kernel density estimate of each chain, the chains mixed equally; 100 000 draws
from it are weighted by the exact joint posterior divided by the proposal density, and
resampled. This gives each solution its correct weight. `sampler: "NUTS + importance"`.

A typical log for precise RVs:

```
10 RVs: 1 of 8000 astrometric draws (with mirrors) remain effective
NUTS, 16 x 250 draws: min bulk ESS = 92, max r_hat = 1.117
importance sampling with the NUTS chains as proposal: ESS = 971
```

## Check convergence

Always look at `joint.info`:

| Key | Meaning |
|---|---|
| `sampler` | `"reweighted"`, `"NUTS"` or `"NUTS + importance"` |
| `converged` | whether the result can be trusted |
| `ess` | effective sample size of the stage that produced the draws |
| `ess_reweighted` | astrometric draws still effective under the RVs |
| `r_hat`, `n_chains` | NUTS diagnostics |
| `ess_chain_importance` | ESS of stage 3, when it ran |
| `n_rv` | number of RVs |

`r_hat` above 1.05 next to `sampler: "NUTS + importance"` and `converged: True` is expected: it
records that the chains disagreed, which is why stage 3 ran.

If `converged` is false, a warning is issued and the NUTS draws are returned. They describe the
solutions the chains found but not their relative weights. Things that may help (none has
been tested systematically):

- another `seed` (different starting points);
- more chains (`num_chains=32`), which gives stage 3 a broader proposal;
- more warm-up (`num_warmup=3000`) if the chains have not settled.

## Priors

Stage 3 assumes the prior is flat in the sampled parameters: log-uniform in period and uniform
in eccentricity, phase, \(\cos i\), \(\omega\) and \(\Omega\). That holds for the defaults and
for `period_min` / `period_max` cuts. If `res` was fitted with another prior on one of these
(say a Beta prior on eccentricity), stage 3 is skipped with a warning, and a multi-modal
posterior is returned unconverged. Stages 1 and 2 are correct for any prior.

A way around it: fit with the flat prior, then weight the joint draws by the ratio of your
prior to the flat one and resample.

## Reference epoch

For stage 2 the reference epoch is moved so that the likely periastron phases sit near the
middle of harv's phase interval (NUTS cannot step across its ends). The joint fit's
`ref_epoch_mjd` therefore differs from the DR4 epoch. The methods of `Fit` use the right one. If
you call `rsvps.orbits.param_table` or `predict_rv` yourself, pass `joint.ref_epoch_mjd`.

## Comparing with the truth, or two schedules

```python
post = joint.param_table(m1=M1)
tol = rsvps.DEFAULT_TOL
pinned = ((abs(post["P_day"] / truth["P_day"] - 1) < tol["P_day"])
          & (abs(post["e"] - truth["e"]) < tol["e"])
          & (abs(post["m2_mjup"] / truth["m2_mjup"] - 1) < tol["m2_mjup"])).mean()
```

`pinned` is the realised counterpart of the design's P(pinned) for this one truth and this one
noise realisation. To compare two schedules, run `fit_joint` for each on RVs simulated with the
same noise seed, and overlay the results with
[`rsvps.plotting.plot_posteriors`](plotting.md). One realisation of one system does not make a
small difference significant.

## Run time

About two minutes on a laptop when NUTS runs; a second when reweighting suffices.
