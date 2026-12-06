# Astrometric fit

```python
import rsvps

tab, truth = rsvps.load_example()
res = rsvps.fit(tab, n_draws=4000, seed=0)
```

`rsvps.fit` fits one dark companion to the transit table (or to the path of a CCD-level CSV) and
returns a [`Fit`](../api/fitting.md).

## The model

harv's `StandardGaiaAstrometry` model. Six parameters are sampled: period, eccentricity, phase
of periastron, \(\cos i\), \(\omega\) and \(\Omega\). Six more enter the along-scan position
linearly and are integrated out analytically for every sampled orbit: the position offset (two),
the proper motion (two), the parallax, and the size of the star's orbit.

There are no masses in the model; see [RV curves and masses](rv-curves.md).

## The sampler

1. **Importance sampling from the prior.** `n_prior` orbits are drawn from the prior, the
   marginal likelihood of each is computed, and the best `top_k` are kept with their weights.
   Because the draws come from the whole prior, they cover every separate period alias in
   proportion to its probability. If their effective sample size (ESS) is at least `min_ess`
   and they hold more than 95% of the posterior mass, they are resampled to `n_draws` equally
   weighted draws. `info["sampler"]` is `"importance"`.
2. **NUTS as fallback.** If the posterior is too narrow for prior sampling (a well-measured
   orbit, with a period well inside the Gaia baseline), 16 NUTS chains are started from the
   weighted draws. `info["sampler"]` is `"NUTS"`.

For orbits longer than the baseline, which is the case RSVPs is for, stage 1 is the right tool:
the posterior is broad, curved and often multi-modal, and NUTS mixes poorly on it. Do not force
NUTS by raising `min_ess`.

## Reading the result

```python
print(res)                    # Fit(kind='astrometry', n_draws=4000, sampler='importance', ess=...)
print(res.info)
print(res.summary(m1=1.0))    # 16/50/84% of P, e, companion mass, inclination, parallax, K
```

`res.info` contains:

| Key | Meaning |
|---|---|
| `sampler` | `"importance"` or `"NUTS"` |
| `ess` | effective number of independent draws behind the result |
| `ess_importance`, `weight_captured` | ESS of the importance stage, and the share of the posterior mass in the kept draws |
| `n_prior` | prior draws evaluated |
| `n_transits`, `chi2_single_star`, `parallax_5p` | from the single-star fit |
| `r_hat`, `n_chains` | only when NUTS ran |

An ESS in the thousands means the 4000 draws are close to independent. An ESS of a few hundred
is enough for medians and 68% intervals; the tails are then rough.

## Priors

| Parameter | Default prior |
|---|---|
| period | log-uniform, 50 d to 15 000 d (41 yr) |
| eccentricity | uniform on [0, 0.99] |
| phase, \(\cos i\), \(\omega\), \(\Omega\) | uniform |
| parallax | half-normal, width 50 mas |
| position offsets | normal, width 100 mas |
| proper motion | normal, width set by a tangential velocity of 100 km/s at the parallax |
| orbit size | period-dependent normal, width 0.1 AU at P = 1 yr |

The defaults are in `rsvps.fitting.PRIOR`. Change any of them through keyword arguments:

```python
res = rsvps.fit(tab, period_min=2.5 * 365.25, period_max=20000.0)      # days
res = rsvps.fit(tab, eccentricity=rsvps.dist.Beta(0.867, 3.03))         # a numpyro distribution
res = rsvps.fit(tab, sigma_a0=rsvps.Q(0.3, "AU"))                       # a unxt quantity
```

### Cutting short periods

A long orbit's posterior usually carries short-period aliases (near 0.28 yr on one test system).
If you are confident the orbit is long, `period_min` removes them:

```python
res = rsvps.fit(tab, period_min=2.5 * 365.25, n_prior=25_000_000)
```

This is an **assumption**, not a measurement. The argument for it is that an orbit shorter than
about half the DR4 baseline would have been well measured by Gaia itself. With a narrower prior,
lower `n_prior` in proportion: the same density of draws then falls where the posterior is. On
one test system the cut removed 10% of the posterior (all of it below one year) and, with half
the prior draws, gave nearly the same ESS in about a third of the time.

### Eccentricity priors

The posterior of the eccentricity follows whatever prior you choose when Gaia covers only part
of the orbit; period and mass change much less. A population prior (for example a Beta
distribution fitted to RV planets) is reasonable for a sample but pulls a genuinely eccentric
system toward low eccentricity. The default is uniform.

!!! warning
    With a non-uniform prior on a sampled parameter, `rsvps.fit_joint` cannot apply its
    multi-mode correction and says so. See [Joint fit](joint-fit.md#priors).

## How many draws

`n_draws=4000` is plenty for describing the astrometric posterior. It does not limit the joint
fit, which resamples anyway. The one place more draws may help is the date design, which builds
its local models from them; `n_draws=16000` costs no extra sampling time as long as the ESS
supports it, but makes the design setup and RV-curve plots slower. Whether it changes the chosen
dates has not been tested.

## Reproducibility

The fit is deterministic for a given `seed`, data and settings.
