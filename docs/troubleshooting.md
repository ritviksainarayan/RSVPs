# Troubleshooting

## `candidate_dates` raises "not observable from latitude ..."

The target never gets high enough from that site in a dark sky. The usual cause is the wrong
hemisphere: a target at Dec −61° cannot be observed from Kitt Peak. Pick a site at a suitable
latitude (`rsvps.SITES`, or pass `(lat, lon)`), or relax `min_alt`, `max_sun_alt` or `min_hours`
if you really can observe lower or in twilight.

## "only N free candidate dates for M distinct epochs"

There are fewer candidates than dates requested. Lengthen the campaign, use a denser grid, or
lower `every`.

## The joint fit prints `converged: False`

NUTS chains disagreed and the correction did not reach the required effective sample size. The
draws describe the solutions found but not their relative weights. Try another `seed`, more
chains (`num_chains=32`) or a longer warm-up. See
[Joint fit](guide/joint-fit.md#check-convergence).

## "NUTS has not converged" from `rsvps.fit`

The astrometric fit fell back to NUTS and the chains disagree. This happens when the importance
stage narrowly fails on a broad posterior, where NUTS is the wrong tool. Check
`res.info["weight_captured"]` and `res.info["ess_importance"]`:

- `weight_captured` just below 0.95 with a large `ess_importance`: the posterior is broad and
  the kept draws miss a little of its tail. Raise `n_prior` moderately, or, with a prior cut,
  *lower* it. On one system, 50 million draws with a period cut triggered the fallback and 25
  million did not, probably because with a narrower prior more than `top_k` draws carry
  significant weight.
- small `ess_importance`: the posterior is genuinely narrow and NUTS is appropriate; give it
  more warm-up.

## Measured RVs do not lie on the true curve in a plot

Stale state. The RVs and joint fit were made for one system or schedule and the true curve for
another. In a notebook, after changing the system or rerunning the design, rerun the cells that
simulate the RVs and run `fit_joint`, then the plots. "Run All" avoids it.

## The posterior does not contain the truth

Before suspecting the code:

- **Angles.** Compare in the fit's convention. For simulated data use
  `simulate.conventional_elements`; for epochalypse use `epochalypse.truth_summary`.
- **Mirror.** For an astrometric fit, \(\omega\) and \(\Omega\) are only determined up to 180°
  in both.
- **Period cut.** `period_min` removes shorter periods by assumption.
- **Primary mass.** The companion mass scales with roughly the 2/3 power of `m1`.
- **Eccentricity.** With partial orbital coverage the eccentricity is weakly constrained and
  follows the prior; a truth in the tail is not an error.

## P(pinned) is tiny for every schedule

Look at `sd.ceiling()`. If the ceiling is also low, the campaign cannot pin the orbit to your
tolerance: lengthen the window (the most effective change in tests), then consider more or
better RVs. If only the eccentricity is hard, loosen `tol["e"]`.

## The search is slow

Thin the candidates (`every=2`), reduce `n_comp` and `n_mc` while exploring, and lower `n_pair`.
See [Run time](guide/performance.md).

## The machine becomes unresponsive during a fit

JAX uses every core. Run one fit at a time, under `nice -n 19`, and keep `top_k` at 400 000 or
below.

## harv warns about float64

> harv enabled JAX's float64 mode ...

Harmless. Set `JAX_ENABLE_X64=1` in the environment to silence it. Note that this switches every
JAX array in the process to 64 bits.

## `ImportError` mentioning an extra

`rsvps.simulate`, `rsvps.plotting` and `rsvps.epochalypse` need optional packages. The message
names the extra to install, for example `pip install -e ".[sim]"`.

## "epochalypse catalog not found"

Point RSVPs at the catalog with `rsvps.epochalypse.set_root(path)` or the environment variable
`RSVPS_EPOCHALYPSE_DIR`. See [Epochalypse add-on](guide/epochalypse.md#setup).

## A parquet file cannot be read

The epochalypse files were read with pyarrow 26; pyarrow 19 failed on them. Upgrade pyarrow.
