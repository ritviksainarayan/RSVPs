# Changelog

## 0.1.0 (unreleased)

First packaged version, collected from the `gaia_hack` research scripts.

- `rsvps.fit`: one dark companion fitted to Gaia epoch astrometry with harv
  (importance sampling from the prior, NUTS as fallback).
- `rsvps.fit_joint`: astrometry and RVs together; reweighting, NUTS, and
  importance sampling with the NUTS chains as proposal for multi-modal
  posteriors.
- `rsvps.SolutionDesign`: tolerance-aware, non-saturating choice of RV dates.
- `rsvps.observability`: candidate dates from a site, with a small table of
  observatories.
- `rsvps.plotting`: RV curve families, posterior comparisons, schedules, and
  the orbital-angle figure.
- `rsvps.simulate` (extra `sim`): simulated DR4 epoch astrometry with astromet
  and GOST.
- `rsvps.epochalypse` (extra `epochalypse`): reader for the epochalypse
  catalog, with true orbits and RVs.
- A bundled simulated system (`rsvps.load_example`).

Changes from the scripts:

- `Fit` knows whether it is astrometric or joint, and its methods
  `param_table` and `predict_rv` choose `mirror` accordingly.
- Relative paths are resolved against the working directory, not the package.
- `period_min` and `period_max` accept plain numbers in days.
- `fit_joint` takes `sigma_vsys_kms` (a number) instead of a unxt quantity.
- `fit_joint` skips its importance correction, with a warning, when the prior
  is not flat in the sampled parameters (the correction assumes it is).
- `SolutionDesign.Q` is now `SolutionDesign.quantities`.
