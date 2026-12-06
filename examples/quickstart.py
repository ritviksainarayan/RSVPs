"""RSVPs end to end on the system bundled with the package.

    python quickstart.py            # full settings: roughly 10 minutes on a laptop
    python quickstart.py --quick    # reduced settings: about two minutes, rougher numbers

Steps: fit the epoch astrometry, choose RV dates, simulate the RVs from the
true orbit, fit astrometry and RVs together, compare with the truth.
"""
import argparse

import numpy as np
from astropy.time import Time

import rsvps

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="reduced settings")
parser.add_argument("--site", default="kitt_peak", help=f"one of {sorted(rsvps.SITES)}")
parser.add_argument("--n-epochs", type=int, default=None, help="RVs to schedule (default 10; 6 with --quick)")
parser.add_argument("--sigma", type=float, default=5.0, help="RV uncertainty [m/s]")
parser.add_argument("--window-yr", type=float, default=5.0, help="length of the RV campaign")
args = parser.parse_args()
n_epochs = args.n_epochs or (6 if args.quick else 10)

# 0. data: a transit table (one row per Gaia field-of-view transit) and the truth
tab, truth = rsvps.load_example()
M1 = truth["m1_msun"]
print(f"{len(tab)} transits; true orbit: P = {truth['P_day']:.0f} d, e = {truth['e']}, "
      f"m2 = {truth['m2_mjup']} MJup")

# 1. astrometric fit. The period cut assumes the orbit is longer than 2.5 yr.
# (--quick accepts a smaller effective sample size, so that the fit does not fall back to NUTS)
fit_kw = (dict(n_draws=2000, n_prior=5_000_000, min_ess=100) if args.quick
          else dict(n_draws=4000, n_prior=25_000_000))
res = rsvps.fit(tab, seed=0, period_min=2.5 * 365.25, **fit_kw)
print(res.summary(m1=M1).round(3), "\n")

# 2. candidate dates: a grid over the campaign, kept where the target is observable
t_start = Time("2027-01-01").mjd
t = np.arange(t_start, t_start + args.window_yr * 365.25, 8.0)
cand = rsvps.candidate_dates(t, truth["ra"], truth["dec"], args.site, every=2 if args.quick else 1)
print(f"{len(cand)} candidate dates from {args.site}")

# 3. design: which dates pin the orbit down best?
design_kw = dict(n_comp=600, n_mc=120) if args.quick else {}
sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=M1, sigma=args.sigma, **design_kw)
chosen, _ = sd.choose(n_epochs, n_pair=15 if args.quick else 30)
even = rsvps.even_epochs(cand, n_epochs)
print(f"astrometry alone: P(pinned) = {sd.prior_prob:.3f}")
for name, ix in (("designed", chosen), ("even", even)):
    bits, prob = sd.score(ix)
    print(f"{name:9s} {bits:5.2f} bits, P(pinned) = {prob:.2f}  "
          f"{[Time(t[i], format='mjd').iso[:10] for i in ix]}")
bits, prob = sd.ceiling()
print(f"ceiling   {bits:5.2f} bits, P(pinned) = {prob:.2f}  (an RV on all {len(cand)} candidate dates)\n")

# 4. "observe": true RVs on the designed dates, with noise and an arbitrary zero point
rng = np.random.default_rng(1)
rv_obs = rsvps.datasets.example_true_rv(t[chosen]) + args.sigma * rng.standard_normal(n_epochs) + 1234.0

# 5. joint fit of astrometry and RVs
joint = rsvps.fit_joint(res, t[chosen], rv_obs, args.sigma, seed=0,
                       n_draws=2000 if args.quick else 4000)
print(joint, "converged:", joint.info["converged"])
out = joint.summary(m1=M1)
out["truth"] = [truth["P_day"], truth["e"], truth["m2_mjup"], truth["inc_deg_fit"], truth["plx"], np.nan]
print(out.round(3))
