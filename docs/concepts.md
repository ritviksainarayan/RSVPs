# Concepts

This page explains the ideas behind the numbers RSVPs prints. The equations are in
[Method](method.md).

## Posterior draws

`rsvps.fit` does not return one best orbit. It returns a few thousand **posterior draws**: orbits
sampled in proportion to how well they explain the astrometry. Every question is answered by
looking at the whole set. "What is the period?" becomes the histogram of the periods of the
draws. A wide histogram means the data do not say.

## The mirror orbit

Astrometry sees the orbit projected on the sky. It cannot tell which half of the orbit is nearer
to us. For every orbit there is a second one, with the argument of periastron \(\omega\) and the
node \(\Omega\) both turned by 180°, that traces exactly the same path on the sky. The only
observable difference is the radial velocity, which has the **opposite sign**.

So an astrometric fit really describes two families of RV curves, and RSVPs carries both:

- for an **astrometric fit**, `predict_rv` and `param_table` return every draw twice (the draw
  and its mirror, `mirror=True`), so 4000 draws give 8000 RV curves;
- for a **joint fit**, the RVs have already chosen the sign of each draw, and the mirrors must
  not be added back (`mirror=False`).

The methods of [`Fit`](api/fitting.md) pick the right setting by themselves. You only need the
flag when you call the functions in `rsvps.orbits` directly.

## The dark-companion tie

The astrometric model is in angular units: it measures the size of the star's wobble in
milliarcseconds. With the parallax that becomes a size in AU, and with the period and
inclination a velocity. If the companion is **dark**, the wobble Gaia sees is the star's own, and
the RV semi-amplitude follows from the astrometric orbit with no extra parameter:

\[
K \;=\; \frac{2\pi\, a_\star \sin i}{P\,\sqrt{1-e^2}},\qquad a_\star = \frac{a_0}{\varpi}.
\]

This tie is why a few RVs are so informative: they are compared with a curve whose amplitude,
shape and phase the astrometry has already constrained, not with a free Keplerian. A companion
that contributes light makes the photocentre move less than the star, so the tie would
underestimate \(K\); RSVPs does not model that case.

## Companion mass needs the star's mass

The model contains no masses. The companion mass is computed afterwards from the orbit size, the
period and an assumed primary mass. You pass the primary mass and its uncertainty
(`m1`, `m1_err`); each draw gets its own primary mass from that distribution, so the spread of
the companion mass includes it.

## Why the obvious design criterion fails

The textbook way to choose observations is to maximise the *expected information gain*: simulate
data from one draw, ask how well the data single it out among all draws, and average. With RVs
at a few m/s and semi-amplitudes of hundreds of m/s, this breaks. Any two or three dates tell all
the draws apart, so every schedule gets the maximum score, \(\log_2\) of the number of draws, and
the search has nothing to distinguish them by.

The reason is that the draws are sparse compared with what the RVs can resolve. The orbits that
survive the RVs form a thin ridge, along which period, eccentricity, \(\omega\) and phase trade
off against each other. That ridge passes *between* the draws.

RSVPs keeps this criterion as `rsvps.design.mutual_information` for comparison only.

## Each draw stands for its neighbourhood

`SolutionDesign` lets every draw represent the orbits around it. For each draw it stores the RV
curve and how that curve changes when period, eccentricity, phase, \(\omega\) and amplitude
change slightly, together with how far the astrometry lets those parameters move nearby
(estimated from the draw's nearest neighbours). The family of RV curves is then a smooth
distribution instead of a list of points, and the posterior after any set of RVs can be written
down exactly within that approximation. Scoring one schedule takes about a tenth of a second.

## P(pinned)

The score answers: *after RVs on these dates, how much of the posterior lies close to the true
orbit?*

For one assumed true orbit:

1. simulate the RVs you would measure on the chosen dates, with noise;
2. combine them with the astrometry to get the new posterior;
3. take the fraction of that posterior inside a box around the truth. The box is the tolerance
   `tol`: by default the period within 10%, the eccentricity within 0.05 and the companion mass
   within 15%, all three at once.

The true orbit is not known in advance, so this is repeated for a few hundred plausible truths
drawn from the astrometric posterior and averaged. That average is **P(pinned)**. A value near 1
means the RVs leave essentially one solution; a low value means much of the posterior is still
elsewhere.

Three things to keep in mind:

- **It depends on the tolerance.** A tighter box gives a lower number. Choose the tolerance to
  match what you need to know.
- **It is an average over possible truths.** If your star's orbit is one the astrometry
  considers unlikely, the real outcome can be very different from the average.
- **It comes from an approximate model.** In tests it ranked schedules in the same order as full
  joint fits, but for the individual systems tested the fraction the real fit put in the box
  differed from the predicted average by large factors, in both directions. Use it to compare
  schedules and campaigns, not as a calibrated probability.
  See [Validation and limits](validation.md).

## Bits

`score` returns two numbers, `(bits, prob)`. `prob` is P(pinned). `bits` uses the same quantity
on a logarithmic scale: the average of \(\log_2\) of the fraction in the box, minus the same
average with no RVs. One bit means the probability of the right solution has doubled.

The search maximises bits, not P(pinned). The logarithm penalises schedules that *sometimes*
leave almost nothing near the truth, which an average probability tolerates. A schedule that
works well for most possible orbits and fails badly for a few scores lower in bits than one
that works acceptably for all.

## The ceiling

`SolutionDesign.ceiling()` is the score with an RV on **every** candidate date. No schedule
within this campaign window and at this RV precision can do better. Look at it first:

- if the ceiling is high and your schedule is close to it, the schedule is good;
- if the ceiling is low, no choice of dates will pin the orbit. Lengthen the campaign.

In the test cases so far the **time baseline mattered far more** than where the dates fall
within it, and more than the number of RVs or their precision
([numbers](validation.md#baseline-number-of-rvs-and-precision)).

## Even spacing is a strong baseline

On the systems tested, evenly spaced dates scored close to the designed ones, and a full joint
fit gave nearly the same posterior for both. The design earns its keep in three ways: it tells
you when a schedule is *bad* (dates bunched late in the window scored like random ones), it
handles seasons and other gaps in observability, and through the ceiling it tells you whether
the campaign can work at all.

## Several solutions after the RVs

Precise RVs can leave the posterior in separate pieces, for example a 7-year orbit with high
eccentricity and a 20 to 40-year orbit with lower eccentricity. Standard MCMC explores each
piece but cannot move between them, so it cannot say how probable each is. `rsvps.fit_joint`
detects this and reweights the pieces correctly
([Joint fit](guide/joint-fit.md)). Always check `info["converged"]`.
