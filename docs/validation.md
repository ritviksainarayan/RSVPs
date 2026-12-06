# Validation and limits

What has been checked, on what, and what has not. The evidence so far is thin: a handful of
simulated systems, one true orbit and one noise realisation each. Treat the conclusions as
indications.

## Test system A: a long, very eccentric orbit

From the epochalypse catalog: P = 2589 d, e = 0.855, a 14.4 M_J companion around a 0.585 M_sun
star, parallax 2.92 mas, 83 transits. The period exceeds the DR4 baseline. Campaign: 10 RVs at
5 m/s within three years from Paranal (104 candidate dates).

### Does the score rank schedules as real fits do?

For three schedules, RVs were simulated from the true orbit and the full joint fit was run.
"True mode" is the share of the posterior with P < 10 yr; the rest lies in a long-period alias
at 13 to 40 yr.

| Schedule | Predicted bits | Predicted P(pinned) | Fit: P 16–84% [d] | Fit: m2 16–84% [M_J] | Fit: true mode |
|---|---|---|---|---|---|
| sample-based information gain | 5.20 | 0.23 | 2634–6360 | 11.5–51.7 | 0.82 |
| evenly spaced | 5.78 | 0.31 | 2447–2981 | 11.8–18.6 | 0.94 |
| `SolutionDesign.choose` | 5.87 | 0.31 | 2556–2959 | 11.8–18.2 | 0.95 |
| random (median of 40) | 5.14 | 0.24 | not fitted | | |
| all 104 candidate dates | 6.58 | 0.43 | not fitted | | |

The score orders the three fitted schedules as the fits do. The schedule from the sample-based
criterion, which bunched its dates late in the window, scored like a random one and left about
18% of the posterior in the alias. The designed and even schedules removed most of the alias and
narrowed the mass interval about sixfold. The gain of the design over even spacing was small.

### Is P(pinned) calibrated?

No. For this system's true orbit only 1 to 3% of the real joint posterior fell inside the
default tolerance, against a predicted average of 0.31. The eccentricity is the reason: the true
value, 0.855, lies in the tail of what the astrometry allows, and the joint posterior stayed
broad in eccentricity (0.51 to 0.91) while period and mass were well determined.

### Baseline, number of RVs and precision

Predicted P(pinned) for evenly spaced schedules on system A. These are model predictions only,
not checked against full fits.

| RV error | RVs | 3 yr | 5 yr | 8 yr |
|---|---|---|---|---|
| 5 m/s | 6 | 0.19 | 0.40 | 0.52 |
| | 10 | 0.32 | 0.56 | 0.80 |
| | 20 | 0.35 | 0.63 | 0.87 |
| 20 m/s | 6 | 0.11 | 0.23 | 0.32 |
| | 10 | 0.19 | 0.34 | 0.56 |
| | 20 | 0.23 | 0.43 | 0.67 |
| ceiling, 5 m/s | | 0.43 | 0.74 | 0.95 |
| ceiling, 20 m/s | | 0.30 | 0.59 | 0.88 |

The baseline dominates: 10 RVs at 20 m/s over eight years are predicted to do better than 20
RVs at 5 m/s over three.

### How good is the quick posterior?

For the RVs of the first schedule above, `SolutionDesign.posterior` gave P = 2126–4036 d and
e = 0.35–0.68 (16–84%), against 2634–6360 d and 0.39–0.78 from the full fit, with 78% against
82% in the true mode. It reproduces the ridge and the alias, is biased low in eccentricity by
0.1 to 0.15, and partly fills the gap between the two modes.

## Test system B: a long, mildly eccentric orbit

From the epochalypse catalog: P = 2864 d (7.84 yr), e = 0.158, a 7.7 M_J companion around a
0.80 M_sun star, 84 transits. Campaign: 10 RVs over five years from Paranal, with a period prior
cut at 2.5 yr.

The design predicted little difference between designed and even dates (5.57 against 5.39 bits;
P(pinned) 0.20 against 0.19). Full joint fits agreed: the two posteriors were nearly identical
(P = 2944 d with a 16–84% range of 2889–3006 for the designed dates, 2940 d and 2882–3003 for
the even ones), and both put about 96% of the posterior inside the default tolerance.

So here the predicted P(pinned) of 0.2 was far too *pessimistic*, where on system A it was far
too optimistic. In both cases the ranking was right.

## The joint sampler

- On system A, NUTS alone gave \(\hat R\) of about 1.2 to 2 and did not converge with longer
  runs. The chain-importance stage reached effective sample sizes from about 200 to 15 000
  depending on the schedule.
- With three RVs, where direct reweighting of the astrometric draws is accurate, the
  chain-importance result agreed with it.

## The code

- The packaged modules reproduce the research scripts they came from exactly on a saved fit:
  identical RV curves, parameter tables, design scores and chosen dates.
- The test suite (`pytest`) covers the data reduction, the single-star fit, the mass function,
  the Keplerian solver against harv's, observability, the monotonic behaviour of the score
  (more dates, better precision and looser tolerance all score higher), the search and its
  constraints, and small end-to-end fits on the bundled system.

## Limits

**Of the evidence**

- Few systems, one truth and one noise realisation each. The agreement in ranking should be
  tested on many systems and on truths drawn from the posterior.
- The campaign-level table above has not been checked against full fits.
- The sequential use of the design (RVs already in hand) has not been tested.
- The reader for real DR4 CCD-level files has been run on simulated files only.

**Of the design model**

- It is linear around each draw. It degrades along strongly curved ridges and near \(e \to 1\).
- The local covariance is estimated from neighbouring draws and depends on `n_neigh` and `h`.
- Inclination and primary mass are held fixed within a component when converting to companion
  mass.
- P(pinned) is an average over possible truths and is not calibrated for one star.

**Of the physical model**

- One companion. A second one is not modelled.
- The companion is dark. A luminous companion breaks the tie between astrometry and RV.
- One RV zero point and one RV uncertainty. Stellar jitter and several instruments are not
  modelled; if they matter, inflate `sigma`.
- White Gaussian astrometric noise per transit, as given in the table.
