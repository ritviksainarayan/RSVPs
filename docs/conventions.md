# Conventions and units

## Time

| Quantity | Convention |
|---|---|
| epochs of the astrometry | MJD, TCB |
| reference epoch | J2017.5 = MJD 57936.375 (`rsvps.DR4_REF_EPOCH_MJD`) |
| RV times | MJD. The difference between TCB and UTC (about a minute) is negligible for orbits of years. |
| date grid `t` | MJD; schedules are lists of indices into it |
| periods | days in tables (`P_day`); years only in plots and in the simulator's inputs |

A joint fit moves its internal reference epoch (`Fit.ref_epoch_mjd`). `tperi_mjd` in the
parameter table is always an absolute MJD, so you rarely need to care.

## Astrometry

| Quantity | Unit | Convention |
|---|---|---|
| along-scan position | mas | relative to the reference position at the reference epoch |
| scan angle | deg | 0 = north, 90 = east |
| parallax | mas | |
| proper motion | mas/yr | `pmra` includes the cos(dec) factor |

## Orbit

The elements describe the orbit of the **star** (the photocentre) about the barycentre.

| Element | Column | Convention |
|---|---|---|
| inclination \(i\) | `inc_deg` | 0° = face-on, counter-clockwise on the sky; 90° = edge-on; above 90° = clockwise |
| ascending node \(\Omega\) | `Omega_deg` | position angle, north through east, of the node where the star moves **away** from us |
| argument of periastron \(\omega\) | `omega_deg` | from that node to the star's periastron, along the motion |
| time of periastron | `tperi_mjd` | MJD |
| size of the star's orbit | `a0_mas` | angular semi-major axis, positive |
| relative orbit | `a_au` | semi-major axis of the companion relative to the star |

`rsvps.plotting.plot_orbit_angles` draws these.

harv returns `a0` with a sign; a negative value is the same orbit as its absolute value with
\(\omega + 180°\). `param_table` folds that into `omega_deg` and reports `a0_mas` positive. The
raw arrays from `Fit.elements()` keep harv's sign.

## Radial velocity

- m/s, positive = receding.
- Predicted curves are about the barycentre: no systemic velocity.
- Measured RVs may have any constant offset; it is always fitted or marginalised.
- `K_ms` is the semi-amplitude of the star, positive.
- The RV curve is \(v(t) = K\,[\cos(\omega + f(t)) + e\cos\omega]\), with \(f\) the true anomaly.

## The mirror

\((\omega, \Omega) \rightarrow (\omega + 180°, \Omega + 180°)\) leaves the sky motion unchanged
and flips the sign of the RV. Astrometric fits carry both; joint fits carry the one the RVs
chose. See [Concepts](concepts.md#the-mirror-orbit).

## Masses

| Quantity | Unit |
|---|---|
| primary mass `m1`, `m1_msun` | solar masses |
| companion mass `m2_mjup` | Jupiter masses (1 M_J = 9.547919e-4 M_sun) |

## Tolerance

`tol = dict(P_day=..., e=..., m2_mjup=...)`: fractional for period and mass (strictly, a
tolerance on the natural logarithm), absolute for eccentricity.

## Other packages

| Source | Differs how | Use |
|---|---|---|
| astromet (`rsvps.simulate` inputs) | its `inc`, `Omega`, `omega` are not the ones above; inclination is `180 - inc` | `simulate.conventional_elements` |
| epochalypse catalog | JD, radians, sky track rotated by 180°; \(\Omega\) = `Omega` − 180° | `epochalypse.truth_summary` |
