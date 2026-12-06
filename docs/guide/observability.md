# Observability

RV dates are chosen from a regular grid of dates. Only those on which the target can actually be
observed are candidates.

## Candidate dates

```python
import numpy as np
from astropy.time import Time
import rsvps

t_start = Time("2027-01-01").mjd
t = np.arange(t_start, t_start + 5 * 365.25, 8.0)       # one date every 8 days for 5 years

cand = rsvps.candidate_dates(t, ra, dec, "paranal")
```

`cand` holds indices into `t`. Dates are referred to by index everywhere in the design:
`t[cand]` are the candidate dates and `t[chosen]` the chosen ones.

A date qualifies if, during that UTC day, the target is above `min_alt` (default 30°, airmass 2)
while the Sun is below `max_sun_alt` (default −18°, astronomical night) for at least `min_hours`
(default 1 h):

```python
cand = rsvps.candidate_dates(t, ra, dec, "la_silla", min_alt=40.0, max_sun_alt=-12.0, min_hours=2.0)
```

Other arguments:

- `site`: a name from `rsvps.SITES` or a `(latitude, longitude)` pair in degrees, longitude
  positive east.
- `t_start`, `t_end`: restrict candidates to a window when the grid extends beyond the campaign
  (for example when the same grid is used to plot the curves back through the Gaia epochs).
- `every`: keep every n-th observable date. The search time scales with the number of
  candidates; thinning costs little while the spacing stays much shorter than the period.

If no date qualifies, `candidate_dates` raises an error naming the declination and the site's
latitude. The usual cause is a southern target with a northern site, or the reverse.

## Sites

```python
>>> rsvps.SITES
{'paranal': (-24.627, -70.404), 'la_silla': (-29.257, -70.738), 'las_campanas': (-29.015, -70.692),
 'kitt_peak': (31.958, -111.6), 'mauna_kea': (19.826, -155.474), 'la_palma': (28.757, -17.885)}
```

Coordinates are rounded to planning accuracy. For any other observatory pass `(lat, lon)`.

## Hours per night

`rsvps.observable_from_site(..., return_hours=True)` returns the mask and the number of hours
each date meets the conditions:

```python
ok, hours = rsvps.observable_from_site(t, ra, dec, -24.627, -70.404, return_hours=True)
```

## Accuracy

Altitudes come from spherical trigonometry without refraction and with UT1 = UTC. That is good
to a small fraction of a degree, which is ample for deciding which weeks a target is up. It is
not a replacement for your observatory's scheduling tools on the night.

The Moon, weather, instrument availability and time allocation are not considered. If you know
dates that are impossible, remove their indices from `cand` before building the design.

## Sun-elongation cut

`rsvps.observability.observable(t, ra, dec, min_elong=60)` is a site-independent alternative:
true where the target is at least `min_elong` degrees from the Sun.
