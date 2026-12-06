# RSVPs

**R**adial-velocity **S**cheduling **V**ia **P**osterior**s**: plan radial-velocity (RV) follow-up of
orbits found in Gaia epoch astrometry.

## The problem

Gaia DR4 publishes, for each star, the individual position measurements taken over 5.5 years
(the *epoch astrometry*). A star with an unseen companion wobbles, and the wobble can be fitted
with an orbit. When the orbit is shorter than the baseline this works well. When it is longer,
Gaia sees only part of it, and many different orbits fit: short and nearly circular, long and
eccentric, light companion, heavy companion.

Radial velocities break the tie. But RV time on a precise spectrograph is scarce, the orbit
takes years, and the dates matter: ten RVs bunched in one season can leave the period nearly as
uncertain as before, while ten well-placed ones can settle it.

## What RSVPs does

```text
Gaia epoch astrometry ──> fit ──> RV curve of every posterior draw ──┐
                           │                                         v
                           │      observable dates ──> SolutionDesign: score and choose dates
                           │        from your site                   │
                           v                                         v
                       fit_joint <──────────────────────────────── observe
```

1. **[`rsvps.fit`](guide/astrometric-fit.md)** fits one dark companion to the epoch astrometry
   and returns posterior draws of the orbit.
2. Each draw predicts a **[stellar RV curve](guide/rv-curves.md)**. The spread of those curves
   is what the RVs have to resolve.
3. **[`rsvps.SolutionDesign`](guide/design.md)** scores any set of dates by the answer to one
   question: after RVs on these dates, how much of the posterior will lie close to the true
   orbit? It then searches for the best dates among those on which the target is
   **[observable](guide/observability.md)** from your site.
4. **[`rsvps.fit_joint`](guide/joint-fit.md)** fits astrometry and RVs together once the RVs are
   in, including the cases where the RVs leave several separate solutions.

Two optional parts supply test data with known answers: a
**[simulator](guide/simulation.md)** and a reader for the
**[epochalypse catalog](guide/epochalypse.md)**.

## Where to start

- [Installation](installation.md)
- [Quickstart](quickstart.md): the whole pipeline on a bundled system, with expected output.
- [Concepts](concepts.md): the ideas behind the numbers the package prints (the mirror orbit,
  P(pinned), bits, the ceiling). Read this before trusting a schedule.
- [Validation and limits](validation.md): what has been tested and what has not.

## Assumptions

RSVPs assumes **one companion** that is **dark** (it contributes no light, so the photocentre
Gaia tracks is the star), a **known primary mass** with an uncertainty you supply, and RVs with
**one zero point and one uncertainty**. Stellar jitter, several instruments and second
companions are not modelled.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
concepts
```

```{toctree}
:hidden:
:caption: User guide

guide/data
guide/astrometric-fit
guide/rv-curves
guide/observability
guide/design
guide/joint-fit
guide/plotting
guide/simulation
guide/epochalypse
guide/performance
```

```{toctree}
:hidden:
:caption: Reference

conventions
method
validation
troubleshooting
api/index
changelog
```
