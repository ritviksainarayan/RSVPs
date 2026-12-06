# API reference

The top-level namespace gathers the names most scripts need. They are loaded on first use, so
`import rsvps` is fast and the numpy-only parts (design, observability, data) work without
importing JAX.

| Name | Defined in | What it is |
|---|---|---|
| `fit`, `fit_joint`, `Fit` | [`rsvps.fitting`](fitting.md) | the two fits and their result |
| `Q`, `dist` | [`rsvps.fitting`](fitting.md) | `unxt.Q` and `numpyro.distributions`, for custom priors |
| `elements`, `predict_rv`, `param_table`, `companion_mass`, `rv_semiamp`, `kepler_rv` | [`rsvps.orbits`](orbits.md) | draws to physical quantities |
| `SolutionDesign`, `even_epochs`, `DEFAULT_TOL` | [`rsvps.design`](design.md) | choosing dates |
| `candidate_dates`, `observable_from_site`, `SITES` | [`rsvps.observability`](observability.md) | observable dates |
| `load_dr4_transits`, `five_parameter_fit`, `check_transits`, `TRANSIT_COLUMNS` | [`rsvps.data`](data.md) | input data |
| `load_example` | [`rsvps.datasets`](datasets.md) | the bundled system |
| `DR4_REF_EPOCH_MJD` | [`rsvps.constants`](constants.md) | J2017.5 as MJD |
| `__version__` | | package version |

Submodules are attributes too: `rsvps.plotting`, `rsvps.simulate`, `rsvps.epochalypse`, and so on.

```{toctree}
:maxdepth: 1

data
fitting
orbits
design
observability
plotting
simulate
epochalypse
datasets
constants
```
