# Installation

RSVPs needs **Python 3.12 or newer**.

## From a clone

```bash
git clone https://github.com/ritviksainarayan/RSVPs.git
cd RSVPs
pip install -e .
```

`-e` installs in editable mode: changes to the source take effect without reinstalling.

## Optional parts

| Extra | Adds | Needed for |
|---|---|---|
| `plot` | matplotlib | `rsvps.plotting` |
| `sim` | astromet, scanninglaw, requests | `rsvps.simulate` (simulated DR4 data) |
| `epochalypse` | pyarrow, jaxoplanet | `rsvps.epochalypse` (the catalog add-on) |
| `test` | pytest | running the tests |
| `docs` | mkdocs-material, mkdocstrings | building this site |
| `all` | `plot`, `sim` and `epochalypse` | |

```bash
pip install -e ".[plot]"
pip install -e ".[all,test,docs]"
```

## A fresh environment

```bash
conda create -n rsvps python=3.12
conda activate rsvps
pip install -e ".[all]"
```

## What gets installed

The core depends on numpy, scipy, pandas, astropy, and for the fits on
[harv](https://github.com/adrn/harv) with JAX, numpyro, equinox, unxt and arviz. harv does the
orbit sampling; RSVPs builds the planning on top of it.

No GPU is needed. JAX runs on the CPU and the fits take minutes
(see [Run time](guide/performance.md)).

## Check the installation

```bash
python -c "import rsvps; print(rsvps.__version__); print(len(rsvps.load_example()[0]), 'transits')"
```

should print the version and `90 transits`. To run the tests:

```bash
pip install -e ".[test,plot,sim]"
pytest -m "not slow"      # seconds
pytest                    # adds small real fits: about half a minute
```

## Notes

- **Float64.** harv needs JAX in 64-bit mode. RSVPs switches it on when the fitting code is first
  used, which affects every JAX array created afterwards in the same process. harv prints a
  warning about this unless you set `JAX_ENABLE_X64=1` in the environment yourself.
- **pyarrow.** The epochalypse files were read successfully with pyarrow 26; pyarrow 19 could
  not read them. The `epochalypse` extra therefore asks for 26 or newer.
- **Python versions.** Development and testing were on Python 3.12. The code compiles on 3.13
  and 3.14, but the full test suite has only been run on 3.12.
