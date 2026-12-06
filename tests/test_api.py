import subprocess
import sys

import pytest

import rsvps


def test_version():
    assert rsvps.__version__.count(".") == 2


def test_lazy_exports_resolve():
    for name in rsvps.__all__:
        if name in ("epochalypse", "simulate"):      # optional extras, imported lazily inside
            continue
        assert getattr(rsvps, name) is not None, name


def test_unknown_attribute():
    with pytest.raises(AttributeError, match="no_such_thing"):
        getattr(rsvps, "no_such_thing")


def test_import_does_not_load_jax():
    """`import rsvps` and the numpy-only modules must not pull in JAX."""
    code = ("import sys, rsvps; from rsvps import design, observability, data; "
            "rsvps.load_example(); print('jax' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
