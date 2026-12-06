"""Shared fixtures. Fast tests use a synthetic posterior, so they need no fit."""
import numpy as np
import pandas as pd
import pytest


def fake_params(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A plausible astrometric posterior with mirrors: a period-eccentricity
    ridge around P = 7 yr, as a table with the columns SolutionDesign uses."""
    rng = np.random.default_rng(seed)
    lnP = np.log(2600.0) + 0.35 * rng.standard_normal(n)
    e = np.clip(0.3 + 0.4 * (lnP - np.log(2600.0)) + 0.1 * rng.standard_normal(n), 0.01, 0.9)
    P = np.exp(lnP)
    half = pd.DataFrame(dict(
        P_day=P, e=e,
        tperi_mjd=58100.0 + 40.0 * rng.standard_normal(n) + 0.3 * (P - 2600.0),
        omega_deg=(90.0 + 15.0 * rng.standard_normal(n)) % 360,
        K_ms=150.0 * np.exp(0.2 * rng.standard_normal(n)) * (P / 2600.0) ** (-1 / 3),
        m2_mjup=10.0 * np.exp(0.25 * rng.standard_normal(n)),
        mirror=False))
    mir = half.assign(omega_deg=(half["omega_deg"] + 180) % 360, mirror=True)
    return pd.concat([half, mir], ignore_index=True)


@pytest.fixture(scope="session")
def params():
    return fake_params()


@pytest.fixture(scope="session")
def grid():
    """Date grid and candidate indices: every 16 d over 4 years."""
    t = np.arange(61380.0, 61380.0 + 4 * 365.25, 16.0)
    return t, np.arange(len(t))
