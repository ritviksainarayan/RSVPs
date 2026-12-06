import numpy as np
import pytest

from rsvps import orbits
from rsvps.constants import DAYS_PER_YEAR, MJUP_MSUN


def fake_elements(n=50, seed=0):
    rng = np.random.default_rng(seed)
    return dict(P_day=rng.uniform(300, 4000, n), e=rng.uniform(0, 0.9, n),
                tperi=rng.uniform(-500, 500, n), omega=rng.uniform(0, 2 * np.pi, n),
                Omega=rng.uniform(0, 2 * np.pi, n), cos_i=rng.uniform(-1, 1, n),
                a0_mas=rng.uniform(0.05, 1.0, n) * rng.choice([-1, 1], n),
                plx=rng.uniform(2, 20, n), pmra=rng.normal(0, 10, n), pmdec=rng.normal(0, 10, n))


def test_companion_mass_solves_the_mass_function():
    el = fake_elements()
    m1 = 0.8
    m2 = orbits.companion_mass(el, m1)
    lhs = m2 ** 3 / (m1 + m2) ** 2
    rhs = (np.abs(el["a0_mas"]) / el["plx"]) ** 3 / (el["P_day"] / DAYS_PER_YEAR) ** 2
    assert np.allclose(lhs, rhs, rtol=1e-10)


def test_param_table_layout():
    el = fake_elements()
    one = orbits.param_table(el, m1=1.0, m1_err=0.0, mirror=False)
    two = orbits.param_table(el, m1=1.0, m1_err=0.0, mirror=True)
    n = len(one)
    assert len(two) == 2 * n and not two["mirror"][:n].any() and two["mirror"][n:].all()
    # mirrors differ only in omega and Omega, by 180 deg
    for c in ("P_day", "e", "inc_deg", "m2_mjup", "K_ms", "a0_mas"):
        assert np.array_equal(two[c][:n].to_numpy(), two[c][n:].to_numpy())
    assert np.allclose((two["omega_deg"][n:].to_numpy() - two["omega_deg"][:n].to_numpy()) % 360, 180)
    assert (one["a0_mas"] > 0).all() and (one["K_ms"] > 0).all()
    assert np.allclose(one["m2_mjup"] * MJUP_MSUN, orbits.companion_mass(el, 1.0))
    assert (one["m1_msun"] == 1.0).all()


def test_m1_err_spreads_the_mass():
    el = fake_elements(2000)
    exact = orbits.param_table(el, m1=1.0, m1_err=0.0, mirror=False)
    spread = orbits.param_table(el, m1=1.0, m1_err=0.1, mirror=False)
    assert np.array_equal(exact["P_day"], spread["P_day"]) and np.array_equal(exact["K_ms"], spread["K_ms"])
    ratio = spread["m2_mjup"] / exact["m2_mjup"]
    assert 0.04 < ratio.std() < 0.09          # ~ (2/3) * 10%


def test_kepler_rv_basic():
    t = np.linspace(0, 1000, 500)

    def one(t, **k):
        return orbits.kepler_rv(*(np.array([k[x]]) for x in ("lnP", "e", "M0", "w", "lnK")), t)[0]

    circ = one(t, lnP=np.log(250.0), e=0.0, M0=0.3, w=0.0, lnK=np.log(10.0))
    assert np.allclose(circ, 10 * np.cos(0.3 + 2 * np.pi * t / 250.0), atol=1e-9)
    kw = dict(lnP=np.log(250.0), e=0.8, M0=0.0, w=1.0, lnK=np.log(10.0))
    ecc = one(np.linspace(0, 250, 20001), **kw)
    assert np.isclose(ecc.max() - ecc.min(), 20.0, rtol=1e-3)       # peak-to-peak = 2K
    assert np.allclose(one(t, **kw), one(t + 250.0, **kw), atol=1e-8)   # periodic


def test_predict_rv_matches_numpy_solver():
    pytest.importorskip("harv")
    el = fake_elements(40, seed=3)
    t_mjd = np.linspace(57000, 62000, 200)
    ref = 57936.375
    rv = orbits.predict_rv(el, t_mjd, ref, mirror=True)
    n = len(el["P_day"])
    assert rv.shape == (2 * n, 200) and np.array_equal(rv[n:], -rv[:n])
    K = orbits.rv_semiamp(el)
    flip = np.where(K < 0, np.pi, 0.0)
    M0 = 2 * np.pi * (t_mjd[0] - ref - el["tperi"]) / el["P_day"]
    ref_rv = orbits.kepler_rv(np.log(el["P_day"]), el["e"], M0, el["omega"] + flip,
                              np.log(np.abs(K)), t_mjd - t_mjd[0])
    assert np.abs(rv[:n] - ref_rv).max() < 1e-5 * np.abs(K).max()
