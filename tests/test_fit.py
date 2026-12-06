"""End-to-end tests on the bundled system. They run real fits with reduced
settings: about a minute in total."""
import numpy as np
import pytest

import rsvps

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def res():
    tab, _ = rsvps.load_example()
    return rsvps.fit(tab, n_draws=1000, n_prior=3_000_000, top_k=100_000, min_ess=50,
                    seed=0, verbose=False, period_min=365.25)


def test_astrometric_fit(res):
    _, truth = rsvps.load_example()
    assert res.kind == "astrometry" and res.n_draws == 1000
    assert res.info["sampler"] == "importance" and res.info["ess"] >= 50
    assert res.info["n_transits"] == 90 and res.info["chi2_single_star"] > 300
    pt = res.param_table(m1=1.0)
    assert len(pt) == 2000 and pt["mirror"].sum() == 1000          # mirrors by default
    one = res.param_table(m1=1.0, mirror=False)
    assert (one["P_day"] >= 365.25).all()                           # the period cut held
    lo, hi = np.percentile(one["plx"], [0.5, 99.5])
    assert lo < truth["plx"] < hi
    lo, hi = np.percentile(one["P_day"], [1, 99])
    assert lo < truth["P_day"] < hi
    s = res.summary(m1=1.0)
    assert list(s.index) == ["P_day", "e", "m2_mjup", "inc_deg", "plx", "K_ms"]
    assert "Fit(kind='astrometry'" in repr(res)


def test_predict_rv(res):
    t = np.linspace(58000, 62000, 50)
    rv = res.predict_rv(t)
    assert rv.shape == (2000, 50) and np.array_equal(rv[1000:], -rv[:1000])
    assert res.predict_rv(t, mirror=False).shape == (1000, 50)


def test_design_from_fit(res):
    _, truth = rsvps.load_example()
    t = np.arange(61380.0, 61380.0 + 3 * 365.25, 30.0)
    cand = rsvps.candidate_dates(t, truth["ra"], truth["dec"], "kitt_peak")
    sd = rsvps.SolutionDesign.from_fit(res, t, cand, m1=1.0, sigma=5.0, n_comp=300, n_mc=60, n_neigh=32)
    assert sd.ceiling()[1] > sd.prior_prob


def test_joint_fit_reweighted(res):
    """A few imprecise RVs: the astrometric draws are reweighted; the mirror is chosen."""
    truth_curve = res.predict_rv(np.array([61400.0, 61700.0, 62000.0, 62300.0]), mirror=False)[0]
    joint = rsvps.fit_joint(res, [61400.0, 61700.0, 62000.0, 62300.0], truth_curve + 500.0, 40.0,
                           n_draws=500, verbose=False)
    assert joint.kind == "joint" and joint.info["sampler"] == "reweighted" and joint.info["converged"]
    assert len(joint.param_table(m1=1.0)) == 500                    # no mirrors by default
    assert joint.predict_rv(np.array([61400.0, 62300.0])).shape == (500, 2)
    with pytest.raises(ValueError, match="astrometric fit"):
        rsvps.fit_joint(joint, [61400.0, 61700.0], [0.0, 1.0], 5.0)


def test_input_checks(res):
    with pytest.raises(ValueError, match="same length"):
        rsvps.fit_joint(res, [61400.0, 61700.0], [0.0], 5.0)
