import numpy as np
import pytest

from rsvps import design


@pytest.fixture(scope="module")
def sd(params, grid):
    t, cand = grid
    return design.SolutionDesign(params, t, cand, sigma=5.0, n_comp=300, n_mc=80, n_neigh=32)


def test_setup(sd):
    assert 0 < sd.prior_prob < 1 and 0 <= sd.sample_prior_prob < 1
    assert sd.score([]) == (0.0, sd.prior_prob)
    assert sd.t.min() < sd.t_mid < sd.t.max()


def test_more_data_scores_higher(sd, grid):
    _, cand = grid
    two = sd.score(design.even_epochs(cand, 2))
    six = sd.score(design.even_epochs(cand, 6))
    top = sd.ceiling()
    assert 0 < two[0] < six[0] < top[0]
    assert sd.prior_prob < two[1] < six[1] < top[1] <= 1


def test_better_precision_scores_higher(params, grid):
    t, cand = grid
    ev = design.even_epochs(cand, 6)
    kw = dict(n_comp=300, n_mc=80, n_neigh=32)
    precise = design.SolutionDesign(params, t, cand, sigma=2.0, **kw).score(ev)[1]
    coarse = design.SolutionDesign(params, t, cand, sigma=100.0, **kw).score(ev)[1]
    assert precise > coarse


def test_looser_tolerance_is_easier(params, grid):
    t, cand = grid
    ev = design.even_epochs(cand, 6)
    kw = dict(n_comp=300, n_mc=80, n_neigh=32)
    tight = design.SolutionDesign(params, t, cand, tol=dict(P_day=0.02, e=0.01, m2_mjup=0.03), **kw)
    loose = design.SolutionDesign(params, t, cand, tol=dict(P_day=0.3, e=0.2, m2_mjup=0.5), **kw)
    assert loose.prior_prob > tight.prior_prob and loose.score(ev)[1] > tight.score(ev)[1]


def test_choose(sd, grid):
    t, cand = grid
    chosen, hist = sd.choose(4, n_pair=8)
    assert len(chosen) == len(set(chosen)) == 4 and chosen == sorted(chosen)
    assert set(chosen) <= set(cand.tolist()) and len(hist) == 4
    assert hist[-1] == pytest.approx(sd.score(chosen))
    # the search is at least as good as even spacing, and never beats the ceiling
    assert sd.score(design.even_epochs(cand, 4))[0] <= hist[-1][0] + 1e-9 <= sd.ceiling()[0] + 1e-9
    assert sd.choose(4, n_pair=8)[0] == chosen                         # deterministic


def test_choose_constraints(sd, grid):
    t, cand = grid
    chosen, _ = sd.choose(4, n_pair=8, min_sep_days=200.0)
    assert np.diff(t[chosen]).min() >= 200.0
    more, _ = sd.choose(2, existing=chosen)
    assert len(more) == 2 and not set(more) & set(chosen)
    with pytest.raises(ValueError, match="free candidate"):
        sd.choose(len(cand) + 1)
    with pytest.raises(ValueError, match="apart"):
        sd.choose(2, min_sep_days=1e5)


def test_posterior(sd, grid):
    _, cand = grid
    ev = design.even_epochs(cand, 8)
    rv_obs = sd.f[3, ev] + 4321.0                    # a component's own curve, offset
    draws, n_eff = sd.posterior(ev, rv_obs, n=2000)
    assert set(draws) == {"P_day", "e", "m2_mjup"} and len(draws["P_day"]) == 2000
    assert n_eff >= 1
    lnP_true = sd.qc[3, 0]
    lo, hi = np.percentile(np.log(draws["P_day"]), [0.5, 99.5])
    assert lo < lnP_true < hi
    # offset-invariant
    shifted, _ = sd.posterior(ev, rv_obs - 9999.0, n=2000)
    assert np.allclose(np.median(shifted["P_day"]), np.median(draws["P_day"]), rtol=0.02)


def test_input_checks(params, grid):
    t, cand = grid
    with pytest.raises(ValueError, match="candidate dates"):
        design.SolutionDesign(params, t, cand[:1])
    with pytest.raises(ValueError, match="n_neigh"):
        design.SolutionDesign(params.iloc[:20], t, cand)
    with pytest.raises(ValueError):
        design.even_epochs(cand[:3], 5)


def test_sample_based_gain_saturates(grid):
    """The reason SolutionDesign exists: with K >> sigma the sample-based
    information gain is at its ceiling log2(S) for any schedule."""
    from conftest import fake_params

    from rsvps.orbits import kepler_rv

    t, cand = grid
    p = fake_params(250)
    P = p["P_day"].to_numpy()
    M0 = 2 * np.pi * (t[0] - p["tperi_mjd"].to_numpy()) / P
    rv = kepler_rv(np.log(P), p["e"].to_numpy(), M0, np.radians(p["omega_deg"].to_numpy()),
                   np.log(p["K_ms"].to_numpy()), t - t[0])
    rng = np.random.default_rng(0)
    m_idx, z = rng.integers(0, len(rv), 200), rng.standard_normal((200, 6))
    cap = np.log2(len(rv))
    scores = [design.mutual_information(rv[:, sorted(rng.choice(cand, 6, replace=False))], 1.0, m_idx, z)
              for _ in range(5)]
    assert min(scores) > 0.9 * cap and max(scores) <= cap + 1e-9
    chosen, bits, gain = design.greedy_epochs(rv, cand[::6], n_epochs=3, sigma=1.0, n_mc=100, n_pair=8)
    assert len(set(chosen)) == 3 and len(gain) == len(cand[::6]) and bits[-1] <= cap + 1e-9


def test_helpers():
    x = np.arange(101.0)
    assert np.isclose(design.width(x), 68.0)
    assert np.isclose(design.wquantile(x, np.ones(101), 0.5), 50.0, atol=1.0)
