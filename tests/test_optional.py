"""Optional parts: simulation (astromet), plotting (matplotlib), epochalypse (local catalog)."""
import os

import numpy as np
import pytest

import rsvps


def test_true_rv_of_the_example():
    pytest.importorskip("astromet")
    from rsvps import simulate
    from rsvps.datasets import example_true_rv

    _, truth = rsvps.load_example()
    t = np.linspace(57000, 57000 + truth["P_day"], 400)
    rv = example_true_rv(t, truth)
    # K = 2 pi a1 sin i / (P sqrt(1 - e^2)); peak-to-peak = 2K
    a1 = truth["a_au"] * truth["m2_msun"] / (truth["m1_msun"] + truth["m2_msun"])
    K = (2 * np.pi * a1 * 1.495978707e11 * np.sin(np.radians(truth["inc_deg"]))
         / (truth["P_day"] * 86400 * np.sqrt(1 - truth["e"] ** 2)))
    assert np.isclose(rv.max() - rv.min(), 2 * K, rtol=0.02)
    std = simulate.conventional_elements(truth)
    assert np.isclose(std["inc_deg"], truth["inc_deg_fit"], atol=0.1)


def test_plots():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    from conftest import fake_params

    from rsvps import plotting

    a, b = fake_params(300, 1), fake_params(300, 2)
    fig = plotting.plot_posteriors({"designed": a, "even": b}, truth=dict(P_day=2600.0, e=0.3, m2_mjup=10.0))
    assert len(fig.axes) == 3 and fig.axes[0].get_xlabel() == "P [yr]"
    t = np.arange(61000.0, 62000.0, 10.0)
    ax = plotting.plot_schedule(t, {"designed": [1, 5, 9], "even": [0, 50, 99]}, cand=np.arange(100))
    assert [x.get_text() for x in ax.get_yticklabels()] == ["designed", "even"]
    assert plotting.plot_orbit_angles() is not None
    plt.close("all")


@pytest.mark.slow
def test_plot_rv_family():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    from rsvps import plotting

    tab, _ = rsvps.load_example()
    res = rsvps.fit(tab, n_draws=300, n_prior=1_000_000, top_k=50_000, min_ess=20, verbose=False,
                   period_min=365.25)
    t = np.arange(57000.0, 62500.0, 20.0)
    ax = plotting.plot_rv_family(res, t, n_curves=50, campaign=(61380.0, 62400.0))
    assert len(ax.lines) >= 100                                     # 50 draws and their mirrors
    rv_t = np.array([61400.0, 61800.0, 62200.0])
    ax = plotting.plot_rv_family(res, t, n_curves=20, rv_t_mjd=rv_t, rv_obs=np.array([10.0, 30.0, 20.0]),
                                 rv_err=5.0, true_rv=np.zeros(len(t)))
    assert ax.get_ylabel() == "stellar RV [m/s]"
    plt.close("all")


def _catalog():
    for p in (os.environ.get("RSVPS_EPOCHALYPSE_DIR"), "epochalypse"):
        if p and os.path.isdir(p):
            return p
    return None


@pytest.mark.skipif(_catalog() is None, reason="no local epochalypse catalog (set RSVPS_EPOCHALYPSE_DIR)")
def test_epochalypse_system():
    pytest.importorskip("pyarrow")
    pytest.importorskip("jaxoplanet")
    from rsvps import epochalypse as epx

    epx.set_root(_catalog())
    try:
        sid = "5479267011335546752"
        tab, truth = epx.load_system(sid)
        rsvps.check_transits(tab)
        star = epx.star_info(sid)
        assert -90 <= star["dec"] <= 90
        summ = epx.truth_summary(truth)
        assert np.isclose(summ["P_day"], truth["period_1"] * 365.25)
        std = epx.conventional_elements(truth)
        assert std["ti_fit_resid_mas"] < 1e-6
        t = np.linspace(57000, 57000 + summ["P_day"], 300)
        rv = epx.true_rv(truth, t)
        assert rv.max() > 0 > rv.min()
        cat = epx.characterization(columns=["gaia_source_id", "period_1"])
        assert len(cat) > 1000
    finally:
        epx.set_root(None)


def test_epochalypse_missing_catalog(tmp_path):
    from rsvps import epochalypse as epx

    with pytest.raises(FileNotFoundError, match="set_root"):
        epx.get_root(tmp_path / "nope")
