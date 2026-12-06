import numpy as np
import pandas as pd
import pytest

import rsvps
from rsvps import data


def ccd_table(n_transits=12, n_ccd=9, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_transits):
        for j in range(n_ccd + 1):
            used = j > 0                                     # row 0 is the unused sky mapper
            rows.append(dict(source_id=7, transit_id=100 + k, epoch=57000.0 + 60 * k + 1e-4 * j,
                             scan_pos_angle=30.0 * k, parallax_factor_al=0.5,
                             centroid_pos_al=k + (0.1 * rng.standard_normal() if used else 50.0),
                             ipd_error_al=0.07, used_by_agis_al="true" if used else "false"))
    return pd.DataFrame(rows)


def test_reduce_transits(tmp_path):
    path = tmp_path / "ccd.csv"
    ccd_table().to_csv(path, index=False)
    tab = data.load_dr4_transits(path)
    assert len(tab) == 12 and (tab["n_ccd"] == 9).all()
    # the unused row (offset by 50 mas) must not enter the median
    assert np.abs(tab["centroid_pos_al"] - np.arange(12)).max() < 0.3
    # error floor: median(ipd_error) / sqrt(n)
    assert (tab["centroid_pos_error_al"] >= 0.07 / 3 - 1e-12).all()
    assert data.load_dr4_transits(path, source_id=7).equals(tab)        # reproducible
    with pytest.raises(KeyError):
        data.load_dr4_transits(path, source_id=8)


def test_several_sources_need_an_id(tmp_path):
    two = pd.concat([ccd_table(), ccd_table().assign(source_id=8)])
    path = tmp_path / "two.csv"
    two.to_csv(path, index=False)
    with pytest.raises(ValueError, match="source_id"):
        data.load_dr4_transits(path)
    assert len(data.load_dr4_transits(path, source_id="8")) == 12


def test_check_transits():
    tab, _ = rsvps.load_example()
    assert data.check_transits(tab) is not None
    with pytest.raises(ValueError, match="lacks columns"):
        data.check_transits(tab.drop(columns="epoch"))
    with pytest.raises(ValueError, match="positive"):
        data.check_transits(tab.assign(centroid_pos_error_al=0.0))
    with pytest.raises(ValueError, match="non-finite"):
        data.check_transits(tab.assign(centroid_pos_al=np.nan))
    with pytest.raises(ValueError, match="at least 6"):
        data.check_transits(tab.iloc[:4])


def test_example_dataset():
    tab, truth = rsvps.load_example()
    assert len(tab) == truth["n_transits"] == 90
    assert (truth["ra"], truth["dec"]) == (45.0, 45.0)
    p, cov, chi2 = data.five_parameter_fit(tab)
    # the single-star fit recovers parallax and proper motion roughly, and is a bad fit
    assert abs(p[4] - truth["plx_mas"]) < 0.3
    assert abs(p[2] - truth["pmra"]) < 0.5 and abs(p[3] - truth["pmdec"]) < 0.5
    assert chi2 > 3 * (len(tab) - 5)
    assert cov.shape == (5, 5) and np.all(np.diag(cov) > 0)
    resid = data.single_star_residuals(tab)
    w = 1 / tab["centroid_pos_error_al"].to_numpy()
    assert np.isclose(((resid * w) ** 2).sum(), chi2)


def test_five_parameter_fit_recovers_a_single_star():
    rng = np.random.default_rng(1)
    n = 80
    tab = pd.DataFrame(dict(epoch=np.sort(rng.uniform(56900, 58900, n)),
                            scan_pos_angle=rng.uniform(0, 360, n),
                            parallax_factor_al=rng.uniform(-0.7, 0.7, n),
                            centroid_pos_error_al=0.05))
    truth = np.array([0.3, -0.2, 5.0, -7.0, 12.0])
    psi = np.radians(tab["scan_pos_angle"])
    dt = (tab["epoch"] - rsvps.DR4_REF_EPOCH_MJD) / 365.25
    X = np.column_stack([np.sin(psi), np.cos(psi), dt * np.sin(psi), dt * np.cos(psi),
                         tab["parallax_factor_al"]])
    tab["centroid_pos_al"] = X @ truth + 0.05 * rng.standard_normal(n)
    p, cov, chi2 = data.five_parameter_fit(tab)
    assert np.all(np.abs(p - truth) < 5 * np.sqrt(np.diag(cov)))
    assert 40 < chi2 < 120
