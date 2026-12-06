import numpy as np
import pytest

from rsvps import observability as obs

T = np.arange(61000.0, 61365.0, 5.0)        # one year


def test_southern_target_from_paranal():
    mask, hours = obs.observable_from_site(T, 104.0, -61.4, *obs.SITES["paranal"], return_hours=True)
    assert 0.3 < mask.mean() < 1.0 and hours.max() > 4
    assert not obs.observable_from_site(T, 104.0, -61.4, *obs.SITES["kitt_peak"]).any()


def test_northern_target():
    assert obs.observable_from_site(T, 45.0, 45.0, *obs.SITES["kitt_peak"]).any()
    assert not obs.observable_from_site(T, 45.0, 80.0, *obs.SITES["paranal"]).any()


def test_stricter_cuts_remove_dates():
    loose = obs.observable_from_site(T, 104.0, -20.0, *obs.SITES["paranal"], min_alt=30)
    strict = obs.observable_from_site(T, 104.0, -20.0, *obs.SITES["paranal"], min_alt=60, min_hours=3)
    assert strict.sum() < loose.sum() and not (strict & ~loose).any()


def test_candidate_dates():
    c = obs.candidate_dates(T, 104.0, -61.4, "paranal", t_start=61100.0)
    assert (T[c] >= 61100.0).all() and np.all(np.diff(c) > 0)
    assert np.array_equal(obs.candidate_dates(T, 104.0, -61.4, "paranal", t_start=61100.0, every=2), c[::2])
    assert np.array_equal(obs.candidate_dates(T, 104.0, -61.4, obs.SITES["paranal"], t_start=61100.0), c)
    with pytest.raises(ValueError, match="not observable"):
        obs.candidate_dates(T, 45.0, 80.0, "paranal")
    with pytest.raises(KeyError, match="unknown site"):
        obs.candidate_dates(T, 45.0, 80.0, "atlantis")


def test_sun_elongation():
    # a target on the ecliptic is near the Sun once a year
    m = obs.observable(T, 0.0, 0.0, min_elong=60.0)
    assert 0.5 < m.mean() < 0.8
    assert obs.observable(T, 0.0, 89.0, min_elong=60.0).all()
