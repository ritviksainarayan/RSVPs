"""Figures: RV curve families, posterior comparisons, and the orbital angles.

Optional: needs matplotlib (``pip install "rsvps[plot]"``). Every
function returns the matplotlib object it drew on and never calls
``plt.show()``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from astropy.time import Time

from .constants import DAYS_PER_YEAR

if TYPE_CHECKING:
    from .fitting import Fit

__all__ = ["plot_orbit_angles", "plot_posteriors", "plot_rv_family", "plot_schedule"]

_LABELS = {
    "P_day": "P [d]", "P_yr": "P [yr]", "e": "e", "m2_mjup": r"companion mass [M$_J$]",
    "inc_deg": "i [deg]", "plx": "parallax [mas]", "K_ms": "K [m/s]",
    "omega_deg": r"$\omega$ [deg]", "Omega_deg": r"$\Omega$ [deg]", "a_au": "a [AU]",
}


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError('rsvps.plotting needs matplotlib; install it with '
                          'pip install "rsvps[plot]"') from exc
    return plt


def _year(t_mjd):
    return Time(np.asarray(t_mjd, float), format="mjd").decimalyear


def plot_rv_family(
    fit: Fit,
    t_mjd: np.ndarray,
    *,
    n_curves: int = 300,
    rv_t_mjd: np.ndarray | None = None,
    rv_obs: np.ndarray | None = None,
    rv_err: float | np.ndarray | None = None,
    true_rv: np.ndarray | None = None,
    campaign: tuple[float, float] | None = None,
    color_by_period: bool | None = None,
    seed: int = 0,
    ax: Any = None,
) -> Any:
    """The family of RV curves a fit allows.

    Parameters
    ----------
    fit
        Astrometric or joint fit.
    t_mjd
        Times to draw the curves on (MJD).
    n_curves
        Posterior draws shown.
    rv_t_mjd, rv_obs, rv_err
        Measured RVs [m/s]. When given, every curve (and the true curve) is
        shifted by its own best-fit offset to the measurements, so the plot
        shows what the data constrain: the RV has an arbitrary zero point.
    true_rv
        True RV on ``t_mjd``, if known (simulations).
    campaign
        ``(start, end)`` MJD of the RV campaign, shaded.
    color_by_period
        Colour the curves by log period. Default: yes for a joint fit, grey
        for an astrometric fit (whose curves include both mirror signs).
    seed
        Seed of the choice of draws.
    ax
        Axes to draw on; a new figure if ``None``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _plt()
    t_mjd = np.asarray(t_mjd, float)
    el = fit.elements()
    mirror = fit.kind == "astrometry"
    n = len(el["P_day"])
    k = np.random.default_rng(seed).choice(n, min(n_curves, n), replace=False)
    sub = {key: v[k] for key, v in el.items()}
    from .orbits import predict_rv
    curves = predict_rv(sub, t_mjd, fit.ref_epoch_mjd, mirror=mirror)
    logP = np.log10(np.tile(sub["P_day"], 2 if mirror else 1) / DAYS_PER_YEAR)

    have_rv = rv_t_mjd is not None and rv_obs is not None
    if have_rv:
        rv_t_mjd, rv_obs = np.asarray(rv_t_mjd, float), np.asarray(rv_obs, float)
        err = np.broadcast_to(np.asarray(1.0 if rv_err is None else rv_err, float), rv_obs.shape)
        iv = 1.0 / err ** 2
        at_obs = predict_rv(sub, rv_t_mjd, fit.ref_epoch_mjd, mirror=mirror)
        curves = curves + (((rv_obs - at_obs) * iv).sum(1) / iv.sum())[:, None]
        if true_rv is not None:
            true_rv = np.asarray(true_rv, float)
            true_rv = true_rv + ((rv_obs - np.interp(rv_t_mjd, t_mjd, true_rv)) * iv).sum() / iv.sum()

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4))
    by_period = (fit.kind == "joint") if color_by_period is None else color_by_period
    yr = _year(t_mjd)
    if by_period:
        norm = plt.Normalize(*np.percentile(logP, [1, 99]))
        for c, lp in zip(curves, logP, strict=True):
            ax.plot(yr, c, color=plt.cm.viridis(norm(lp)), lw=0.4, alpha=0.5)
        ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, pad=0.01,
                           label="log10 P [yr]")
    else:
        for c in curves:
            ax.plot(yr, c, color="0.4", lw=0.3, alpha=0.4)
    if true_rv is not None:
        ax.plot(yr, true_rv, color="k", lw=1.6, label="true orbit")
    if have_rv:
        ax.errorbar(_year(rv_t_mjd), rv_obs, None if rv_err is None else err, fmt="o", ms=5,
                    color="C3", mec="k", zorder=5, label="measured RVs")
    ax.axvspan(*_year([fit.tab["epoch"].min(), fit.tab["epoch"].max()]), color="C0", alpha=0.1,
               lw=0, label="Gaia epochs")
    if campaign is not None:
        ax.axvspan(*_year(campaign), color="C3", alpha=0.07, lw=0, label="RV campaign")
    lo, hi = np.percentile(curves, [0.5, 99.5])
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    ax.set_xlabel("year")
    ax.set_ylabel("stellar RV [m/s]")
    ax.legend(loc="upper left", ncol=4, fontsize=9)
    return ax


def plot_schedule(
    t_mjd: np.ndarray,
    schedules: Mapping[str, Sequence[int]],
    cand: Sequence[int] | np.ndarray | None = None,
    ax: Any = None,
) -> Any:
    """Schedules as rows of ticks on a time axis, candidates in grey.

    Parameters
    ----------
    t_mjd
        Date grid (MJD).
    schedules
        ``{label: grid indices}``, e.g. ``{"designed": chosen, "even": even}``.
    cand
        Candidate grid indices, drawn as a faint row behind.
    ax
        Axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _plt()
    yr = _year(t_mjd)
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 0.5 + 0.45 * len(schedules)))
    for row, ix in enumerate(schedules.values()):
        if cand is not None:
            ax.plot(yr[np.asarray(cand, int)], np.full(len(cand), row), "|", color="0.85", ms=14)
        ax.plot(yr[np.asarray(ix, int)], np.full(len(ix), row), "|", color=f"C{row}", ms=18, mew=2)
    ax.set_yticks(range(len(schedules)), list(schedules))
    ax.set_ylim(len(schedules) - 0.5, -0.5)
    ax.set_xlabel("year")
    return ax


def plot_posteriors(
    tables: Mapping[str, pd.DataFrame],
    truth: Mapping[str, float] | None = None,
    cols: Sequence[str] = ("P_day", "e", "m2_mjup"),
    *,
    period_in_years: bool = True,
    range_from: Sequence[str] | None = None,
    bands: bool = True,
    bins: int = 50,
    colors: Sequence[str] | None = None,
) -> Any:
    """Overlaid histograms of several posteriors.

    Parameters
    ----------
    tables
        ``{label: parameter table}``, e.g. the ``Fit.param_table(...,
        mirror=False)`` of two joint fits.
    truth
        True values by column name; drawn as a black line.
    cols
        Columns to show, one panel each.
    period_in_years
        Show ``P_day`` in years.
    range_from
        Labels whose central 99% sets the axis range of each panel (default:
        all tables). Leave a much wider posterior out of this list to keep
        the narrow ones readable.
    bands
        Mark each median (dashed) and shade the 16th to 84th percentile.
    bins
        Histogram bins.
    colors
        One colour per table.

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    All histograms in a panel share the same bins and show the fraction of
    draws per bin, so heights are comparable. Draws outside the axis range
    are not shown.
    """
    plt = _plt()
    labels = list(tables)
    if colors is None:
        colors = [("C3", "C0", "C2", "C1", "C4", "C5")[i % 6] for i in range(len(labels))]
    range_from = labels if range_from is None else list(range_from)
    fig, axes = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 3.8), squeeze=False)
    for ax, c in zip(axes[0], cols, strict=True):
        u = DAYS_PER_YEAR if (c == "P_day" and period_in_years) else 1.0
        ref = np.concatenate([tables[k][c].to_numpy(float) for k in range_from]) / u
        lo, hi = np.percentile(ref, [0.5, 99.5])
        if truth is not None and c in truth:
            lo, hi = min(lo, truth[c] / u), max(hi, truth[c] / u)
        edges = np.linspace(lo, hi, bins)
        for label, col in zip(labels, colors, strict=True):
            x = tables[label][c].to_numpy(float) / u
            ax.hist(x, bins=edges, histtype="step", color=col, lw=1.4,
                    weights=np.full(len(x), 1 / len(x)), label=label)
            if bands:
                q16, q50, q84 = np.percentile(x, [16, 50, 84])
                ax.axvspan(q16, q84, color=col, alpha=0.12, lw=0)
                ax.axvline(q50, color=col, ls="--", lw=1.2)
        if truth is not None and c in truth:
            ax.axvline(truth[c] / u, color="k")
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.set_xlabel(_LABELS["P_yr" if (c == "P_day" and period_in_years) else c]
                      if c in _LABELS else c)
        ax.set_yticks([])
    axes[0][0].legend(fontsize=9)
    if bands:
        fig.suptitle("dashed: median;  shaded: 16th to 84th percentile"
                     + (";  black: truth" if truth is not None else ""), fontsize=10)
    fig.tight_layout()
    return fig


def _sky_xyz(u, r, inc, Omega):
    """(North, East, away-from-observer) of a point at distance r and angle u
    from the ascending node, measured in the orbital plane. Angles in rad."""
    return (r * (np.cos(Omega) * np.cos(u) - np.sin(Omega) * np.sin(u) * np.cos(inc)),
            r * (np.sin(Omega) * np.cos(u) + np.cos(Omega) * np.sin(u) * np.cos(inc)),
            r * np.sin(u) * np.sin(inc))


def plot_orbit_angles(inc_deg: float = 55.0, Omega_deg: float = 60.0, omega_deg: float = 65.0,
                      e: float = 0.3, title: str | None = None) -> Any:
    """Two views of the star's orbit about the barycentre with i, Omega and
    omega drawn in: as seen on the sky, and in perspective.

    The angles follow the convention of the fit: Omega is the position angle
    (North through East) of the ascending node, where the star moves away
    from us; omega runs from that node to periastron along the motion.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = _plt()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    inc, Om, om = np.radians([inc_deg, Omega_deg, omega_deg])
    INK, MUTED, FAINT = "#1f1f1f", "#6b6b6b", "#c9c9c9"
    C_OM, C_W, C_I = "#257de0", "#f47230", "#00b894"       # Omega, omega, i

    f = np.linspace(0, 2 * np.pi, 721)
    r = (1 - e ** 2) / (1 + e * np.cos(f))
    N, E, Z = _sky_xyz(om + f, r, inc, Om)
    far = Z > 0                                            # behind the sky plane
    peri = _sky_xyz(om, 1 - e, inc, Om)
    r_node = lambda u: (1 - e ** 2) / (1 + e * np.cos(u - om))
    asc, desc = _sky_xyz(0.0, r_node(0.0), inc, Om), _sky_xyz(np.pi, r_node(np.pi), inc, Om)
    k = 240                                                # motion arrow, well away from periastron
    L = 1.15 * np.max(np.hypot(N, E))

    def split(mask):                                       # NaN-broken copies for dashed/solid halves
        return [np.where(mask, a, np.nan) for a in (N, E, Z)]

    fig = plt.figure(figsize=(12.5, 6))

    # ---- (a) on the sky
    ax = fig.add_subplot(1, 2, 1)
    n_, e_, _ = split(~far); ax.plot(e_, n_, color=INK, lw=2, label="nearer than the barycentre")
    n_, e_, _ = split(far); ax.plot(e_, n_, color=INK, lw=2, ls=(0, (4, 3)), label="farther")
    ax.plot([desc[1], asc[1]], [desc[0], asc[0]], color=MUTED, lw=1, ls=":")
    ax.plot(0, 0, "+", color=INK, ms=11, mew=1.6)
    ax.annotate("barycentre", (0, 0), (8, -14), textcoords="offset points", color=MUTED, fontsize=9)
    ax.plot(asc[1], asc[0], "o", color=INK, ms=8)
    ax.plot(desc[1], desc[0], "o", mfc="white", mec=INK, ms=8)
    ax.plot(peri[1], peri[0], "s", color=INK, ms=7)
    for p, s in ((asc, "ascending node\n(star receding)"), (desc, "descending node"), (peri, "periastron")):
        d = np.array([-p[1], p[0]]) / np.hypot(p[0], p[1])          # outwards on the (inverted-x) page
        ax.annotate(s, (p[1], p[0]), 26 * d, textcoords="offset points", color=INK, fontsize=9,
                    ha="left" if d[0] > 0.3 else "right" if d[0] < -0.3 else "center",
                    va="bottom" if d[1] > 0.3 else "top" if d[1] < -0.3 else "center")
    ax.annotate("", (E[k + 12], N[k + 12]), (E[k], N[k]),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=18))
    ax.annotate("", (0, 0.9 * L), (0, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    ax.annotate("", (0.9 * L, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    ax.text(0, 0.93 * L, "North", ha="center", va="bottom", color=MUTED, fontsize=10)
    ax.text(0.93 * L, 0, "East", ha="right", va="center", color=MUTED, fontsize=10)
    th = np.linspace(0, Om % (2 * np.pi), 100)
    ax.plot(0.32 * np.sin(th), 0.32 * np.cos(th), color=C_OM, lw=2.5)
    ax.text(0.42 * np.sin(th[50]), 0.42 * np.cos(th[50]), r"$\Omega$", color=INK, fontsize=15,
            ha="center", va="center", bbox=dict(fc="white", ec=C_OM, lw=1.5, boxstyle="round,pad=0.15"))
    ax.set_xlim(L, -L); ax.set_ylim(-L, L); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.set_title("On the sky, as Gaia sees it", fontsize=12, color=INK)

    # ---- (b) perspective. plot axes: x = -East, y = North, z = towards observer
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    P = lambda n, e_, z: (-np.asarray(e_), np.asarray(n), -np.asarray(z))
    sq = [(-L, -L, 0), (L, -L, 0), (L, L, 0), (-L, L, 0)]
    ax.add_collection3d(Poly3DCollection([sq], fc=FAINT, ec=MUTED, lw=0.6, alpha=0.25))
    ax.text(0.95 * L, -0.95 * L, 0, "plane of the sky", color=MUTED, fontsize=9, ha="right")
    ax.plot(*P(*split(~far)), color=INK, lw=2)
    ax.plot(*P(*split(far)), color=INK, lw=2, ls=(0, (4, 3)))
    ax.plot(*P([desc[0], asc[0]], [desc[1], asc[1]], [0, 0]), color=MUTED, lw=1, ls=":")
    ax.plot(*P([0, peri[0]], [0, peri[1]], [0, peri[2]]), color=MUTED, lw=1)
    ax.plot(*P([0, 0.9 * L], [0, 0], [0, 0]), color=MUTED, lw=1)
    ax.plot(*P([0, 0], [0, 0.9 * L], [0, 0]), color=MUTED, lw=1)
    ax.text(*P(0.97 * L, 0, 0), "North", color=MUTED, fontsize=10, ha="center")
    ax.text(*P(0, 0.97 * L, 0), "East", color=MUTED, fontsize=10, ha="center")
    ax.quiver(0, 0, 0, 0, 0, 0.95 * L, color=INK, lw=1.3, arrow_length_ratio=0.1)
    ax.text(0, 0, 1.0 * L, "to the observer", color=INK, fontsize=10, ha="center")
    ax.scatter(*P(asc[0], asc[1], asc[2]), color=INK, s=45, depthshade=False)
    ax.scatter(*P(desc[0], desc[1], desc[2]), fc="white", ec=INK, s=45, depthshade=False)
    ax.scatter(*P(peri[0], peri[1], peri[2]), color=INK, s=40, marker="s", depthshade=False)
    ax.text(*P(1.25 * asc[0], 1.25 * asc[1], 0), "ascending node", color=INK, fontsize=9, ha="center")
    ax.text(*P(1.3 * peri[0], 1.3 * peri[1], 1.3 * peri[2]), "periastron", color=INK, fontsize=9, ha="center")

    def arc(pts, color, label, at=0.5, out=1.35):
        n, e_, z = pts
        ax.plot(*P(n, e_, z), color=color, lw=2.5)
        j = int(at * (len(n) - 1))
        ax.text(*P(out * n[j], out * e_[j], out * z[j]), label, color=INK, fontsize=15,
                ha="center", va="center",
                bbox=dict(fc="white", ec=color, lw=1.5, boxstyle="round,pad=0.15"))

    th = np.linspace(0, Om % (2 * np.pi), 100)
    arc((0.32 * np.cos(th), 0.32 * np.sin(th), 0 * th), C_OM, r"$\Omega$")
    uu = np.linspace(0, om % (2 * np.pi), 100)
    arc(_sky_xyz(uu, 0.45, inc, Om), C_W, r"$\omega$")
    tt = np.linspace(0, inc, 100)                          # hinge about the line of nodes
    rn = 0.75 * r_node(0.0)
    hinge = (rn * np.cos(Om) - 0.3 * np.sin(Om) * np.cos(tt),
             rn * np.sin(Om) + 0.3 * np.cos(Om) * np.cos(tt), 0.3 * np.sin(tt))
    n, e_, z = hinge
    ax.plot(*P(n, e_, z), color=C_I, lw=2.5)
    ax.plot(*P([rn * np.cos(Om), n[0]], [rn * np.sin(Om), e_[0]], [0, 0]), color=C_I, lw=1)
    ax.plot(*P([rn * np.cos(Om), n[-1]], [rn * np.sin(Om), e_[-1]], [0, z[-1]]), color=C_I, lw=1)
    ax.text(*P(rn * np.cos(Om) + 1.5 * (n[50] - rn * np.cos(Om)),
               rn * np.sin(Om) + 1.5 * (e_[50] - rn * np.sin(Om)), 1.5 * z[50]),
            r"$i$", color=INK, fontsize=15, ha="center", va="center",
            bbox=dict(fc="white", ec=C_I, lw=1.5, boxstyle="round,pad=0.15"))
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_zlim(-L, L)
    ax.set_box_aspect((1, 1, 1), zoom=1.55); ax.set_axis_off()
    ax.view_init(elev=28, azim=-75)
    ax.set_title("In perspective (dashed: behind the plane of the sky)", fontsize=12, color=INK)

    fig.suptitle(title or rf"$i$ = {inc_deg:.0f}°,  $\Omega$ = {Omega_deg % 360:.0f}°,  "
                          rf"$\omega$ = {omega_deg % 360:.0f}°,  e = {e:g}", fontsize=13, color=INK)
    fig.text(0.5, 0.02,
             r"$\Omega$: position angle of the ascending node, from North towards East.   "
             r"$i$: tilt of the orbit to the plane of the sky.   "
             r"$\omega$: from the ascending node to periastron, along the motion.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.07, wspace=0.0)
    return fig
