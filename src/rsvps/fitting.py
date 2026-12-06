"""Orbit fits with harv: astrometry alone, and astrometry plus RVs.

Astrometric fit (:func:`fit`)
    harv evaluates the marginal likelihood (position, proper motion, parallax
    and orbit size integrated out analytically) of ``n_prior`` draws from the
    prior and keeps the ``top_k`` best with their importance weights. These
    cover every mode in proportion to its weight. If their effective sample
    size is at least ``min_ess`` and they hold more than 95% of the posterior
    mass, they are resampled to ``n_draws`` equally weighted draws
    (sampler ``"importance"``). Otherwise the posterior is too narrow for
    prior sampling and NUTS chains are started from the weighted draws
    (sampler ``"NUTS"``).

Joint fit (:func:`fit_joint`)
    Adds stellar RVs, with harv's dark-companion tie between the RV
    semi-amplitude and the astrometric orbit. Three stages, each used only if
    the one before is not enough: reweighting of the astrometric draws, NUTS,
    and importance sampling with the NUTS chains as proposal.

The model has no masses; see :mod:`rsvps.orbits` for companion masses and RV
curves.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import jax

jax.config.update("jax_enable_x64", True)   # must precede `import harv`

import equinox as eqx  # noqa: E402
import harv  # noqa: E402
import harv.models as hm  # noqa: E402
import numpy as np  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
from unxt import Q  # noqa: E402

from . import data as _data  # noqa: E402
from . import orbits  # noqa: E402
from .constants import DR4_REF_EPOCH_MJD  # noqa: E402

__all__ = ["PRIOR", "Fit", "Q", "dist", "fit", "fit_joint", "make_data", "make_model"]

PRIOR: dict[str, Any] = dict(
    period_min=Q(50.0, "day"), period_max=Q(15000.0, "day"),
    sigma_a0=Q(0.1, "AU"),        # star's orbit size at P = 1 yr (~100 MJup around 1 Msun)
    sigma_parallax=Q(50.0, "mas"), sigma_pos=Q(100.0, "mas"),
    sigma_vtan=Q(100.0, "km/s"),
)
"""Default prior settings, passed to harv's ``default_prior``.

The period is log-uniform between ``period_min`` and ``period_max``; the
eccentricity is uniform on [0, 0.99]; phase, ``cos i`` and the two angles are
uniform. Override any entry through the keyword arguments of :func:`fit`."""

_PERIOD_KEYS = ("period_min", "period_max")


def make_data(tab: pd.DataFrame, ref_epoch_mjd: float = DR4_REF_EPOCH_MJD) -> Any:
    """harv data object from a transit table.

    Times are in days since ``ref_epoch_mjd``, which is also where the
    reference position and the orbital phase are defined.
    """
    return harv.GaiaAstrometryData(
        time=Q(tab["epoch"].to_numpy(float) - ref_epoch_mjd, "day"),
        al_position=Q(tab["centroid_pos_al"].to_numpy(float), "mas"),
        al_position_err=Q(tab["centroid_pos_error_al"].to_numpy(float), "mas"),
        scan_angle=Q(tab["scan_pos_angle"].to_numpy(float), "deg"),
        parallax_factor=np.asarray(tab["parallax_factor_al"].to_numpy(float)),
        time_ref=Q(0.0, "day"),
    )


def make_model(parallax_mas: float, **prior_kw: Any) -> tuple[Any, Any]:
    """(prior, model) for a single dark companion.

    Parameters
    ----------
    parallax_mas
        Catalogue or five-parameter-fit parallax. It only sets the widths of
        the proper-motion and orbit-size priors; the parallax is still fitted.
    **prior_kw
        Overrides of :data:`PRIOR`, or a numpyro distribution for a sampled
        parameter (for example ``eccentricity=dist.Beta(0.867, 3.03)``).
        ``period_min`` and ``period_max`` may be plain numbers in days.
    """
    par = hm.StandardGaiaAstrometry()
    kw = {**PRIOR, **prior_kw}
    for k in _PERIOD_KEYS:
        if not hasattr(kw[k], "unit"):
            kw[k] = Q(float(kw[k]), "day")
    kw.setdefault("eccentricity", dist.Uniform(0.0, 0.99))
    prior = par.default_prior(scale_parallax=Q(float(parallax_mas), "mas"), **kw)
    return prior, harv.GaiaAstrometryModel(parameterization=par)


@dataclass
class Fit:
    """Result of :func:`fit` or :func:`fit_joint`.

    Attributes
    ----------
    samples
        ``harv.Samples``: equally weighted posterior draws. An astrometric fit
        holds one mirror branch per draw; a joint fit holds the branch the RVs
        chose.
    data, prior, model
        The harv objects of the fit (``None`` for a joint fit that only
        reweighted the astrometric draws).
    tab
        The transit table that was fitted.
    ref_epoch_mjd
        Reference epoch of ``samples`` (MJD). A joint fit may move it away
        from the DR4 epoch; the methods of this class account for that.
    info
        Diagnostics. Always has ``sampler`` and ``ess``; see :func:`fit` and
        :func:`fit_joint` for the rest.
    kind
        ``"astrometry"`` or ``"joint"``. It sets the default of ``mirror`` in
        the methods below: an astrometric fit needs the mirrors, a joint fit
        must not have them.
    """

    samples: Any
    data: Any
    prior: Any
    model: Any
    tab: pd.DataFrame
    ref_epoch_mjd: float
    info: dict[str, Any] = field(default_factory=dict)
    kind: Literal["astrometry", "joint"] = "astrometry"

    def __repr__(self) -> str:
        return (f"Fit(kind={self.kind!r}, n_draws={self.n_draws}, "
                f"sampler={self.info.get('sampler')!r}, ess={self.info.get('ess', float('nan')):.0f})")

    @property
    def n_draws(self) -> int:
        """Number of posterior draws."""
        return int(self.samples.n_samples)

    def _mirror(self, mirror: bool | None) -> bool:
        return self.kind == "astrometry" if mirror is None else bool(mirror)

    def elements(self) -> dict[str, np.ndarray]:
        """Orbital elements of the draws; see :func:`rsvps.orbits.elements`."""
        return orbits.elements(self.samples)

    def predict_rv(self, t_mjd: np.ndarray, mirror: bool | None = None) -> np.ndarray:
        """Stellar RV [m/s] of every draw at ``t_mjd``; see
        :func:`rsvps.orbits.predict_rv`. ``mirror=None`` appends the mirrors for
        an astrometric fit and not for a joint fit."""
        return orbits.predict_rv(self.elements(), t_mjd, self.ref_epoch_mjd, self._mirror(mirror))

    def param_table(self, m1: float = 1.0, m1_err: float = 0.05,
                    mirror: bool | None = None, seed: int = 0) -> pd.DataFrame:
        """Physical parameters of every draw; see
        :func:`rsvps.orbits.param_table`. Rows align with :meth:`predict_rv`
        called with the same ``mirror``."""
        return orbits.param_table(self.elements(), m1, m1_err, self._mirror(mirror), seed,
                                  self.ref_epoch_mjd)

    def summary(self, m1: float = 1.0, m1_err: float = 0.05,
                quantiles: tuple[float, ...] = (0.16, 0.5, 0.84)) -> pd.DataFrame:
        """Quantiles of period, eccentricity, companion mass, inclination,
        parallax and RV semi-amplitude (one row per parameter)."""
        cols = ["P_day", "e", "m2_mjup", "inc_deg", "plx", "K_ms"]
        return self.param_table(m1, m1_err, mirror=False)[cols].quantile(list(quantiles)).T


def _systematic(w: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling: n indices drawn in proportion to weights w."""
    c = np.cumsum(w / w.sum())
    return np.minimum(np.searchsorted(c, (rng.random() + np.arange(n)) / n), len(w) - 1)


def _sample(prior, model, data, n_draws, n_prior, top_k, min_ess, seed,
            num_chains, num_warmup, verbose, check=("period", "eccentricity", "cos_i")):
    """Importance sampling from the prior, NUTS if its ESS is too low.
    Returns (equally weighted Samples, info dict)."""
    k_imp, k_nuts = jax.random.split(jax.random.key(seed))
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        top = harv.RejectionSampler(prior, model).run(
            data, key=k_imp, n_prior_samples=int(n_prior), top_k=int(top_k))
    w = np.asarray(top.weight, float)
    captured = float(w.sum())            # posterior mass held by the top_k draws
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    info = dict(n_prior=int(n_prior), ess_importance=ess, weight_captured=captured)
    if verbose:
        print(f"importance sampling of {n_prior:.0e} prior draws: ESS = {ess:.0f}, "
              f"top {top_k} hold {100 * captured:.1f}% of the posterior mass")

    # (the draws beyond top_k are the lowest-weight tail; 5% of the mass at most)
    if ess >= min_ess and captured > 0.95:
        info.update(sampler="importance", ess=ess)
        return top[_systematic(w, n_draws, rng)], info

    samples, nuts = _nuts(prior, model, data, top[_systematic(w, num_chains, rng)],
                          n_draws, k_nuts, num_warmup, verbose, check)
    info.update(nuts)
    return samples, info


def _nuts(prior, model, data, init, n_draws, key, num_warmup, verbose,
          check=("period", "eccentricity", "cos_i"), warn=True):
    """NUTS with one chain per sample in `init`. Returns (Samples, info)."""
    import arviz as az

    num_chains = int(init.n_samples)
    per_chain = int(np.ceil(n_draws / num_chains))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        samples = harv.NumpyroSampler(prior, model).run(
            data, init_samples=init, key=key, num_chains=num_chains,
            num_warmup=num_warmup, num_samples=per_chain,
            chain_method="vectorized", progress_bar=False)
    summ = az.summary(samples.to_arviz(list(check)))
    info = dict(sampler="NUTS", ess=float(summ["ess_bulk"].min()),
                r_hat=float(summ["r_hat"].max()), n_chains=num_chains)
    if verbose:
        print(f"NUTS, {num_chains} x {per_chain} draws: "
              f"min bulk ESS = {info['ess']:.0f}, max r_hat = {info['r_hat']:.3f}")
    if warn and info["r_hat"] > 1.05:
        warnings.warn(f"NUTS has not converged (r_hat = {info['r_hat']:.2f})", stacklevel=3)
    return samples, info


def fit(
    data: pd.DataFrame | str | os.PathLike[str],
    n_draws: int = 4000,
    n_prior: int = 50_000_000,
    top_k: int = 400_000,
    min_ess: float = 300,
    seed: int = 0,
    source_id: int | str | None = None,
    num_chains: int = 16,
    num_warmup: int = 1500,
    verbose: bool = True,
    **prior_kw: Any,
) -> Fit:
    """Fit one dark companion to Gaia epoch astrometry.

    Parameters
    ----------
    data
        A transit table (:data:`rsvps.data.TRANSIT_COLUMNS`) or the path of a
        CCD-level DR4 CSV.
    n_draws
        Equally weighted posterior draws to return.
    n_prior
        Prior draws evaluated in the importance stage. More draws raise the
        effective sample size; run time grows in proportion.
    top_k
        Best prior draws kept. Memory grows with this; 400,000 is safe on a
        laptop.
    min_ess
        Effective sample size below which NUTS takes over.
    seed
        Seed of all random numbers (the fit is reproducible).
    source_id
        Source to read when ``data`` is a CSV holding several.
    num_chains, num_warmup
        NUTS settings, used only if the importance stage falls short.
    verbose
        Print progress.
    **prior_kw
        Prior overrides, see :func:`make_model`. The most useful is
        ``period_min`` (days): a cut at a few years removes the short-period
        aliases of a long orbit, by assumption rather than by data. With a
        narrower prior, lower ``n_prior`` in proportion (the same density of
        draws falls where the posterior is).

    Returns
    -------
    Fit
        With ``kind="astrometry"``. ``info`` holds ``sampler``
        (``"importance"`` or ``"NUTS"``), ``ess``, ``n_prior``,
        ``ess_importance``, ``weight_captured``, ``n_transits``,
        ``chi2_single_star`` and ``parallax_5p``, plus ``r_hat`` and
        ``n_chains`` when NUTS ran.

    Notes
    -----
    NUTS mixes poorly on the curved period-eccentricity degeneracy of orbits
    longer than the Gaia baseline, which is exactly where the importance stage
    works; do not force NUTS there by raising ``min_ess``.
    """
    tab = _data.as_transits(data, source_id)
    p5, _, chi2_5 = _data.five_parameter_fit(tab)
    hdata = make_data(tab)
    prior, model = make_model(p5[4], **prior_kw)
    if verbose:
        print(f"{len(tab)} transits; single-star chi2 = {chi2_5:.0f}")
    samples, info = _sample(prior, model, hdata, n_draws, n_prior, top_k, min_ess,
                            seed, num_chains, num_warmup, verbose)
    info.update(n_transits=len(tab), chi2_single_star=chi2_5, parallax_5p=float(p5[4]))
    return Fit(samples.wrap_angles(), hdata, prior, model, tab, DR4_REF_EPOCH_MJD, info,
               kind="astrometry")


# ---------------------------------------------------------------------------
# importance sampling of the joint posterior with a proposal built from NUTS chains

# the sampled parameters of the joint model, as
# u = (ln P, e, phase, cos i, omega, Omega, parallax [mas]). The prior is uniform
# in the first six (log-uniform period, uniform rest); the parallax is sampled
# rather than marginalised because K = f(a0 / parallax) ties it to the RVs.
_U = ("period", "eccentricity", "phase_peri", "cos_i", "arg_peri", "lon_asc_node")
_UNIT = ("d", "", "", "", "rad", "rad")
_PLX = "astrom.parallax"
_WRAP = {2: 1.0, 4: 2 * np.pi, 5: 2 * np.pi}        # periodic columns of u


def _np(x):
    return np.asarray(getattr(x, "value", x), float)


def _to_u(s):
    u = np.column_stack([_np(s.nonlinear[k].to(un)) if un else _np(s.nonlinear[k])
                         for k, un in zip(_U, _UNIT, strict=True)] + [_np(s["parallax"].to("mas"))])
    u[:, 0] = np.log(u[:, 0])
    return u


def _from_u(u):
    nl = {k: Q(np.exp(u[:, 0]) if j == 0 else u[:, j], un)
          for j, (k, un) in enumerate(zip(_U, _UNIT, strict=True))}
    return harv.Samples(nonlinear=nl, linear={_PLX: Q(u[:, 6], "mas")},
                        model_type="JointModel",
                        metadata={"time_ref": 0.0, "time_ref_unit": "day"})


def _wrap_diff(d):
    for j, W in _WRAP.items():
        d[..., j] = (d[..., j] + W / 2) % W - W / 2
    return d


def _cov(u):
    """Covariance of u, periodic columns about their circular mean."""
    mu = u.mean(0)
    for j, W in _WRAP.items():
        a = 2 * np.pi * u[:, j] / W
        mu[j] = W * np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi)
    d = _wrap_diff(u - mu)
    return d.T @ d / len(u)


def _tempered(logw, ess_target):
    """Weights w**beta, with the largest beta <= 1 whose ESS reaches ess_target."""
    def ess(b):
        v = np.exp(b * (logw - logw.max()))
        return v.sum() ** 2 / (v ** 2).sum()
    lo, hi = 0.0, 1.0
    if ess(1.0) < ess_target:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ess(mid) >= ess_target else (lo, mid)
        hi = lo
    return np.exp(hi * (logw - logw.max()))


def _dist_of(d):
    return getattr(d, "distribution", d)


def _support(d):
    d = _dist_of(d)
    return float(d.low), float(d.high)


def _flat_in_u(prior) -> bool:
    """True if the prior is flat in u: log-uniform period, uniform rest. The
    chain-importance weights assume this."""
    names = [type(_dist_of(prior.nonlinear_priors[k])).__name__ for k in _U]
    return names[0] == "LogUniform" and all(n == "Uniform" for n in names[1:])


def _chain_importance(prior, model, data, samples, num_chains, n_draws, rng, key,
                      n_prop=100_000, n_cen=100):
    """Importance-sample the joint posterior with a proposal made of the NUTS
    chains: a kernel density estimate of each chain's draws (bandwidth from that
    chain's own covariance, so each kernel follows the local shape of its mode),
    the chains mixed equally. Each proposal draw is weighted by harv's exact
    joint posterior over the proposal density, which gives every mode the weight
    the chains themselves cannot. Returns (Samples, ESS)."""
    from scipy.special import logsumexp
    d = len(_U) + 1
    sup = [_support(prior.nonlinear_priors[k]) for k in _U]
    lo = np.array([np.log(sup[0][0])] + [s[0] for s in sup[1:]] + [0.0])
    hi = np.array([np.log(sup[0][1])] + [s[1] for s in sup[1:]] + [np.inf])
    plx_prior = _dist_of(prior.linear_priors[_PLX])
    sampler = harv.RejectionSampler(prior, model)

    u = _to_u(samples.wrap_angles()).reshape(num_chains, -1, d)    # chain-major
    n_cen = min(n_cen, u.shape[1])
    h2 = (4.0 / ((d + 2) * n_cen)) ** (2.0 / (d + 4))              # Silverman
    floor = 1e-6 * np.diag(np.diag(_cov(u.reshape(-1, d))))
    cen = np.stack([c[rng.choice(len(c), n_cen, replace=False)] for c in u])
    Ls = [np.linalg.cholesky(_cov(c) * h2 + floor) for c in u]

    # draw: a chain, one of its centres, a Gaussian kernel step
    ic, ik = rng.integers(num_chains, size=n_prop), rng.integers(n_cen, size=n_prop)
    z = rng.standard_normal((n_prop, d))
    x = cen[ic, ik] + np.einsum("nij,nj->ni", np.stack(Ls)[ic], z)
    for j, W in _WRAP.items():
        x[:, j] = lo[j] + (x[:, j] - lo[j]) % W
    x = x[np.all((x >= lo) & (x <= hi), axis=1)]                  # outside the prior: weight 0

    def evaluate(u, k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = sampler.run_with_samples(data, _from_u(u), key=k, top_k=len(u),
                                           return_logprobs=True)
        u = _to_u(out)                      # (returned sorted by likelihood)
        lnp = np.asarray(plx_prior.log_prob(u[:, 6]), float)
        return out, u, np.asarray(out.ln_likelihood, float) + lnp

    k1, k2 = jax.random.split(key)
    _, x, lnpost = evaluate(x, k1)

    # proposal density: equal mixture over chains of equal mixtures over centres
    lq = np.empty((num_chains, len(x)))
    for c in range(num_chains):
        Linv = np.linalg.inv(Ls[c])
        norm = -np.log(np.diag(Ls[c])).sum() - 0.5 * d * np.log(2 * np.pi) - np.log(n_cen)
        for i in range(0, len(x), 5000):
            dd = _wrap_diff(x[i:i + 5000, None, :] - cen[c][None])
            lq[c, i:i + 5000] = logsumexp(-0.5 * ((dd @ Linv.T) ** 2).sum(-1), axis=1) + norm
    logw = lnpost - (logsumexp(lq, axis=0) - np.log(num_chains))
    ok = np.isfinite(logw)
    x, logw = x[ok], logw[ok]
    v = np.exp(logw - logw.max())
    ess = float(v.sum() ** 2 / (v ** 2).sum())
    out, _, _ = evaluate(x[_systematic(v, n_draws, rng)], k2)
    return out, ess


def fit_joint(
    res: Fit,
    rv_t_mjd: np.ndarray,
    rv_ms: np.ndarray,
    rv_err_ms: float | np.ndarray,
    n_draws: int = 4000,
    seed: int = 0,
    min_ess: float = 150,
    num_chains: int = 16,
    num_warmup: int = 1500,
    sigma_vsys_kms: float = 100.0,
    verbose: bool = True,
    correct: bool = True,
) -> Fit:
    """Fit the astrometry of ``res`` and stellar RVs together.

    The RV semi-amplitude is tied to the astrometric orbit (dark companion),
    so the RVs also choose between an orbit and its mirror. One systemic
    velocity is fitted with a wide Gaussian prior.

    Parameters
    ----------
    res
        Astrometric fit from :func:`fit`.
    rv_t_mjd, rv_ms, rv_err_ms
        RV times (MJD), values and errors [m/s]. The error may be a scalar.
        Any constant offset in the values is absorbed.
    n_draws
        Posterior draws to return.
    seed
        Seed of all random numbers.
    min_ess
        Effective sample size required of the reweighting stage, and of the
        chain-importance stage.
    num_chains, num_warmup
        NUTS settings.
    sigma_vsys_kms
        Width of the Gaussian prior on the systemic velocity [km/s].
    verbose
        Print progress.
    correct
        Run the chain-importance stage when the NUTS chains disagree.

    Returns
    -------
    Fit
        With ``kind="joint"``. Check ``info["converged"]``. ``info["sampler"]``
        is one of:

        ``"reweighted"``
            At least ``min_ess`` astrometric draws (with mirrors) stayed
            effective under the RV likelihood and were resampled. The
            posterior is broad; NUTS would not mix across it.
        ``"NUTS"``
            The RVs narrowed the posterior. Chains were started from
            astrometric draws picked by a tempered RV likelihood, and they
            agree (``r_hat < 1.05``) or could not be corrected.
        ``"NUTS + importance"``
            The chains sat in separate modes, which NUTS can neither move
            between nor weigh. They were used as an importance-sampling
            proposal and the draws reweighted by the exact joint posterior.

        Other keys: ``ess``, ``n_rv``, ``ess_reweighted``, and for the NUTS
        stages ``r_hat``, ``n_chains`` and ``ess_chain_importance``.

    Warns
    -----
    UserWarning
        If neither NUTS nor the chain-importance stage converged (the NUTS
        draws are returned), or if the prior is not flat in the sampled
        parameters, in which case the chain-importance stage is skipped (its
        weights assume a log-uniform period and uniform eccentricity, phase,
        ``cos i`` and angles).
    """
    rv_t_mjd, rv_ms = np.asarray(rv_t_mjd, float), np.asarray(rv_ms, float)
    if rv_t_mjd.shape != rv_ms.shape or rv_ms.ndim != 1:
        raise ValueError("rv_t_mjd and rv_ms must be 1-D arrays of the same length")
    if res.kind != "astrometry":
        raise ValueError("res must be an astrometric fit from rsvps.fit")
    rv_err = np.broadcast_to(np.asarray(rv_err_ms, float), rv_ms.shape).copy()
    rng = np.random.default_rng(seed)

    # RV likelihood of every astrometric draw and its mirror, offset marginalised
    s0 = res.samples.wrap_angles()
    el0 = orbits.elements(s0)
    pred = orbits.predict_rv(el0, rv_t_mjd, res.ref_epoch_mjd, mirror=False)
    pred = np.stack([pred, -pred], axis=1).reshape(-1, len(rv_t_mjd))   # orig, mirror, ...
    iv = 1.0 / rv_err ** 2
    r = rv_ms[None, :] - pred
    r = r - (r * iv).sum(1, keepdims=True) / iv.sum()
    logw = -0.5 * (r ** 2 * iv).sum(1)
    w = np.exp(logw - logw.max())
    ess_rw = float(w.sum() ** 2 / (w ** 2).sum())
    if verbose:
        print(f"{len(rv_ms)} RVs: {ess_rw:.0f} of {len(w)} astrometric draws "
              "(with mirrors) remain effective")

    both = s0.with_astrometric_mirror()
    if ess_rw >= min_ess:
        # a broad posterior: the reweighted astrometric draws are already a
        # fair sample of the joint posterior, and NUTS would not mix across it
        info = dict(sampler="reweighted", ess=ess_rw, ess_reweighted=ess_rw,
                    n_rv=len(rv_ms), converged=True)
        return Fit(both[_systematic(w, n_draws, rng)], None, None, None, res.tab,
                   res.ref_epoch_mjd, info, kind="joint")

    model = harv.JointModel.for_rv_and_gaia(
        components={"rv": harv.RVModel(parameterization=hm.StandardRV()),
                    "astrom": res.model})
    prior = harv.HarvPrior(
        nonlinear_priors=res.prior.nonlinear_priors,
        linear_priors={"rv.v_sys": harv.QD(dist.Normal(0.0, 1e3 * float(sigma_vsys_kms)), "m/s"),
                       **{f"astrom.{k}": v for k, v in res.prior.linear_priors.items()}})

    def joint_data(ref):
        rv_data = harv.RVData(time=Q(rv_t_mjd - ref, "day"), rv=Q(rv_ms, "m/s"),
                              rv_err=Q(rv_err, "m/s"), time_ref=Q(0.0, "day"))
        return harv.SourceData(rv=rv_data, astrom=make_data(res.tab, ref),
                               time_ref=Q(0.0, "day"))

    # harv's periastron phase lives on [0, 1) and NUTS cannot step across the
    # ends, so move the reference epoch to put the likely phases near 0.5
    P2, tp2 = np.repeat(el0["P_day"], 2), np.repeat(el0["tperi"], 2)
    k = _systematic(w, 400, rng)
    cands = (tp2[k] - 0.5 * P2[k])[:60]
    spread = [np.mean(np.abs(((tp2[k] - d) / P2[k]) % 1.0 - 0.5)) for d in cands]
    shift = float(cands[int(np.argmin(spread))])
    ref = res.ref_epoch_mjd + shift
    data = joint_data(ref)

    # chains start from astrometric draws picked in proportion to a tempered RV
    # likelihood, so that they spread over every region the RVs allow
    old = both.nonlinear["phase_peri"]
    both = eqx.tree_at(lambda x: x.nonlinear["phase_peri"], both,
                       Q(((tp2 - shift) / P2) % 1.0, str(old.unit)))
    init = both[_systematic(_tempered(logw, 2 * num_chains), num_chains, rng)]
    samples, info = _nuts(prior, model, data, init, n_draws, jax.random.key(seed),
                          num_warmup, verbose, warn=not correct)
    info.update(n_rv=len(rv_ms), ess_reweighted=ess_rw, converged=info["r_hat"] < 1.05)
    if correct and not info["converged"]:
        if not _flat_in_u(prior):
            warnings.warn(f"not converged: NUTS r_hat = {info['r_hat']:.2f}. The "
                          "importance correction needs a log-uniform period prior and "
                          "uniform priors on the other sampled parameters, so it was "
                          "skipped; returning the NUTS draws", stacklevel=2)
            return Fit(samples, data, prior, model, res.tab, ref, info, kind="joint")
        # the chains sit in separate modes, which NUTS cannot weigh against each
        # other: importance-sample the joint posterior with the chains as proposal
        is_samples, ess = _chain_importance(prior, model, data, samples, num_chains,
                                            n_draws, rng, jax.random.key(seed + 1))
        if verbose:
            print(f"importance sampling with the NUTS chains as proposal: ESS = {ess:.0f}")
        info.update(ess_chain_importance=ess)
        if ess >= min_ess:
            info.update(sampler="NUTS + importance", ess=ess, converged=True)
            samples = is_samples
        else:
            warnings.warn(f"not converged: NUTS r_hat = {info['r_hat']:.2f}, and "
                          f"importance sampling from its chains reached ESS {ess:.0f} "
                          f"< {min_ess}; returning the NUTS draws", stacklevel=2)
    return Fit(samples, data, prior, model, res.tab, ref, info, kind="joint")
