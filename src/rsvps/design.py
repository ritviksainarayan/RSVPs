"""Choosing RV dates from the posterior of an astrometric orbit fit.

The main tool is :class:`SolutionDesign`. It scores any set of dates by how
well RVs taken on them would pin down the orbit, and searches for the best set
among the dates on which the target is observable.

Also here, for reference and comparison, is the usual sample-based expected
information gain (:func:`mutual_information`, :func:`greedy_epochs`). It
saturates when the RV precision is much better than the RV semi-amplitude and
then cannot rank schedules; see the documentation page *Concepts*.

The systemic velocity is unknown and is marginalised throughout, so
information comes only from RV *differences* between dates.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr

from .orbits import kepler_rv

if TYPE_CHECKING:
    from .fitting import Fit

__all__ = [
    "DEFAULT_TOL",
    "SolutionDesign",
    "even_epochs",
    "greedy_epochs",
    "mutual_information",
    "shrinkage",
    "width",
    "wquantile",
]

DEFAULT_TOL: dict[str, float] = dict(P_day=0.10, e=0.05, m2_mjup=0.15)
"""Default tolerance: 10% in period, 0.05 in eccentricity (absolute) and 15%
in companion mass. Two solutions closer than this count as the same one."""


def even_epochs(cand: Sequence[int] | np.ndarray, n_epochs: int) -> list[int]:
    """``n_epochs`` candidates spread evenly over the candidate list: the
    baseline schedule to compare a design against."""
    cand = np.asarray(cand)
    if n_epochs > len(cand):
        raise ValueError(f"only {len(cand)} candidate dates for {n_epochs} epochs")
    return [int(c) for c in cand[np.linspace(0, len(cand) - 1, n_epochs).astype(int)]]


# ---------------------------------------------------------------------------
# design for pinning down the solution (non-saturating, tolerance-aware)
# ---------------------------------------------------------------------------
class SolutionDesign:
    """Choose RV dates that pin down the orbital solution to within a
    tolerance on period, eccentricity and companion mass.

    Every posterior draw *s* stands for the orbits around it: its RV curve
    ``f_s`` plus a linear response ``J_s`` to changes of
    ``u = (ln P, e, M0, omega, ln K)``, with ``u`` spread by a local covariance
    of the astrometric posterior (from the draw's nearest neighbours). The
    predictive distribution of the RVs is then a mixture of Gaussians,
    ``N(f_s, sigma^2 I + J_s C_s J_s^T)``, and so is the posterior after any
    set of dates. Nothing saturates, and the thin ridges of orbits that
    precise RVs leave between the draws are followed.

    A pseudo-truth is drawn from that mixture, its RVs are simulated, and the
    score is the posterior probability that lands within ``tol`` of the truth.

    Parameters
    ----------
    params
        Parameter table of the astrometric posterior *with mirrors*, one row
        per RV curve: ``Fit.param_table(m1, m1_err)`` of an astrometric fit.
        The columns used are ``P_day``, ``e``, ``tperi_mjd``, ``omega_deg``,
        ``K_ms`` and ``m2_mjup``.
    t_mjd
        Date grid (MJD), shape ``(T,)``. Dates are referred to by their index
        in this grid.
    cand
        Grid indices of the candidate dates (those on which the target can be
        observed), e.g. from :func:`rsvps.observability.candidate_dates`.
    sigma
        RV uncertainty per measurement [m/s], the same for all.
    tol
        Tolerance on ``P_day`` and ``m2_mjup`` (fractional) and ``e``
        (absolute). Defaults to :data:`DEFAULT_TOL`.
    n_comp
        Mixture components: a random subset of the rows of ``params``.
    n_mc
        Pseudo-truths averaged over.
    n_neigh
        Nearest neighbours behind each local covariance.
    h
        Bandwidth factor of the local covariance.
    seed
        Seed of the component choice, pseudo-truths and noise. The same
        pseudo-truths and noise are used for every schedule, so differences
        between schedules are not blurred by Monte Carlo noise.

    Attributes
    ----------
    prior_prob : float
        P(pinned) with no RVs at all, from the mixture model.
    sample_prior_prob : float
        The same from counting draws, as a check on the model.
    t_mid : float
        Midpoint of the candidate dates (MJD); the phase ``M0`` is defined
        there.
    tol : numpy.ndarray
        Tolerance on ``(ln P, e, ln m2)``.

    Notes
    -----
    Setting up takes about 10 s for 8000 rows and 2000 components, one score
    about 0.1 s, and a 10-date :meth:`choose` a few minutes.

    P(pinned) is an average over the orbits the star could have. Use it to
    rank schedules and to judge whether a campaign can work at all
    (:meth:`ceiling`); it is not a calibrated probability for one star.

    Examples
    --------
    >>> sd = SolutionDesign.from_fit(res, t, cand, m1=1.0, sigma=5.0)  # doctest: +SKIP
    >>> chosen, hist = sd.choose(10)                                    # doctest: +SKIP
    >>> sd.score(chosen), sd.ceiling()                                  # doctest: +SKIP
    """

    quantities: tuple[str, ...] = ("P_day", "e", "m2_mjup")
    """The parameters the tolerance applies to."""

    def __init__(
        self,
        params: pd.DataFrame,
        t_mjd: np.ndarray,
        cand: Sequence[int] | np.ndarray,
        sigma: float = 5.0,
        tol: Mapping[str, float] | None = None,
        n_comp: int = 2000,
        n_mc: int = 300,
        n_neigh: int = 64,
        h: float = 0.7,
        seed: int = 1,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.t, self.cand, self.sigma = np.asarray(t_mjd, float), np.asarray(cand), float(sigma)
        if len(self.cand) < 2:
            raise ValueError(f"only {len(self.cand)} candidate dates; at least 2 are needed")
        if len(params) <= n_neigh:
            raise ValueError(f"params has {len(params)} rows; more than n_neigh = {n_neigh} are needed")
        tol = dict(DEFAULT_TOL) if tol is None else dict(tol)
        self.tol = np.array([tol[c] for c in self.quantities])
        tc = self.t[self.cand]
        self.t_mid = 0.5 * (tc.min() + tc.max())
        trel = self.t - self.t_mid

        P = params["P_day"].to_numpy(float)
        e = params["e"].to_numpy(float)
        u = np.column_stack([np.log(P), e,
                             (2 * np.pi * (self.t_mid - params["tperi_mjd"].to_numpy(float)) / P) % (2 * np.pi),
                             np.radians(params["omega_deg"].to_numpy(float)),
                             np.log(params["K_ms"].to_numpy(float))])
        q = np.column_stack([np.log(P), e, np.log(params["m2_mjup"].to_numpy(float))])
        S = len(u)

        def wrap(d):
            d[..., 2:4] = (d[..., 2:4] + np.pi) % (2 * np.pi) - np.pi
            return d

        # components: a random subset of the draws, each with the second moment
        # of its nearest neighbours (among all draws) as local covariance
        comp = rng.choice(S, min(n_comp, S), replace=False)
        scale = np.array([u[:, 0].std(), u[:, 1].std(), 1.8, 1.8, u[:, 4].std()])
        L = np.empty((len(comp), 5, 5))
        for i0 in range(0, len(comp), 250):
            d = wrap(u[None, :, :] - u[comp[i0:i0 + 250], None, :])          # (b, S, 5)
            nn = np.argpartition(((d / scale) ** 2).sum(-1), n_neigh, axis=1)[:, 1:n_neigh + 1]
            dn = np.take_along_axis(d, nn[:, :, None], axis=1)
            C = h ** 2 * np.einsum("bki,bkj->bij", dn, dn) / n_neigh
            L[i0:i0 + 250] = np.linalg.cholesky(C + 1e-12 * np.eye(5))
        uc = u[comp]
        self.f = kepler_rv(*uc.T, trel)                                       # (C, T)

        # response of the curve to u (central differences; d/dlnK is the curve)
        J = np.empty(self.f.shape + (5,))
        for j, step in enumerate((1e-4, 1e-4, 1e-4, 1e-4)):
            up, dn_ = uc.copy(), uc.copy()
            up[:, j] += step
            dn_[:, j] -= step
            if j == 1:
                up[:, 1], dn_[:, 1] = np.clip(up[:, 1], 0, 0.995), np.clip(dn_[:, 1], 0, 0.995)
            J[:, :, j] = (kepler_rv(*up.T, trel) - kepler_rv(*dn_.T, trel)) / (up[:, j] - dn_[:, j])[:, None]
        J[:, :, 4] = self.f
        self.B = J @ L                                                        # (C, T, 5)

        # parameters of interest respond linearly too: ln m2 ~ ln K + ln P / 3 + ln sqrt(1 - e^2)
        G = np.zeros((len(comp), 3, 5))
        G[:, 0, 0] = 1.0
        G[:, 1, 1] = 1.0
        G[:, 2, 0], G[:, 2, 1], G[:, 2, 4] = 1 / 3, -uc[:, 1] / (1 - uc[:, 1] ** 2), 1.0
        self.Gz = G @ L                                                       # (C, 3, 5)
        self.qc = q[comp]

        # pseudo-truths drawn from the mixture itself (a component and a point of
        # its local model), so that the model is exact for them, and common noise
        M = min(n_mc, len(comp))
        cm = rng.choice(len(comp), M, replace=False)
        zt = rng.standard_normal((M, 5))
        self.q_true = self.qc[cm] + np.einsum("mqi,mi->mq", self.Gz[cm], zt)
        self.truth_rv = self.f[cm] + np.einsum("mti,mi->mt", self.B[cm], zt)
        self.z = rng.standard_normal((M, len(self.t)))
        self.sample_prior_prob = float((np.abs(q[None] - q[comp[cm], None]) < self.tol).all(-1).mean())
        self._base, self.prior_prob = self._score(np.array([], int))

    @classmethod
    def from_fit(
        cls,
        fit: Fit,
        t_mjd: np.ndarray,
        cand: Sequence[int] | np.ndarray,
        m1: float = 1.0,
        m1_err: float = 0.05,
        **kwargs,
    ) -> SolutionDesign:
        """Build the design from an astrometric :class:`rsvps.Fit`.

        Parameters
        ----------
        fit
            Result of :func:`rsvps.fit`.
        t_mjd, cand
            Date grid and candidate indices, as in the constructor.
        m1, m1_err
            Primary mass and its uncertainty [Msun], used for the companion
            mass.
        **kwargs
            Passed to the constructor (``sigma``, ``tol``, ...).
        """
        return cls(fit.param_table(m1, m1_err, mirror=True), t_mjd, cand, **kwargs)

    def _score(self, ix: np.ndarray) -> tuple[float, float]:
        n, g, s2 = len(ix), 1e4, self.sigma ** 2      # g: offset marginalised (wide Gaussian) [m/s]
        C, M = len(self.f), len(self.q_true)
        if n:
            y = self.truth_rv[:, ix] + self.sigma * self.z[:, ix]             # (M, n)
            f = self.f[:, ix]
            B = np.concatenate([self.B[:, ix, :], np.full((C, n, 1), g)], axis=2)
            Winv = np.linalg.inv(np.eye(6) + np.einsum("cni,cnj->cij", B, B) / s2)
            # residual r = y - f_c enters only through |r|^2 and B^T r
            r2 = (y ** 2).sum(1)[:, None] - 2 * y @ f.T + (f ** 2).sum(1)[None, :]
            Br = (y @ B.transpose(0, 2, 1).reshape(C * 6, n).T).reshape(M, C, 6) \
                - np.einsum("cn,cni->ci", f, B)[None]
            Br = Br.transpose(1, 0, 2)                                        # (C, M, 6)
            H = np.concatenate([Winv, np.einsum("cqi,cij->cjq", self.Gz, Winv[:, :5, :])], axis=2) / s2
            out = Br @ H                                                      # (C, M, 6 + 3)
            logp = -0.5 * ((r2 - (Br * out[..., :6]).sum(-1).T) / s2) + 0.5 * np.linalg.slogdet(Winv)[1][None, :]
            w = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
            qm = self.qc[None] + out[..., 6:].transpose(1, 0, 2)
            qsd = np.sqrt(np.einsum("cqi,cij,cqj->cq", self.Gz, Winv[:, :5, :5], self.Gz))
        else:
            w = np.full((M, C), 1.0 / C)
            qm = np.broadcast_to(self.qc[None], (M, C, 3))
            qsd = np.sqrt((self.Gz ** 2).sum(-1))
        qsd = np.maximum(qsd, 1e-9)[None]
        d = self.q_true[:, None, :] - qm
        pin = np.prod(ndtr((d + self.tol) / qsd) - ndtr((d - self.tol) / qsd), axis=-1)
        p = (w * pin).sum(1)
        return float(np.log2(np.maximum(p, 1e-6)).mean()), float(p.mean())

    def score(self, epochs: Sequence[int] | np.ndarray) -> tuple[float, float]:
        """Score RVs taken on grid indices ``epochs``.

        Returns
        -------
        bits : float
            Mean log2 gain, over the astrometry alone, of the posterior
            probability within tolerance of the truth. This is what
            :meth:`choose` maximises: the logarithm punishes schedules that
            sometimes leave a wrong solution alive.
        prob : float
            P(pinned): that probability itself, averaged over pseudo-truths.
        """
        b, p = self._score(np.asarray(epochs, int))
        return b - self._base, p

    def ceiling(self) -> tuple[float, float]:
        """Score with an RV on every candidate date: the best this window and
        this RV precision can do. If it is low, no choice of dates will pin
        the orbit; lengthen the campaign."""
        return self.score(self.cand)

    def choose(
        self,
        n_epochs: int,
        existing: Sequence[int] = (),
        n_pair: int = 30,
        n_refine: int = 1,
        min_sep_days: float = 0.0,
        verbose: bool = False,
    ) -> tuple[list[int], list[tuple[float, float]]]:
        """Search for the best ``n_epochs`` distinct dates.

        The first two dates are chosen jointly (one RV alone carries no
        information when the offset is unknown) by exhaustive search over
        pairs of ``n_pair`` evenly spaced candidates. Further dates are added
        one at a time, each maximising the score given those already chosen.
        Then ``n_refine`` passes of coordinate exchange replace each date in
        turn by the candidate that scores best with the others held fixed.

        Parameters
        ----------
        n_epochs
            Number of dates to choose.
        existing
            Grid indices of dates already fixed; the new dates are chosen
            around them and they are not returned.
        n_pair
            Candidates in the pair search.
        n_refine
            Coordinate-exchange passes.
        min_sep_days
            Minimum separation between any two dates.
        verbose
            Print the score after each pick.

        Returns
        -------
        chosen : list of int
            The new grid indices, sorted.
        hist : list of (bits, prob)
            Score after each greedy pick; the last entry is the refined total.
        """
        cand = self.cand
        if len(set(cand.tolist()) - set(existing)) < n_epochs:
            raise ValueError(f"only {len(set(cand.tolist()) - set(existing))} free candidate "
                             f"dates for {n_epochs} distinct epochs")

        def free(others):
            ok = ~np.isin(cand, list(others))
            if min_sep_days > 0 and len(others):
                ok &= (np.abs(self.t[cand][:, None] - self.t[list(others)][None, :]) >= min_sep_days).all(1)
            return ok

        chosen, hist = list(existing), []
        if len(chosen) == 0:
            sub = cand[np.linspace(0, len(cand) - 1, min(n_pair, len(cand))).astype(int)]
            best, pair = -np.inf, None
            for a in range(len(sub)):
                for b in range(a + 1, len(sub)):
                    if abs(self.t[sub[a]] - self.t[sub[b]]) < min_sep_days:
                        continue
                    sc = self.score([sub[a], sub[b]])[0]
                    if sc > best:
                        best, pair = sc, [int(sub[a]), int(sub[b])]
            if pair is None:
                raise ValueError(f"no two candidate dates are {min_sep_days} d apart")
            chosen += pair
            hist += [self.score(chosen[:1]), self.score(chosen)]
        while len(chosen) < len(existing) + n_epochs:
            ok = free(chosen)
            if not ok.any():
                raise ValueError(f"no candidate date left at least {min_sep_days} d from the "
                                 f"{len(chosen)} already chosen")
            val = np.array([self.score(chosen + [c])[0] if o else -np.inf for c, o in zip(cand, ok, strict=True)])
            chosen.append(int(cand[np.argmax(val)]))
            hist.append(self.score(chosen))
            if verbose:
                print(f"  {len(chosen)} dates: {hist[-1][0]:.2f} bits, P(pinned) = {hist[-1][1]:.3f}")
        chosen = chosen[:len(existing) + n_epochs]
        n0, best = len(existing), self.score(chosen)[0]
        for _ in range(n_refine):
            improved = False
            for pos in range(n0, len(chosen)):
                others = chosen[:pos] + chosen[pos + 1:]
                ok = free(others)
                val = np.array([self.score(others + [c])[0] if o else -np.inf for c, o in zip(cand, ok, strict=True)])
                if val.max() > best + 1e-6:
                    chosen[pos], best, improved = int(cand[np.argmax(val)]), val.max(), True
            if not improved:
                break
        hist[-1] = self.score(chosen)
        return sorted(chosen[n0:]), hist

    def posterior(
        self,
        epochs: Sequence[int] | np.ndarray,
        rv_obs: np.ndarray,
        n: int = 4000,
        seed: int = 0,
    ) -> tuple[dict[str, np.ndarray], float]:
        """Fast stand-in for the joint fit.

        Draws of ``P_day``, ``e`` and ``m2_mjup`` from the mixture posterior
        given measured RVs. It takes milliseconds and is useful for trying
        many schedules; it is not a substitute for :func:`rsvps.fit_joint`.

        Parameters
        ----------
        epochs
            Grid indices of the measurements.
        rv_obs
            Measured RVs [m/s], with any constant offset.
        n
            Draws to return.
        seed
            Seed of the draws.

        Returns
        -------
        draws : dict
            Arrays ``P_day``, ``e``, ``m2_mjup`` of length ``n``.
        n_eff : float
            Effective number of mixture components carrying the weight. A
            value of a few means the result rests on a handful of components
            and is rough.
        """
        rng = np.random.default_rng(seed)
        ix, s2, g = np.asarray(epochs, int), self.sigma ** 2, 1e4
        C = len(self.f)
        B = np.concatenate([self.B[:, ix, :], np.full((C, len(ix), 1), g)], axis=2)
        W = np.eye(6) + np.einsum("cni,cnj->cij", B, B) / s2
        Winv = np.linalg.inv(W)
        R = np.asarray(rv_obs, float)[None, :] - self.f[:, ix]
        Br = np.einsum("cn,cni->ci", R, B)
        zm = np.einsum("cij,cj->ci", Winv, Br) / s2
        logp = -0.5 * (((R ** 2).sum(-1) - (Br * zm).sum(-1)) / s2 + np.linalg.slogdet(W)[1])
        w = np.exp(logp - logsumexp(logp))
        k = rng.choice(C, n, p=w)
        zs = zm[k] + np.einsum("nij,nj->ni", np.linalg.cholesky(Winv)[k], rng.standard_normal((n, 6)))
        q = self.qc[k] + np.einsum("nqi,ni->nq", self.Gz[k], zs[:, :5])
        return dict(P_day=np.exp(q[:, 0]), e=q[:, 1], m2_mjup=np.exp(q[:, 2])), float(1 / (w ** 2).sum())


# ---------------------------------------------------------------------------
# sample-based expected information gain (saturates when K >> sigma)
# ---------------------------------------------------------------------------
def _center(x):
    return x - x.mean(axis=-1, keepdims=True)


def mutual_information(mu: np.ndarray, sigma: float, m_idx: np.ndarray, z: np.ndarray) -> float:
    """Monte Carlo mutual information [bits] between the orbit (which draw is
    true) and RVs at k dates, with an unknown constant offset marginalised.

    Parameters
    ----------
    mu
        Predicted RVs of S equally weighted draws at the k dates, ``(S, k)``.
    sigma
        RV uncertainty [m/s].
    m_idx
        Indices of the draws taken as "true", ``(M,)``.
    z
        Standard-normal noise, ``(M, >= k)``. Pass the same ``m_idx`` and
        ``z`` for every schedule you compare (common random numbers).

    Notes
    -----
    The estimate cannot exceed ``log2(S)``. When ``K >> sigma`` it sits at
    that ceiling for almost any schedule and cannot rank them; use
    :class:`SolutionDesign` instead.
    """
    S, k = mu.shape
    if k < 2:
        return 0.0
    y = mu[m_idx] + sigma * z[:, :k]
    yc, mc = _center(y), _center(mu)
    Q = ((yc ** 2).sum(1)[:, None] - 2 * yc @ mc.T + (mc ** 2).sum(1)[None, :]) / sigma ** 2
    logp = -0.5 * Q                                      # (M, S), constants cancel
    own = logp[np.arange(len(m_idx)), m_idx]
    return float(np.mean(own - (logsumexp(logp, axis=1) - np.log(S))) / np.log(2))


def greedy_epochs(
    rv: np.ndarray,
    cand: Sequence[int] | np.ndarray,
    n_epochs: int = 4,
    sigma: float = 5.0,
    n_mc: int = 400,
    n_pair: int = 80,
    existing: Sequence[int] = (),
    seed: int = 1,
    n_refine: int = 3,
    distinct: bool = True,
) -> tuple[list[int], list[float], np.ndarray]:
    """Greedy maximisation of :func:`mutual_information` over candidate dates.

    Kept for comparison; prefer :meth:`SolutionDesign.choose`.

    Parameters
    ----------
    rv
        Predicted RVs ``(S, T)`` of the draws (with mirrors) on the date grid.
    cand
        Candidate grid indices.
    n_epochs
        Dates to choose.
    sigma
        RV uncertainty [m/s].
    n_mc
        Monte Carlo pseudo-truths.
    n_pair
        Candidates in the joint search for the first two dates.
    existing
        Dates already fixed.
    seed
        Seed of the pseudo-truths and noise.
    n_refine
        Coordinate-ascent passes.
    distinct
        Require every date to be different. Otherwise a date may repeat
        (several RVs on one night).

    Returns
    -------
    chosen : list of int
        The new grid indices.
    bits : list of float
        Cumulative information after each greedy pick; the last entry is the
        refined total.
    gain : numpy.ndarray
        Information gain of each candidate in place of the last pick.
    """
    cand = np.asarray(cand)
    if distinct and len(set(cand.tolist()) - set(existing)) < n_epochs:
        raise ValueError(f"only {len(set(cand.tolist()) - set(existing))} free candidate dates "
                         f"for {n_epochs} distinct epochs")
    rng = np.random.default_rng(seed)
    S = rv.shape[0]
    m_idx = rng.integers(0, S, n_mc)
    z = rng.standard_normal((n_mc, len(existing) + n_epochs))
    chosen, bits = list(existing), []

    def taken(others):
        """Candidates excluded because they are already in `others`."""
        if not distinct:
            return np.zeros(len(cand), bool)
        return np.isin(cand, list(others))

    if len(chosen) == 0:
        sub = cand[np.linspace(0, len(cand) - 1, min(n_pair, len(cand))).astype(int)]
        best, pair = -1, None
        for a in range(len(sub)):
            for b in range(a + 1, len(sub)):
                mi = mutual_information(rv[:, [sub[a], sub[b]]], sigma, m_idx, z)
                if mi > best:
                    best, pair = mi, [sub[a], sub[b]]
        chosen += pair
        bits += [0.0, best]

    def mi(ix):
        return mutual_information(rv[:, ix], sigma, m_idx, z)

    while len(chosen) < len(existing) + n_epochs:
        base = mi(chosen)
        gain = np.array([mi(chosen + [c]) for c in cand]) - base
        gain[taken(chosen)] = -np.inf
        chosen.append(int(cand[np.argmax(gain)]))
        bits.append(base + gain.max())

    # greedy is myopic: refine by re-optimising each new epoch with the others
    # fixed (coordinate ascent) until nothing improves
    n0 = len(existing)
    best = mi(chosen)
    for _ in range(n_refine):
        improved = False
        for pos in range(n0, len(chosen)):
            # try each candidate in place, so every epoch keeps its noise column
            vals = np.array([mi(chosen[:pos] + [c] + chosen[pos + 1:]) for c in cand])
            vals[taken(chosen[:pos] + chosen[pos + 1:])] = -np.inf
            if vals.max() > best + 1e-9:
                chosen[pos] = int(cand[np.argmax(vals)])
                best, improved = vals.max(), True
        if not improved:
            break
    bits[-1] = best

    # information gain of each candidate given all the other chosen epochs
    # (for plotting): drop the last one, add each candidate in its place
    rest = chosen[:-1]
    gain = np.array([mi(rest + [c]) for c in cand]) - mi(rest)
    return [int(c) for c in chosen[n0:]], bits, gain


# ---------------------------------------------------------------------------
# quick checks by reweighting the draws
# ---------------------------------------------------------------------------
def wquantile(x: np.ndarray, w: np.ndarray, q: float | Sequence[float]) -> np.ndarray:
    """Weighted quantiles of ``x`` with weights ``w``."""
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c /= c[-1]
    return np.interp(q, c, x[o])


def width(x: np.ndarray) -> float:
    """Width of the central 68% interval (16th to 84th percentile)."""
    return float(np.diff(np.percentile(x, [16, 84]))[0])


def shrinkage(
    rv: np.ndarray,
    params: pd.DataFrame,
    epochs: Sequence[int],
    sigma: float = 5.0,
    n_trials: int = 100,
    seed: int = 2,
    cols: Sequence[str] = ("P_day", "e", "m2_mjup"),
) -> tuple[dict[str, float], float]:
    """Median 68% interval width of ``cols`` after RVs at ``epochs``, by
    reweighting the draws, over ``n_trials`` pseudo-truths.

    Returns ``(widths, median effective sample size)``. Trust the widths only
    while the effective sample size stays in the hundreds: with precise RVs a
    handful of draws carry all the weight and the widths are meaningless.
    """
    rng = np.random.default_rng(seed)
    mc = _center(rv[:, epochs])
    out: dict[str, list[float]] = {c: [] for c in cols}
    ess = []
    for j in rng.integers(0, rv.shape[0], n_trials):
        y = _center(rv[j, epochs] + sigma * rng.standard_normal(len(epochs)))
        logw = -0.5 * ((y - mc) ** 2).sum(1) / sigma ** 2
        w = np.exp(logw - logw.max())
        w /= w.sum()
        ess.append(1 / (w ** 2).sum())
        for c in cols:
            x = params[c].to_numpy()
            out[c].append(np.diff(wquantile(x, w, [0.16, 0.84]))[0])
    return {c: float(np.median(v)) for c, v in out.items()}, float(np.median(ess))
