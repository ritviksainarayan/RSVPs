# Method

The equations behind `SolutionDesign` and `fit_joint`. For the ideas in words see
[Concepts](concepts.md).

## Setting

The astrometric fit gives \(S\) equally weighted posterior draws, counting each draw and its
mirror (typically \(S = 8000\)). The stellar RV depends on five parameters,

\[
\mathbf u = (\ln P,\ e,\ M_0,\ \omega,\ \ln K),\qquad
v(t;\mathbf u) = K\left[\cos(\omega + f(t)) + e\cos\omega\right],
\]

where \(f\) is the true anomaly and \(M_0\) the mean anomaly at the midpoint \(t_{\rm mid}\) of
the candidate dates, so that \(M(t) = M_0 + 2\pi (t - t_{\rm mid})/P\). Referring the phase to
the middle of the window, not to periastron, keeps the dependence of the curve on \(P\) nearly
linear over the window.

A schedule is a set \(D = \{t_1,\dots,t_n\}\) of candidate dates. The data are

\[
y_i = v(t_i;\mathbf u) + \gamma + \epsilon_i,\qquad \epsilon_i \sim \mathcal N(0, \sigma^2),
\]

with one unknown offset \(\gamma\) and a common uncertainty \(\sigma\).

The parameters of interest are \(\mathbf q = (\ln P,\ e,\ \ln m_2)\), with tolerance
\(\boldsymbol\tau\) (default \(0.10, 0.05, 0.15\)).

## Why the sample-based information gain saturates

The nested Monte Carlo estimate of the expected information gain,

\[
\hat I(D) = \frac1M\sum_{m=1}^{M}\left[\ln p(\mathbf y_m\,|\,s_m)
- \ln\frac1S\sum_{s=1}^{S} p(\mathbf y_m\,|\,s)\right],
\]

cannot exceed \(\ln S\). When \(K \gg \sigma\) the curves of different draws differ by many
\(\sigma\) on almost any pair of dates, the inner sum is dominated by the generating draw, and
\(\hat I \rightarrow \ln S\) for every schedule. Representing the ridge the RVs leave by draws
alone would need of order \((K/\sigma)^5\) of them.

## Local linear mixture

For draw \(s\) the curve is linearised,

\[
v(t;\mathbf u_s + \delta\mathbf u) \simeq f_s(t) + \mathbf J_s(t)^{\mathsf T}\delta\mathbf u,
\]

with central finite differences (step \(10^{-4}\)) for \(\mathbf J_s\), except
\(\partial v/\partial\ln K = v\). The nearby orbits allowed by the astrometry are described by
\(\delta\mathbf u \sim \mathcal N(\mathbf 0, \mathbf C_s)\) with

\[
\mathbf C_s = \frac{h^2}{k}\sum_{j\in{\rm nn}_k(s)}(\mathbf u_j - \mathbf u_s)(\mathbf u_j - \mathbf u_s)^{\mathsf T},
\]

the second moment of the \(k\) nearest neighbours (found in \(\mathbf u\) scaled by the posterior
standard deviation of each coordinate, angles wrapped). This is an adaptive kernel density
estimate of the astrometric posterior; \(h\) is its bandwidth factor. Defaults: \(k = 64\),
\(h = 0.7\), and a random subset of \(C = 2000\) draws as components.

With \(\mathbf C_s = \mathbf L_s\mathbf L_s^{\mathsf T}\) and a wide prior
\(\gamma \sim \mathcal N(0, g^2)\), \(g = 10^4\) m/s, the data for component \(s\) are

\[
\mathbf y = \mathbf f_s + \mathbf B_s\mathbf z + \boldsymbol\epsilon,\qquad
\mathbf B_s = \left[\ \mathbf J_s\mathbf L_s\ \ \ g\mathbf 1\ \right],\qquad
\mathbf z \sim \mathcal N(\mathbf 0, \mathbf I_6),
\]

so the predictive distribution of the RVs is the equal-weight mixture

\[
p(\mathbf y\,|\,D) = \frac1C\sum_{s=1}^{C}\mathcal N\!\left(\mathbf y;\ \mathbf f_s,\ \sigma^2\mathbf I + \mathbf B_s\mathbf B_s^{\mathsf T}\right).
\]

## Posterior in closed form

With \(\mathbf r_s = \mathbf y - \mathbf f_s\) and the \(6\times 6\) matrix
\(\mathbf W_s = \mathbf I + \mathbf B_s^{\mathsf T}\mathbf B_s/\sigma^2\),

\[
\ln p(\mathbf y\,|\,s) = -\frac12\left[\frac{\mathbf r_s^{\mathsf T}\mathbf r_s}{\sigma^2}
- \frac{\mathbf r_s^{\mathsf T}\mathbf B_s\mathbf W_s^{-1}\mathbf B_s^{\mathsf T}\mathbf r_s}{\sigma^4}
+ \ln\det\mathbf W_s\right] + {\rm const},
\]

\[
\mathbf z\,|\,\mathbf y, s \sim \mathcal N\!\left(\mathbf W_s^{-1}\mathbf B_s^{\mathsf T}\mathbf r_s/\sigma^2,\ \mathbf W_s^{-1}\right),
\]

and the component weights are \(w_s(\mathbf y) \propto p(\mathbf y\,|\,s)\). This is the matrix
inversion lemma applied to the \(n\times n\) covariance, so the cost per component is a
\(6\times 6\) solve whatever the number of dates.

The parameters of interest respond linearly too, \(\delta\mathbf q = \mathbf G_s\,\delta\mathbf u\),
with \(\delta\ln P\) and \(\delta e\) read off directly and

\[
\delta\ln m_2 \simeq \delta\ln K + \tfrac13\,\delta\ln P - \frac{e}{1-e^2}\,\delta e,
\]

from \(m_2\sin i \propto K P^{1/3}(1-e^2)^{1/2}\) at fixed inclination and total mass.

## Criterion

For a true solution \(\mathbf q^\ast\) and data \(\mathbf y\),

\[
p_{\rm pin}(\mathbf y, \mathbf q^\ast) = \sum_s w_s(\mathbf y)\prod_{i=1}^{3}
\Pr\!\left(|q_i - q_i^\ast| < \tau_i\ \middle|\ \mathbf y, s\right),
\]

each factor a difference of two normal distribution functions (correlations between the three
parameters within a component are ignored). The two reported numbers are

\[
P_{\rm pin}(D) = \mathrm E\left[p_{\rm pin}\right],\qquad
U(D) = \mathrm E\left[\log_2 p_{\rm pin}\right] - \mathrm E\left[\log_2 p_{\rm pin}^{(0)}\right],
\]

where \(p_{\rm pin}^{(0)}\) is the value with no RVs. `score` returns \((U, P_{\rm pin})\);
`choose` maximises \(U\).

The expectations are averages over \(M = 300\) pseudo-truths. Each is drawn **from the mixture
itself**: a component \(s_m\) and \(\mathbf z_m \sim \mathcal N(\mathbf 0, \mathbf I_5)\) give
the true curve \(\mathbf f_{s_m} + \mathbf J_{s_m}\mathbf L_{s_m}\mathbf z_m\) and the true
parameters \(\mathbf q_{s_m} + \mathbf G_{s_m}\mathbf L_{s_m}\mathbf z_m\). This keeps the
criterion self-consistent. Simulating from the exact curve of a draw instead makes the
linearised components reject the truth once \(n\) is large, and \(U\) then falls as dates are
added. The same pseudo-truths and noise are used for every schedule. \(p_{\rm pin}\) is floored
at \(10^{-6}\) inside the logarithm.

## Search

Greedy: the first two dates jointly over pairs of 30 evenly spaced candidates; further dates one
at a time; one pass of coordinate exchange. All dates distinct, with an optional minimum
separation.

## The quick posterior

Components are sampled with probability \(w_s(\mathbf y)\), then \(\mathbf z\) from its Gaussian
conditional. `SolutionDesign.posterior` does this.

## Joint sampler

1. The astrometric draws and mirrors are weighted by the RV likelihood with the offset
   marginalised (flat prior). If the effective sample size is at least 150 they are resampled.
2. Otherwise 16 NUTS chains are started from draws selected with a tempered RV likelihood (the
   largest exponent \(\beta \le 1\) for which the weights \(w^\beta\) have an effective sample
   size of twice the number of chains).
3. If \(\hat R > 1.05\), the chains become an importance-sampling proposal: per chain, a kernel
   density estimate on 100 of its draws, with Gaussian kernels of that chain's covariance scaled
   by Silverman's factor; the chains mixed equally. \(10^5\) proposal draws are weighted by the
   joint posterior, marginalised analytically over the linear parameters, divided by the
   proposal density, and resampled.

The proposal lives in \((\ln P, e, \phi, \cos i, \omega, \Omega, \varpi)\). The prior is flat in
the first six; the parallax \(\varpi\) has a half-normal prior and is sampled, not marginalised,
because \(K \propto a_0/\varpi\) ties it to the RVs.

## Defaults

| Quantity | Value |
|---|---|
| mixture components \(C\) | 2000 |
| neighbours \(k\), bandwidth factor \(h\) | 64, 0.7 |
| pseudo-truths \(M\) | 300 |
| tolerance on \((\ln P, e, \ln m_2)\) | 0.10, 0.05, 0.15 |
| offset prior width \(g\) | \(10^4\) m/s |
| pair search | 30 evenly spaced candidates |
| coordinate-exchange passes | 1 |
| reweighting threshold | ESS 150 |
| NUTS | 16 chains, 1500 warm-up steps |
| chain proposal | 100 centres per chain, \(10^5\) draws |
