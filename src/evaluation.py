"""
Statistical and economic evaluation suite:
  1. Tail-risk backtesting: Kupiec POF (UC), Christoffersen Conditional Coverage (CC),
     Fissler-Ziegel (2016) / Patton-Ziegel-Chen (2019) strictly consistent FZ0 joint VaR-ES loss,
     and Newey-West HAC Diebold-Mariano (1995) predictive accuracy tests.
  2. Multivariate density evaluation: Out-of-sample log predictive score (Student-t / Gaussian).
  3. Portfolio optimization & economic value: Global Minimum Variance (GMV) and Risk-Parity
     out-of-sample portfolios with transaction costs, Sharpe, Sortino, Max Drawdown, Calmar,
     Turnover, and Fleming-Kirby-Ostdiek (2001) utility gain Delta_gamma (bps/year).
"""

from __future__ import annotations
import numpy as np
from scipy import optimize, special, stats


def kupiec_uc_test(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) Proportion of Failures (Unconditional Coverage) likelihood-ratio test."""
    T = len(hits)
    x = int(np.sum(hits))
    p_hat = np.clip(x / T, 1e-10, 1.0 - 1e-10)
    lr = -2.0 * (
        (T - x) * np.log((1.0 - alpha) / (1.0 - p_hat))
        + x * np.log(alpha / p_hat)
    )
    pval = float(1.0 - stats.chi2.cdf(max(lr, 0.0), df=1))
    return float(lr), pval


def christoffersen_cc_test(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    """Christoffersen (1998) Conditional Coverage (UC + Independence) test."""
    lr_uc, _ = kupiec_uc_test(hits, alpha)
    h0 = hits[:-1].astype(int)
    h1 = hits[1:].astype(int)
    n00 = int(np.sum((h0 == 0) & (h1 == 0)))
    n01 = int(np.sum((h0 == 0) & (h1 == 1)))
    n10 = int(np.sum((h0 == 1) & (h1 == 0)))
    n11 = int(np.sum((h0 == 1) & (h1 == 1)))

    pi0 = np.clip(n01 / max(n00 + n01, 1), 1e-10, 1.0 - 1e-10)
    pi1 = np.clip(n11 / max(n10 + n11, 1), 1e-10, 1.0 - 1e-10)
    pi = np.clip((n01 + n11) / max(n00 + n01 + n10 + n11, 1), 1e-10, 1.0 - 1e-10)

    ll_ind = (
        n00 * np.log(1.0 - pi) + n01 * np.log(pi)
        + n10 * np.log(1.0 - pi) + n11 * np.log(pi)
    )
    ll_dep = (
        n00 * np.log(1.0 - pi0) + n01 * np.log(pi0)
        + n10 * np.log(1.0 - pi1) + n11 * np.log(pi1)
    )
    lr_ind = max(-2.0 * (ll_ind - ll_dep), 0.0)
    lr_cc = lr_uc + lr_ind
    pval = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    return float(lr_cc), pval


def fz0_loss_series(
    r: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Patton, Ziegel & Chen (2019) / Fissler & Ziegel (2016) zero-homogeneous
    strictly consistent joint (VaR, ES) scoring function (lower is better):
        FZ0(r, v, e) = -1/(alpha * e) * 1{r <= v} * (v - r) + v / e + log(-e) - 1
    Requires e < 0 (standard for left-tail losses).
    """
    e_safe = np.minimum(es, -0.05)
    hit = (r <= var).astype(float)
    return -(1.0 / (alpha * e_safe)) * hit * (var - r) + (var / e_safe) + np.log(-e_safe) - 1.0


def diebold_mariano_test(
    loss_model: np.ndarray,
    loss_bench: np.ndarray,
    max_lag: int = 5,
) -> tuple[float, float]:
    """
    Diebold-Mariano (1995) test with Newey-West HAC variance.
    Negative DM statistic means `loss_model` has lower (better) average loss than `loss_bench`.
    """
    d = np.asarray(loss_model - loss_bench, dtype=float)
    T = len(d)
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / T)
    var_nw = gamma0
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        g = float(np.dot(dc[lag:], dc[:-lag]) / T)
        var_nw += 2.0 * w * g
    se = np.sqrt(max(var_nw / T, 1e-16))
    dm_stat = d_bar / se
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return float(dm_stat), pval


def normal_var_es(mu: np.ndarray, sigma: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Gaussian VaR and ES."""
    z = stats.norm.ppf(alpha)
    phi = stats.norm.pdf(z)
    var = mu + sigma * z
    es = mu - sigma * (phi / alpha)
    return var, es


def student_t_var_es(
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: np.ndarray | float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form unit-variance Student-t VaR and ES."""
    nu_arr = np.broadcast_to(np.asarray(nu, dtype=float), mu.shape)
    scale = np.sqrt((nu_arr - 2.0) / nu_arr)
    q = stats.t.ppf(alpha, df=nu_arr)
    f = stats.t.pdf(q, df=nu_arr)
    var = mu + sigma * scale * q
    es = mu - sigma * scale * (f / alpha) * ((nu_arr + q ** 2) / (nu_arr - 1.0))
    return var, es


def multivariate_log_score(
    R: np.ndarray,
    mu_fc: np.ndarray,
    cov_fc: np.ndarray,
    nu_fc: np.ndarray | float | None = None,
) -> np.ndarray:
    """Out-of-sample multivariate predictive log-likelihood per day (higher is better)."""
    T, N = R.shape
    ll = np.empty(T)
    for t in range(T):
        e = R[t] - mu_fc[t]
        S = 0.5 * (cov_fc[t] + cov_fc[t].T) + 1e-8 * np.eye(N)
        sign, ld = np.linalg.slogdet(S)
        if sign <= 0:
            ll[t] = -1e4
            continue
        q = float(e @ np.linalg.solve(S, e))
        if nu_fc is None:
            ll[t] = -0.5 * (N * np.log(2.0 * np.pi) + ld + q)
        else:
            nu = float(nu_fc[t]) if np.ndim(nu_fc) > 0 else float(nu_fc)
            ll[t] = (
                special.gammaln(0.5 * (nu + N))
                - special.gammaln(0.5 * nu)
                - 0.5 * N * np.log(np.pi * (nu - 2.0))
                - 0.5 * ld
                - 0.5 * (nu + N) * np.log(1.0 + q / (nu - 2.0))
            )
    return ll


def solve_gmv_weights(cov: np.ndarray, long_only: bool = True) -> np.ndarray:
    """Solve Global Minimum Variance portfolio weights."""
    N = cov.shape[0]
    S = 0.5 * (cov + cov.T) + 1e-7 * np.eye(N)
    if not long_only:
        invS_1 = np.linalg.solve(S, np.ones(N))
        w = invS_1 / np.sum(invS_1)
        return w

    # Long-only simplex-constrained GMV via SLSQP
    w0 = np.ones(N) / N
    res = optimize.minimize(
        lambda w: float(w @ S @ w),
        w0,
        jac=lambda w: 2.0 * (S @ w),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * N,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-10, "maxiter": 100},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def evaluate_portfolio_series(
    R_oos: np.ndarray,
    weights: np.ndarray,
    tc_bps: float = 5.0,
) -> dict[str, float | np.ndarray]:
    """
    Evaluate out-of-sample portfolio performance (daily % returns) net of transaction costs.
    """
    T = len(R_oos)
    gross_r = np.sum(weights * R_oos, axis=1)
    # Daily turnover = sum |w_t - w_{t-1}|
    dw = np.diff(weights, axis=0, prepend=weights[0:1])
    turnover = np.sum(np.abs(dw), axis=1)
    tc_pct = turnover * (tc_bps / 100.0)  # bps -> percentage points (1 bp = 0.01%)
    net_r = gross_r - tc_pct

    ann_ret = float(np.mean(net_r) * 252.0)
    ann_vol = float(np.std(net_r, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / max(ann_vol, 1e-8)

    downside = np.minimum(net_r, 0.0)
    down_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = ann_ret / max(down_vol, 1e-8)

    cum = np.cumprod(1.0 + net_r / 100.0)
    peak = np.maximum.accumulate(cum)
    dd = (cum / peak) - 1.0
    max_dd = float(np.min(dd) * 100.0)  # in %
    calmar = ann_ret / max(abs(max_dd), 1e-8)

    return {
        "net_r": net_r,
        "gross_r": gross_r,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": calmar,
        "avg_turnover": float(np.mean(turnover)),
    }


def fko_utility_gain_bps(
    r_model: np.ndarray,
    r_bench: np.ndarray,
    gamma: float = 6.0,
) -> float:
    """
    Fleming, Kirby & Ostdiek (2001, 2003) annualized economic utility gain Delta_gamma (in bps/yr)
    that a mean-variance investor with relative risk aversion `gamma` would pay to switch
    from `r_bench` to `r_model` (both in daily percentage points).
    """
    rm = r_model / 100.0
    rb = r_bench / 100.0
    u_bench = float(np.mean(rb - 0.5 * gamma * (rb ** 2)))

    def obj(delta_daily):
        adj = rm - delta_daily
        return float(np.mean(adj - 0.5 * gamma * (adj ** 2))) - u_bench

    # Solve for daily fee delta_daily
    try:
        delta_d = optimize.brentq(obj, -0.05, 0.05)
    except ValueError:
        delta_d = float(np.mean(rm - 0.5 * gamma * rm ** 2) - u_bench)
    return float(delta_d * 252.0 * 10000.0)
