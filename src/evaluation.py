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


# ---------------------------------------------------------------------------
# Journal of Forecasting Upgrades:
#   1. Hansen, Lunde & Nason (2011) Model Confidence Set (MCS)
#   2. Bayer & Dimitriadis (2022) Auxiliary ES Regression (ESR) Backtest
#   3. Patton (2011) QLIKE Volatility Loss
#   4. Turnover-Penalized Long-Only GMV Solver
# ---------------------------------------------------------------------------
def qlike_loss_series(realized_var: np.ndarray, forecast_var: np.ndarray) -> np.ndarray:
    """Patton (2011) strictly consistent QLIKE loss: r2/h + log(h)."""
    rv = np.maximum(np.asarray(realized_var, dtype=float), 1e-8)
    fv = np.maximum(np.asarray(forecast_var, dtype=float), 1e-8)
    return rv / fv + np.log(fv)


def bayer_dimitriadis_esr_test(
    r: np.ndarray,
    var: np.ndarray,
    es: np.ndarray,
    alpha: float,
    max_lag: int | None = None,
) -> dict[str, float]:
    """
    Bayer & Dimitriadis (2022, Journal of Financial Econometrics) Auxiliary
    Expected Shortfall Regression (ESR) backtest on the FULL sample t = 1,...,T.

    Uses the strictly consistent / Neyman-orthogonal ES pseudo-outcome:
      Z_t = VaR_t + (1 / alpha) * 1{r_t <= VaR_t} * (r_t - VaR_t)
    which satisfies E_{t-1}[Z_t] = ES_t under correct VaR/ES calibration, and
    regresses Z_t = a + b * ES_t + u_t over ALL T observations, testing
    H0: (a, b) = (0, 1) via a Newey-West HAC joint chi2(2) Wald statistic.
    Also reports the one-parameter intercept-only ES calibration test
    H0: E[Z_t - ES_t] = 0 with Newey-West HAC standard error.
    """
    r = np.asarray(r, dtype=float)
    var = np.asarray(var, dtype=float)
    es = np.asarray(es, dtype=float)
    T = len(r)
    n_exc = int(np.sum(r <= var))
    if T < 30 or n_exc < 5:
        return {"n_exc": n_exc, "esr_stat": float("nan"), "esr_p": float("nan"), "es_bias_p": float("nan")}

    if max_lag is None:
        max_lag = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))

    # Full-sample Neyman-orthogonal pseudo-outcome Z_t
    hit = (r <= var).astype(float)
    Z = var + (1.0 / alpha) * hit * (r - var)

    # 1. Intercept-only ES calibration test: H0: E[Z_t - ES_t] = 0
    diff = Z - es
    d_bar = float(np.mean(diff))
    dc = diff - d_bar
    g0 = float(np.dot(dc, dc) / T)
    lrv = g0
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gl = float(np.dot(dc[lag:], dc[:-lag]) / T)
        lrv += 2.0 * w * gl
    se_bias = np.sqrt(max(lrv / T, 1e-16))
    es_bias_p = float(2.0 * (1.0 - stats.norm.cdf(abs(d_bar / se_bias))))

    # 2. Full-sample Auxiliary ESR regression: Z_t = a + b * ES_t + u_t
    X = np.column_stack([np.ones(T), es])
    XtX_inv = np.linalg.inv(X.T @ X + 1e-8 * np.eye(2))
    beta = XtX_inv @ (X.T @ Z)
    u = Z - X @ beta

    # Newey-West HAC sandwich covariance for (a, b)
    S = X * u[:, None]  # T x 2 score matrix
    Omega = (S.T @ S) / T
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        G_l = (S[lag:].T @ S[:-lag]) / T
        Omega += w * (G_l + G_l.T)
    cov_nw = T * (XtX_inv @ Omega @ XtX_inv)
    delta = beta - np.array([0.0, 1.0])
    try:
        wald = float(delta @ np.linalg.solve(cov_nw + 1e-12 * np.eye(2), delta))
        esr_p = float(1.0 - stats.chi2.cdf(max(wald, 0.0), df=2))
    except np.linalg.LinAlgError:
        wald, esr_p = float("nan"), float("nan")

    return {
        "n_exc": n_exc,
        "a_hat": float(beta[0]),
        "b_hat": float(beta[1]),
        "esr_stat": wald,
        "esr_p": esr_p,
        "es_bias_p": es_bias_p,
    }


def bootstrap_portfolio_diff_ci(
    r_model: np.ndarray,
    r_bench: np.ndarray,
    gamma: float = 6.0,
    B: int = 1000,
    block_len: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Stationary block bootstrap 95% CIs for Sharpe difference and FKO utility gain."""
    rm = np.asarray(r_model, dtype=float)
    rb = np.asarray(r_bench, dtype=float)
    T = len(rm)
    rng = np.random.default_rng(seed)
    p_geom = 1.0 / max(block_len, 1)

    d_sharpe = np.empty(B)
    d_fko = np.empty(B)
    for b in range(B):
        idx = np.empty(T, dtype=np.int64)
        cur = int(rng.integers(0, T))
        for t in range(T):
            idx[t] = cur
            cur = int(rng.integers(0, T)) if rng.random() < p_geom else (cur + 1) % T
        rm_b = rm[idx]
        rb_b = rb[idx]
        sr_m = float(np.mean(rm_b) / max(np.std(rm_b, ddof=1), 1e-8) * np.sqrt(252.0))
        sr_b = float(np.mean(rb_b) / max(np.std(rb_b, ddof=1), 1e-8) * np.sqrt(252.0))
        d_sharpe[b] = sr_m - sr_b
        # Fast quadratic utility approximation for bootstrap FKO (bps/yr)
        um = float(np.mean((rm_b / 100.0) - 0.5 * gamma * ((rm_b / 100.0) ** 2)))
        ub = float(np.mean((rb_b / 100.0) - 0.5 * gamma * ((rb_b / 100.0) ** 2)))
        d_fko[b] = (um - ub) * 252.0 * 10000.0

    return {
        "d_sharpe_lo": float(np.percentile(d_sharpe, 2.5)),
        "d_sharpe_hi": float(np.percentile(d_sharpe, 97.5)),
        "d_fko_lo": float(np.percentile(d_fko, 2.5)),
        "d_fko_hi": float(np.percentile(d_fko, 97.5)),
    }


def model_confidence_set(
    loss_dict: dict[str, np.ndarray],
    B: int = 2000,
    block_len: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """
    Hansen, Lunde & Nason (2011, Econometrica) Model Confidence Set (MCS)
    using the stationary block bootstrap (Politis & Romano, 1994) and the
    Range test statistic T_R. Returns exact MCS p-values in [0, 1] for each model
    (models with p >= alpha belong to M*_{1-alpha}).
    """
    names = list(loss_dict.keys())
    M = len(names)
    if M == 1:
        return {names[0]: 1.0}

    L = np.column_stack([np.asarray(loss_dict[m], dtype=float) for m in names])
    T = L.shape[0]
    rng = np.random.default_rng(seed)

    # Generate stationary block bootstrap indices (B x T) once for consistency
    p_geom = 1.0 / max(block_len, 1)
    boot_idx = np.empty((B, T), dtype=np.int64)
    for b in range(B):
        idx = np.empty(T, dtype=np.int64)
        cur = int(rng.integers(0, T))
        for t in range(T):
            idx[t] = cur
            if rng.random() < p_geom:
                cur = int(rng.integers(0, T))
            else:
                cur = (cur + 1) % T
        boot_idx[b] = idx

    # Precompute bootstrap mean losses: (B, M)
    L_mean = np.mean(L, axis=0)
    L_boot_mean = np.empty((B, M), dtype=np.float64)
    for b in range(B):
        L_boot_mean[b] = np.mean(L[boot_idx[b]], axis=0)
    # Centered bootstrap deviations: (B, M)
    Z_boot = L_boot_mean - L_mean[None, :]

    active = list(range(M))
    raw_pvals = np.ones(M, dtype=np.float64)
    elim_order = []

    while len(active) > 1:
        k = len(active)
        act = np.array(active)
        # Pairwise loss differentials d_bar_{ij} = mean(L_i - L_j)
        d_bar = L_mean[act][:, None] - L_mean[act][None, :]
        # Bootstrap pairwise centered diffs: (B, k, k)
        d_star = Z_boot[:, act][:, :, None] - Z_boot[:, act][:, None, :]
        var_ij = np.var(d_star, axis=0, ddof=1)
        se_ij = np.sqrt(np.maximum(var_ij, 1e-16))
        np.fill_diagonal(se_ij, 1.0)

        t_ij = d_bar / se_ij
        np.fill_diagonal(t_ij, 0.0)
        T_R = float(np.max(np.abs(t_ij)))

        t_ij_star = np.abs(d_star) / se_ij[None, :, :]
        for j in range(k):
            t_ij_star[:, j, j] = 0.0
        T_R_star = np.max(t_ij_star, axis=(1, 2))
        pval = float(np.mean(T_R_star >= T_R))

        # Elimination rule: model with largest max_j t_ij
        max_t_i = np.max(t_ij, axis=1)
        worst_local = int(np.argmax(max_t_i))
        worst_global = active[worst_local]
        elim_order.append((worst_global, pval))
        active.pop(worst_local)

    # Last surviving model has p-value = 1.0
    elim_order.append((active[0], 1.0))

    # Enforce monotonicity of MCS p-values along elimination sequence
    running_max = 0.0
    for idx_m, pv in elim_order:
        running_max = max(running_max, pv)
        raw_pvals[idx_m] = running_max

    return {names[i]: float(raw_pvals[i]) for i in range(M)}


def solve_turnover_penalized_gmv(
    cov: np.ndarray,
    w_prev: np.ndarray,
    tc_penalty: float = 0.002,
    long_only: bool = True,
) -> np.ndarray:
    """
    Solve L1 turnover-penalized Global Minimum Variance portfolio:
      min_{w >= 0, 1'w = 1}  w' Sigma w + tc_penalty * ||w - w_prev||_1
    using exact smooth split variables (u_pos, u_neg >= 0, w - w_prev = u_pos - u_neg).
    """
    N = cov.shape[0]
    S = 0.5 * (cov + cov.T) + 1e-7 * np.eye(N)
    w_p = np.asarray(w_prev, dtype=float)

    # Decision vector x = [u_pos (N), u_neg (N)], w = w_p + u_pos - u_neg
    def obj(x):
        up = x[:N]
        un = x[N:]
        w = w_p + up - un
        return float(w @ S @ w + tc_penalty * (np.sum(up) + np.sum(un)))

    def grad(x):
        up = x[:N]
        un = x[N:]
        w = w_p + up - un
        g_w = 2.0 * (S @ w)
        return np.concatenate([g_w + tc_penalty, -g_w + tc_penalty])

    x0 = np.zeros(2 * N)
    bnds = [(0.0, 1.0)] * (2 * N)
    cons = [
        {"type": "eq", "fun": lambda x: float(np.sum(x[:N] - x[N:]))},
    ]
    if long_only:
        cons.append({"type": "ineq", "fun": lambda x: w_p + x[:N] - x[N:]})

    res = optimize.minimize(
        obj, x0, jac=grad, method="SLSQP", bounds=bnds, constraints=cons,
        options={"ftol": 1e-10, "maxiter": 120},
    )
    w = w_p + res.x[:N] - res.x[N:]
    if long_only:
        w = np.clip(w, 0.0, 1.0)
    return w / np.sum(w)
