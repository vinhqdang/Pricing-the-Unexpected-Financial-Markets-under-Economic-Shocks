"""
Benchmark multivariate volatility, correlation, connectedness, and risk models
for head-to-head comparison against SAS-NP.

Benchmarks implemented:
  1. Historical Simulation (HS-250): Rolling 250-day sample mean, covariance, and empirical quantiles.
  2. EWMA (RiskMetrics): Exponentially weighted moving average covariance (decay = 0.94).
  3. Rolling VAR-GFEVD (Diebold & Yilmaz, 2012): Rolling 250-day VAR(2) forecast error covariance
     and Generalized Forecast Error Variance Decomposition (GFEVD) Total Connectedness Index (TCI).
  4. DCC-GARCH(1,1)-N & DCC-GARCH(1,1)-t (Engle, 2002): Univariate GARCH(1,1) marginal volatilities
     coupled with Engle's Dynamic Conditional Correlation recursion.
  5. GAS-t Network (Creal et al., 2013 ablation): Score-driven network model WITHOUT exogenous
     shock-adaptive gating (isolating the exact incremental value of shock-adaptive filtering).
"""

from __future__ import annotations
import numpy as np
from scipy import optimize, stats


def rolling_hs_forecasts(
    R: np.ndarray,
    window: int = 250,
    start_idx: int = 1000,
) -> dict[str, np.ndarray]:
    """One-step-ahead rolling Historical Simulation mean and covariance forecasts."""
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    for k, t in enumerate(range(start_idx, T)):
        win = R[t - window : t]
        mu_fc[k] = np.mean(win, axis=0)
        cov_fc[k] = np.cov(win, rowvar=False) + 1e-6 * np.eye(N)
    return {"mu": mu_fc, "cov": cov_fc}


def ewma_forecasts(
    R: np.ndarray,
    decay: float = 0.94,
    start_idx: int = 1000,
) -> dict[str, np.ndarray]:
    """One-step-ahead RiskMetrics EWMA covariance forecasts."""
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))

    mu = np.mean(R[:250], axis=0)
    S = np.cov(R[:250], rowvar=False) + 1e-6 * np.eye(N)
    for t in range(250, T):
        if t >= start_idx:
            k = t - start_idx
            mu_fc[k] = mu
            cov_fc[k] = 0.5 * (S + S.T)
        e = R[t] - mu
        S = decay * S + (1.0 - decay) * np.outer(e, e)
        mu = 0.995 * mu + 0.005 * R[t]
    return {"mu": mu_fc, "cov": cov_fc}


def diebold_yilmaz_rolling_var(
    R: np.ndarray,
    window: int = 250,
    lags: int = 2,
    horizon: int = 10,
    start_idx: int = 1000,
    reest_freq: int = 5,
) -> dict[str, np.ndarray]:
    """
    Rolling VAR(lags) with Diebold-Yilmaz (2012) Generalized Forecast Error Variance
    Decomposition (GFEVD) Total Connectedness Index (TCI) and one-step-ahead forecasts.
    """
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    tci = np.zeros(T_oos)

    beta = None
    Sigma = None
    cur_tci = 0.0

    for k, t in enumerate(range(start_idx, T)):
        if beta is None or k % reest_freq == 0:
            win = R[t - window : t]
            Y = win[lags:]
            X_list = [np.ones((len(Y), 1))]
            for lag in range(1, lags + 1):
                X_list.append(win[lags - lag : len(win) - lag])
            X = np.hstack(X_list)
            XtX = X.T @ X + 1e-2 * np.eye(X.shape[1])
            beta = np.linalg.solve(XtX, X.T @ Y)
            resid = Y - X @ beta
            Sigma = (resid.T @ resid) / max(len(resid) - X.shape[1], 1)
            Sigma = 0.5 * (Sigma + Sigma.T) + 1e-6 * np.eye(N)

            # Compute MA(horizon) matrices Phi_0, ..., Phi_{H-1} for GFEVD
            A_mats = []
            for lag in range(lags):
                A_mats.append(beta[1 + lag * N : 1 + (lag + 1) * N].T)
            Phi = [np.eye(N)]
            for h in range(1, horizon):
                P_h = np.zeros((N, N))
                for lag in range(1, min(h, lags) + 1):
                    P_h += A_mats[lag - 1] @ Phi[h - lag]
                Phi.append(P_h)

            # Pesaran-Shin GFEVD
            diag_S = np.maximum(np.diag(Sigma), 1e-10)
            num = np.zeros((N, N))
            den = np.zeros(N)
            for h in range(horizon):
                PS = Phi[h] @ Sigma
                num += (PS ** 2) / diag_S[None, :]
                den += np.diag(PS @ Phi[h].T)
            theta = num / np.maximum(den[:, None], 1e-12)
            theta = theta / np.maximum(np.sum(theta, axis=1, keepdims=True), 1e-12)
            # Adjusted TCI = 100 * (sum off-diagonal) / (N - 1)
            cur_tci = 100.0 * (np.sum(theta) - np.trace(theta)) / (N - 1.0)

        x_t = np.concatenate([[1.0]] + [R[t - lag] for lag in range(1, lags + 1)])
        mu_fc[k] = x_t @ beta
        cov_fc[k] = Sigma
        tci[k] = cur_tci

    return {"mu": mu_fc, "cov": cov_fc, "tci": tci}


try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator


@njit(cache=True)
def _garch11_nll_kernel(e: np.ndarray, var0: float, alpha: float, beta: float) -> float:
    omega = var0 * (1.0 - alpha - beta)
    s2 = var0
    ll = 0.0
    for t in range(len(e)):
        v = e[t] * e[t]
        ll += 0.5 * (np.log(s2) + v / s2)
        s2 = omega + alpha * v + beta * s2
    return ll


@njit(cache=True)
def _garch11_filter_kernel(e: np.ndarray, var0: float, omega: float, alpha: float, beta: float) -> np.ndarray:
    T = len(e)
    s2_arr = np.empty(T)
    s2 = var0
    for t in range(T):
        s2_arr[t] = s2
        s2 = omega + alpha * (e[t] * e[t]) + beta * s2
    return s2_arr


def _fit_univariate_garch11(r: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """Fast QMLE for univariate GARCH(1,1): sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2."""
    mu = float(np.mean(r))
    e = np.ascontiguousarray(r - mu, dtype=np.float64)
    var0 = float(np.var(e)) + 1e-6

    def neg_ll(x):
        alpha, beta = float(x[0]), float(x[1])
        if alpha < 1e-5 or beta < 1e-5 or alpha + beta >= 0.999:
            return 1e12
        return float(_garch11_nll_kernel(e, var0, alpha, beta))

    res = optimize.minimize(
        neg_ll,
        x0=[0.07, 0.90],
        method="Nelder-Mead",
        options={"maxiter": 150},
    )
    alpha, beta = float(np.clip(res.x[0], 0.01, 0.30)), float(np.clip(res.x[1], 0.50, 0.985))
    if alpha + beta >= 0.995:
        scale = 0.992 / (alpha + beta)
        alpha *= scale
        beta *= scale
    omega = var0 * (1.0 - alpha - beta)
    s2_arr = _garch11_filter_kernel(e, var0, omega, alpha, beta)
    return mu, omega, alpha, beta, s2_arr


@njit(cache=True)
def _dcc_nll_kernel(Z_tr: np.ndarray, Q_bar: np.ndarray, a: float, b: float) -> float:
    T, N = Z_tr.shape
    Q = Q_bar.copy()
    ll = 0.0
    c = 1.0 - a - b
    for s in range(T):
        d = np.sqrt(np.maximum(np.diag(Q), 1e-8))
        R_c = np.empty((N, N))
        for i in range(N):
            for j in range(N):
                R_c[i, j] = Q[i, j] / (d[i] * d[j])
        sign, ld = np.linalg.slogdet(R_c)
        if sign <= 0.0:
            return 1e12
        z = Z_tr[s]
        sol = np.linalg.solve(R_c, z)
        q_form = 0.0
        for i in range(N):
            q_form += z[i] * sol[i]
        ll += 0.5 * (ld + q_form)
        for i in range(N):
            for j in range(N):
                Q[i, j] = c * Q_bar[i, j] + a * z[i] * z[j] + b * Q[i, j]
    return ll


def dcc_garch_forecasts(
    R: np.ndarray,
    start_idx: int = 1000,
    reest_freq: int = 126,
) -> dict[str, np.ndarray | float]:
    """
    Expanding-window Engle (2002) DCC-GARCH(1,1) one-step-ahead conditional mean,
    covariance, and multivariate Student-t degrees-of-freedom forecasts.
    """
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    nu_fc = np.zeros(T_oos)
    avg_corr = np.zeros(T_oos)

    # State variables updated daily
    garch_params = None
    dcc_a, dcc_b = 0.03, 0.95
    Q_bar = np.eye(N)
    Q_t = np.eye(N)
    s2_t = np.ones(N)
    nu_est = 8.0

    for k, t in enumerate(range(start_idx, T)):
        if garch_params is None or k % reest_freq == 0:
            R_tr = R[:t]
            garch_params = []
            Z_tr = np.zeros_like(R_tr)
            s2_last = np.zeros(N)
            for i in range(N):
                mu_i, om_i, al_i, be_i, s2_arr = _fit_univariate_garch11(R_tr[:, i])
                garch_params.append((mu_i, om_i, al_i, be_i))
                Z_tr[:, i] = (R_tr[:, i] - mu_i) / np.sqrt(np.maximum(s2_arr, 1e-8))
                e_last = R_tr[-1, i] - mu_i
                s2_last[i] = om_i + al_i * e_last ** 2 + be_i * s2_arr[-1]
            s2_t = s2_last

            Q_bar = np.corrcoef(Z_tr, rowvar=False)
            Q_bar = np.ascontiguousarray(0.5 * (Q_bar + Q_bar.T) + 1e-5 * np.eye(N), dtype=np.float64)
            Z_tr_c = np.ascontiguousarray(Z_tr, dtype=np.float64)

            def dcc_nll(x):
                a, b = float(x[0]), float(x[1])
                if a < 1e-4 or b < 1e-4 or a + b >= 0.995:
                    return 1e12
                return float(_dcc_nll_kernel(Z_tr_c, Q_bar, a, b))

            res_dcc = optimize.minimize(dcc_nll, [0.03, 0.94], method="Nelder-Mead", options={"maxiter": 60})
            dcc_a = float(np.clip(res_dcc.x[0], 0.005, 0.15))
            dcc_b = float(np.clip(res_dcc.x[1], 0.70, 0.985))
            if dcc_a + dcc_b >= 0.992:
                sc = 0.99 / (dcc_a + dcc_b)
                dcc_a *= sc
                dcc_b *= sc

            # Filter Q_t through end of training window
            Q_t = Q_bar.copy()
            for s in range(len(Z_tr)):
                z = Z_tr[s]
                Q_t = (1.0 - dcc_a - dcc_b) * Q_bar + dcc_a * np.outer(z, z) + dcc_b * Q_t

            # Estimate multivariate Student-t nu via kurtosis matching on Mahalanobis distances
            R_c_bar = Q_bar.copy()
            inv_R = np.linalg.inv(R_c_bar)
            maha = np.einsum("ti,ij,tj->t", Z_tr, inv_R, Z_tr)
            # For multivariate t_nu(0, R) with Cov = R, E[maha] = N, E[maha^2] = N(N+2)*(nu-2)/(nu-4)
            m2 = float(np.mean(maha ** 2))
            ratio = m2 / (N * (N + 2.0))
            if ratio > 1.05:
                nu_est = float(np.clip((4.0 * ratio - 2.0) / (ratio - 1.0), 4.2, 30.0))
            else:
                nu_est = 25.0

        # Forecast for date t
        mu_vec = np.array([gp[0] for gp in garch_params])
        d_q = np.sqrt(np.maximum(np.diag(Q_t), 1e-8))
        R_corr = Q_t / np.outer(d_q, d_q)
        sd = np.sqrt(np.maximum(s2_t, 1e-8))
        Sigma_t = np.outer(sd, sd) * R_corr
        Sigma_t = 0.5 * (Sigma_t + Sigma_t.T)

        mu_fc[k] = mu_vec
        cov_fc[k] = Sigma_t
        nu_fc[k] = nu_est
        off_diag = R_corr[~np.eye(N, dtype=bool)]
        avg_corr[k] = float(np.mean(np.abs(off_diag)))

        # Update daily states with realized R[t]
        z_t = (R[t] - mu_vec) / sd
        Q_t = (1.0 - dcc_a - dcc_b) * Q_bar + dcc_a * np.outer(z_t, z_t) + dcc_b * Q_t
        for i in range(N):
            mu_i, om_i, al_i, be_i = garch_params[i]
            e_i = R[t, i] - mu_i
            s2_t[i] = om_i + al_i * (e_i ** 2) + be_i * s2_t[i]

    return {"mu": mu_fc, "cov": cov_fc, "nu": nu_fc, "avg_corr": avg_corr}


# ---------------------------------------------------------------------------
# 2026 SOTA Benchmark 1: ADCC-GARCH(1,1)-t (Cappiello et al., 2006; Cheong et al., 2026)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _gjr_garch11_nll_kernel(e: np.ndarray, var0: float, alpha: float, gamma: float, beta: float) -> float:
    pers = alpha + 0.5 * gamma + beta
    if pers >= 0.998:
        return 1e12
    omega = var0 * (1.0 - pers)
    s2 = var0
    ll = 0.0
    for t in range(len(e)):
        v = e[t] * e[t]
        ll += 0.5 * (np.log(s2) + v / s2)
        ind = 1.0 if e[t] < 0.0 else 0.0
        s2 = omega + (alpha + gamma * ind) * v + beta * s2
    return ll


@njit(cache=True)
def _gjr_garch11_filter_kernel(
    e: np.ndarray, var0: float, omega: float, alpha: float, gamma: float, beta: float
) -> np.ndarray:
    T = len(e)
    s2_arr = np.empty(T)
    s2 = var0
    for t in range(T):
        s2_arr[t] = s2
        ind = 1.0 if e[t] < 0.0 else 0.0
        s2 = omega + (alpha + gamma * ind) * (e[t] * e[t]) + beta * s2
    return s2_arr


def _fit_univariate_gjr_garch11(r: np.ndarray) -> tuple[float, float, float, float, float, np.ndarray]:
    """Fast QMLE for GJR-GARCH(1,1) with leverage term gamma."""
    mu = float(np.mean(r))
    e = np.ascontiguousarray(r - mu, dtype=np.float64)
    var0 = float(np.var(e)) + 1e-6

    def neg_ll(x):
        alpha, gamma, beta = float(x[0]), float(x[1]), float(x[2])
        if alpha < 1e-5 or beta < 0.4 or gamma < -0.05 or alpha + 0.5 * gamma + beta >= 0.996:
            return 1e12
        return float(_gjr_garch11_nll_kernel(e, var0, alpha, gamma, beta))

    res = optimize.minimize(neg_ll, x0=[0.04, 0.06, 0.90], method="Nelder-Mead", options={"maxiter": 200})
    alpha = float(np.clip(res.x[0], 0.005, 0.25))
    gamma = float(np.clip(res.x[1], -0.02, 0.25))
    beta = float(np.clip(res.x[2], 0.50, 0.98))
    pers = alpha + 0.5 * gamma + beta
    if pers >= 0.994:
        sc = 0.990 / pers
        alpha *= sc; gamma *= sc; beta *= sc
        pers = alpha + 0.5 * gamma + beta
    omega = var0 * (1.0 - pers)
    s2_arr = _gjr_garch11_filter_kernel(e, var0, omega, alpha, gamma, beta)
    return mu, omega, alpha, gamma, beta, s2_arr


@njit(cache=True)
def _adcc_nll_kernel(Z_tr: np.ndarray, Q_bar: np.ndarray, N_bar: np.ndarray, a: float, b: float, g: float) -> float:
    T, N = Z_tr.shape
    Q = Q_bar.copy()
    c_bar = 1.0 - a - b
    ll = 0.0
    for s in range(T):
        d = np.sqrt(np.maximum(np.diag(Q), 1e-8))
        R_c = np.empty((N, N))
        for i in range(N):
            for j in range(N):
                R_c[i, j] = Q[i, j] / (d[i] * d[j])
        sign, ld = np.linalg.slogdet(R_c)
        if sign <= 0.0:
            return 1e12
        z = Z_tr[s]
        sol = np.linalg.solve(R_c, z)
        q_form = 0.0
        for i in range(N):
            q_form += z[i] * sol[i]
        ll += 0.5 * (ld + q_form)
        for i in range(N):
            ni = z[i] if z[i] < 0.0 else 0.0
            for j in range(N):
                nj = z[j] if z[j] < 0.0 else 0.0
                Q[i, j] = c_bar * Q_bar[i, j] - g * N_bar[i, j] + a * z[i] * z[j] + g * ni * nj + b * Q[i, j]
    return ll


def adcc_garch_forecasts(
    R: np.ndarray,
    start_idx: int = 1000,
    reest_freq: int = 252,
) -> dict[str, np.ndarray]:
    """
    Expanding-window Asymmetric DCC-GJR-GARCH(1,1)-t (Cappiello, Engle & Sheppard, 2006;
    Cheong, Lim & Hee, 2026) one-step-ahead conditional mean, covariance, and tail DoF forecasts.
    """
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    nu_fc = np.zeros(T_oos)

    gjr_params = None
    adcc_a, adcc_b, adcc_g = 0.025, 0.94, 0.02
    Q_bar = np.eye(N)
    N_bar = 0.5 * np.eye(N)
    Q_t = np.eye(N)
    s2_t = np.ones(N)
    nu_est = 8.0

    for k, t in enumerate(range(start_idx, T)):
        if gjr_params is None or k % reest_freq == 0:
            R_tr = R[:t]
            gjr_params = []
            Z_tr = np.zeros_like(R_tr)
            s2_last = np.zeros(N)
            for i in range(N):
                mu_i, om_i, al_i, ga_i, be_i, s2_arr = _fit_univariate_gjr_garch11(R_tr[:, i])
                gjr_params.append((mu_i, om_i, al_i, ga_i, be_i))
                Z_tr[:, i] = (R_tr[:, i] - mu_i) / np.sqrt(np.maximum(s2_arr, 1e-8))
                e_last = R_tr[-1, i] - mu_i
                ind_l = 1.0 if e_last < 0.0 else 0.0
                s2_last[i] = om_i + (al_i + ga_i * ind_l) * e_last ** 2 + be_i * s2_arr[-1]
            s2_t = s2_last

            Q_bar = np.corrcoef(Z_tr, rowvar=False)
            Q_bar = np.ascontiguousarray(0.5 * (Q_bar + Q_bar.T) + 1e-5 * np.eye(N), dtype=np.float64)
            N_neg = np.minimum(Z_tr, 0.0)
            N_bar = np.ascontiguousarray((N_neg.T @ N_neg) / len(Z_tr), dtype=np.float64)
            Z_tr_c = np.ascontiguousarray(Z_tr, dtype=np.float64)

            def adcc_nll(x):
                a, b, g = float(x[0]), float(x[1]), float(x[2])
                if a < 1e-4 or b < 0.5 or g < 0.0 or a + b + 0.5 * g >= 0.993:
                    return 1e12
                return float(_adcc_nll_kernel(Z_tr_c, Q_bar, N_bar, a, b, g))

            res_a = optimize.minimize(adcc_nll, [0.025, 0.94, 0.015], method="Nelder-Mead", options={"maxiter": 80})
            adcc_a = float(np.clip(res_a.x[0], 0.005, 0.12))
            adcc_b = float(np.clip(res_a.x[1], 0.70, 0.98))
            adcc_g = float(np.clip(res_a.x[2], 0.0, 0.08))
            if adcc_a + adcc_b + 0.5 * adcc_g >= 0.990:
                sc = 0.988 / (adcc_a + adcc_b + 0.5 * adcc_g)
                adcc_a *= sc; adcc_b *= sc; adcc_g *= sc

            Q_t = Q_bar.copy()
            for s in range(len(Z_tr)):
                z = Z_tr[s]
                nz = np.minimum(z, 0.0)
                Q_t = (1.0 - adcc_a - adcc_b) * Q_bar - adcc_g * N_bar + adcc_a * np.outer(z, z) + adcc_g * np.outer(nz, nz) + adcc_b * Q_t

            inv_R = np.linalg.inv(Q_bar)
            maha = np.einsum("ti,ij,tj->t", Z_tr, inv_R, Z_tr)
            m2 = float(np.mean(maha ** 2))
            ratio = m2 / (N * (N + 2.0))
            nu_est = float(np.clip((4.0 * ratio - 2.0) / (ratio - 1.0), 4.2, 30.0)) if ratio > 1.05 else 25.0

        mu_vec = np.array([gp[0] for gp in gjr_params])
        d_q = np.sqrt(np.maximum(np.diag(Q_t), 1e-8))
        R_corr = Q_t / np.outer(d_q, d_q)
        R_corr = 0.5 * (R_corr + R_corr.T)
        ev, evec = np.linalg.eigh(R_corr)
        if ev[0] < 1e-4:
            ev = np.maximum(ev, 1e-4)
            R_corr = (evec * ev[None, :]) @ evec.T
            d2 = np.sqrt(np.diag(R_corr))
            R_corr = R_corr / np.outer(d2, d2)

        sd = np.sqrt(np.maximum(s2_t, 1e-8))
        Sigma_t = np.outer(sd, sd) * R_corr
        mu_fc[k] = mu_vec
        cov_fc[k] = 0.5 * (Sigma_t + Sigma_t.T)
        nu_fc[k] = nu_est

        z_t = (R[t] - mu_vec) / sd
        nz_t = np.minimum(z_t, 0.0)
        Q_t = (1.0 - adcc_a - adcc_b) * Q_bar - adcc_g * N_bar + adcc_a * np.outer(z_t, z_t) + adcc_g * np.outer(nz_t, nz_t) + adcc_b * Q_t
        for i in range(N):
            mu_i, om_i, al_i, ga_i, be_i = gjr_params[i]
            e_i = R[t, i] - mu_i
            ind_i = 1.0 if e_i < 0.0 else 0.0
            s2_t[i] = om_i + (al_i + ga_i * ind_i) * (e_i ** 2) + be_i * s2_t[i]

    return {"mu": mu_fc, "cov": cov_fc, "nu": nu_fc}


# ---------------------------------------------------------------------------
# 2026 SOTA Benchmark 2: BR-GAS-t (Gong & Zheng, 2026, Mathematics 14(10), 1745)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _br_gas_t_nll(r: np.ndarray, brk: np.ndarray, nu: float, om0: float, phi0: float, a0: float, dom: float, dphi: float, da: float) -> float:
    T = len(r)
    ht = om0
    ll = 0.0
    for t in range(T):
        if ht < -4.0:
            ht = -4.0
        elif ht > 4.0:
            ht = 4.0
        iv = np.exp(-2.0 * ht)
        q = r[t] * r[t] * iv
        ll += -ht - 0.5 * (nu + 1.0) * np.log(1.0 + q / (nu - 2.0))
        w = (nu + 1.0) / (nu - 2.0 + q)
        s = w * q - 1.0
        b = brk[t]
        om = om0 + dom * b
        phi = phi0 + dphi * b
        a = a0 + da * b
        if phi > 0.998:
            phi = 0.998
        elif phi < 0.5:
            phi = 0.5
        if a < 0.001:
            a = 0.001
        ht = om + phi * (ht - om) + a * s
    return ll


@njit(cache=True)
def _br_gas_t_filter(r: np.ndarray, brk: np.ndarray, nu: float, om0: float, phi0: float, a0: float, dom: float, dphi: float, da: float) -> np.ndarray:
    T = len(r)
    h = np.empty(T)
    ht = om0
    for t in range(T):
        if ht < -4.0:
            ht = -4.0
        elif ht > 4.0:
            ht = 4.0
        h[t] = ht
        iv = np.exp(-2.0 * ht)
        q = r[t] * r[t] * iv
        w = (nu + 1.0) / (nu - 2.0 + q)
        s = w * q - 1.0
        b = brk[t]
        om = om0 + dom * b
        phi = phi0 + dphi * b
        a = a0 + da * b
        if phi > 0.998:
            phi = 0.998
        elif phi < 0.5:
            phi = 0.5
        if a < 0.001:
            a = 0.001
        ht = om + phi * (ht - om) + a * s
    return h


def br_gas_t_2026_forecasts(
    r_port: np.ndarray,
    dates: np.ndarray,
    start_idx: int = 1000,
    reest_freq: int = 252,
    break_date: str = "2020-02-20",
) -> dict[str, np.ndarray]:
    """
    Expanding-window Break-Regime GAS-t (Gong & Zheng, 2026) univariate portfolio tail-risk model.
    Strictly causal: break parameters (dom, dphi, da) are activated only once the expanding
    training window includes at least 60 post-break observations.
    """
    from scipy import special
    import pandas as pd

    T = len(r_port)
    T_oos = T - start_idx
    brk_all = np.asarray(pd.DatetimeIndex(dates) >= pd.Timestamp(break_date), dtype=np.float64)
    mu_fc = np.zeros(T_oos)
    sig_fc = np.zeros(T_oos)
    nu_fc = np.zeros(T_oos)

    for blk_start in range(start_idx, T, reest_freq):
        blk_end = min(blk_start + reest_freq, T)
        r_tr = r_port[:blk_start]
        mu_hat = float(np.mean(r_tr))
        e_tr = np.ascontiguousarray(r_tr - mu_hat, dtype=np.float64)
        e_all = np.ascontiguousarray(r_port[:blk_end] - mu_hat, dtype=np.float64)
        brk_tr = np.ascontiguousarray(brk_all[:blk_start], dtype=np.float64)
        brk_blk = np.ascontiguousarray(brk_all[:blk_end], dtype=np.float64)
        has_brk = bool(np.sum(brk_tr) >= 60.0)
        om_init = float(np.log(np.std(e_tr) + 1e-4))

        def obj(x):
            nu, om0, phi0, a0, dom, dphi, da = [float(v) for v in x]
            if nu <= 2.3 or phi0 < 0.5 or phi0 >= 0.998 or a0 < 0.001:
                return 1e12
            if not has_brk:
                dom = dphi = da = 0.0
            c = special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
            return -(len(e_tr) * c + _br_gas_t_nll(e_tr, brk_tr, nu, om0, phi0, a0, dom, dphi, da))

        bnds = [
            (2.5, 40.0), (-3.0, 3.0), (0.70, 0.997), (0.002, 0.25),
            (-1.0, 1.0) if has_brk else (0.0, 0.0),
            (-0.20, 0.15) if has_brk else (0.0, 0.0),
            (-0.10, 0.20) if has_brk else (0.0, 0.0),
        ]
        res = optimize.minimize(obj, [7.0, om_init, 0.97, 0.05, 0.0, 0.0, 0.0], method="L-BFGS-B", bounds=bnds, options={"maxiter": 60})
        nu, om0, phi0, a0, dom, dphi, da = [float(v) for v in res.x]
        if not has_brk:
            dom = dphi = da = 0.0
        h_blk = _br_gas_t_filter(e_all, brk_blk, nu, om0, phi0, a0, dom, dphi, da)
        mu_fc[blk_start - start_idx : blk_end - start_idx] = mu_hat
        sig_fc[blk_start - start_idx : blk_end - start_idx] = np.exp(h_blk[blk_start:blk_end])
        nu_fc[blk_start - start_idx : blk_end - start_idx] = nu

    return {"mu": mu_fc, "sigma": sig_fc, "nu": nu_fc}


# ---------------------------------------------------------------------------
# 2026 SOTA Benchmark 3: Two-Step Neyman-Orthogonal AR-QES (Barendse, 2026, JFE)
# ---------------------------------------------------------------------------
def barendse_2026_ar_qes_forecasts(
    r_port: np.ndarray,
    alphas: tuple[float, ...] = (0.05, 0.025, 0.01),
    start_idx: int = 1000,
    reest_freq: int = 252,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Expanding-window Two-Step Neyman-Orthogonal Autoregressive Quantile-Expected Shortfall
    Regression (Barendse, 2026, Journal of Financial Econometrics).

    Predictors X_{t-1} = [1, |r_{t-1}|, min(r_{t-1}, 0), sigma_ewma_{t-1}]:
      Step 1: Linear quantile regression (check-loss minimization) -> VaR_{alpha, t}.
      Step 2: Least squares on Neyman-orthogonal pseudo-outcome
              Y_t* = q_t + (1/alpha) * 1{r_t <= q_t} * (r_t - q_t) -> ES_{alpha, t}.
    """
    from statsmodels.regression.quantile_regression import QuantReg

    T = len(r_port)
    T_oos = T - start_idx

    # Causal EWMA volatility feature
    ewma_sig = np.empty(T)
    s2 = float(np.var(r_port[:250]))
    for t in range(T):
        ewma_sig[t] = np.sqrt(max(s2, 1e-8))
        s2 = 0.94 * s2 + 0.06 * (r_port[t] ** 2)

    # Strictly lagged design matrix X_t predicts r_t using info at t-1
    X_all = np.zeros((T, 4))
    X_all[1:, 0] = 1.0
    X_all[1:, 1] = np.abs(r_port[:-1])
    X_all[1:, 2] = np.minimum(r_port[:-1], 0.0)
    X_all[1:, 3] = ewma_sig[:-1]

    out = {}
    for alpha in alphas:
        akey = f"{alpha*100:.1f}%"
        var_fc = np.zeros(T_oos)
        es_fc = np.zeros(T_oos)
        for blk_start in range(start_idx, T, reest_freq):
            blk_end = min(blk_start + reest_freq, T)
            X_tr = X_all[250:blk_start]
            y_tr = r_port[250:blk_start]

            # Step 1: Quantile regression for VaR
            qr = QuantReg(y_tr, X_tr).fit(q=alpha, max_iter=2000)
            beta_q = qr.params
            q_tr = X_tr @ beta_q

            # Step 2: Barendse (2026) Neyman-orthogonal pseudo-outcome OLS for ES
            y_star = q_tr + (1.0 / alpha) * (y_tr <= q_tr).astype(float) * (y_tr - q_tr)
            XtX = X_tr.T @ X_tr + 1e-4 * np.eye(X_tr.shape[1])
            theta_es = np.linalg.solve(XtX, X_tr.T @ y_star)

            X_oos_blk = X_all[blk_start:blk_end]
            q_blk = X_oos_blk @ beta_q
            e_blk = X_oos_blk @ theta_es
            # Enforce coherence ES <= VaR
            e_blk = np.minimum(e_blk, q_blk - 1e-3)

            var_fc[blk_start - start_idx : blk_end - start_idx] = q_blk
            es_fc[blk_start - start_idx : blk_end - start_idx] = e_blk

        out[akey] = {"var": var_fc, "es": es_fc}
    return out

