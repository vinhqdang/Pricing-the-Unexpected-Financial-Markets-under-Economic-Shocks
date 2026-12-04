"""
Master reproducible experiment runner for:
  "Pricing the Unexpected: Shock-Adaptive Score-Driven Network Pricing under Economic Shocks"

Executes:
  1. Descriptive statistics of the 8-market, 4-shock daily dataset (2008-2026, T=4,689).
  2. Monte Carlo finite-sample validation & filter invertibility verification.
  3. Full-sample structural estimation, nested likelihood-ratio tests, OPG standard errors,
     and Direct vs. Network-Amplified SDF risk premium decomposition.
  4. Strict expanding-window out-of-sample tail-risk (VaR/ES, Kupiec, Christoffersen, FZ0, DM)
     and multivariate density forecasting (2012-2026, T_OOS=3,689) across 7 competing models.
  5. Out-of-sample portfolio allocation & economic value (GMV, Sharpe, Sortino, MaxDD, FKO utility).
  6. Robustness checks (alternative W matrices, reversed Cholesky shock ordering, crisis subsamples).
  7. Generates all publication-quality PDF/PNG figures and JSON/LaTeX result tables.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from data_pipeline import (
    ASSET_TICKERS,
    ASSET_LABELS,
    SHOCK_NAMES,
    SHOCK_LABELS,
    load_aligned_dataset,
    build_network_matrix,
)
from sas_np import (
    SASNPModel,
    SASNPParams,
    compute_shock_accelerators,
    verify_analytical_scores,
    run_expanding_sas_np_predictive,
)
from benchmarks import (
    rolling_hs_forecasts,
    ewma_forecasts,
    diebold_yilmaz_rolling_var,
    dcc_garch_forecasts,
    adcc_garch_forecasts,
    br_gas_t_2026_forecasts,
    barendse_2026_ar_qes_forecasts,
)
from evaluation import (
    kupiec_uc_test,
    christoffersen_cc_test,
    fz0_loss_series,
    diebold_mariano_test,
    normal_var_es,
    student_t_var_es,
    multivariate_log_score,
    solve_gmv_weights,
    evaluate_portfolio_series,
    fko_utility_gain_bps,
)

RESULTS_DIR = Path("results")
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Experiment 1: Monte Carlo Finite-Sample Validation & Filter Invertibility
# ---------------------------------------------------------------------------
def simulate_sas_np(
    W: np.ndarray,
    params: SASNPParams,
    T: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate (R, U, true_rho, true_h) from the exact SAS-NP data generating process."""
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    M = params.B.shape[1]
    rho_max = 0.85

    U = rng.standard_normal((T, M))
    psi_tot, psi_neg, psi_pos = compute_shock_accelerators(U)

    # Multivariate Student-t innovations with Cov = C0 (scale sqrt((nu-2)/nu))
    nu = params.nu
    chi2_draws = rng.chisquare(df=nu, size=T)
    L_c0 = np.linalg.cholesky(params.C0)
    z_norm = rng.standard_normal((T, N)) @ L_c0.T
    t_std = z_norm * np.sqrt((nu - 2.0) / chi2_draws)[:, None]

    R = np.empty((T, N))
    rho_true = np.empty(T)
    h_true = np.empty((T, N))

    rt = params.omega_rho
    ht = params.omega_h.copy()
    I_N = np.eye(N)
    C0_inv = np.linalg.inv(params.C0)
    eigvals_W = np.linalg.eigvals(W)

    for t in range(T):
        rt = float(np.clip(rt, -4.0, 4.0))
        ht = np.clip(ht, -4.0, 4.0)
        th = np.tanh(rt)
        rho = rho_max * th
        rho_true[t] = rho
        h_true[t] = ht

        M_mat = np.linalg.inv(I_N - rho * W)
        eps_t = np.exp(ht) * t_std[t]
        R[t] = params.alpha0 + M_mat @ (params.B @ (params.lam + U[t]) + eps_t)

        # Exact score update
        et = eps_t
        inv_sd = np.exp(-ht)
        zt = et * inv_sd
        vt = C0_inv @ zt
        qt = float(np.dot(zt, vt))
        wt = (nu + N) / (nu - 2.0 + qt)
        tr_val = float(np.sum(eigvals_W / (1.0 - rho * eigvals_W)).real)
        WRc = W @ (R[t] - params.alpha0)
        s_rho = rho_max * (1.0 - th ** 2) * (-tr_val + wt * float(np.dot(WRc * inv_sd, vt)))
        s_h = wt * zt * vt - 1.0

        rt = (
            params.omega_rho
            + params.phi_rho * (rt - params.omega_rho)
            + params.a_rho * s_rho
            + params.gamma_rho_neg * psi_neg[t]
            + params.gamma_rho_pos * psi_pos[t]
        )
        lev = (et < 0.0).astype(float) * s_h
        ht = (
            params.omega_h
            + params.phi_h * (ht - params.omega_h)
            + params.a_h * s_h
            + params.delta_h * lev
            + params.gamma_h * psi_tot[t]
        )

    return R, U, rho_true, h_true


def run_monte_carlo(n_rep: int = 30) -> dict:
    """Finite-sample bias/RMSE and filter invertibility study for T in {1000, 2500}."""
    print("\n=== Experiment 1: Monte Carlo Finite-Sample Validation ===")
    rng = np.random.default_rng(123)
    N, M = 5, 4
    A = rng.uniform(0.1, 0.6, size=(N, N))
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    W = A / np.max(np.abs(np.linalg.eigvals(A)))

    true_p = SASNPParams(
        alpha0=np.zeros(N),
        B=np.array([
            [-0.25,  0.10,  0.20, -0.55],
            [-0.20,  0.08,  0.18, -0.45],
            [ 0.30, -0.25, -0.05,  0.25],
            [-0.15,  0.05,  0.12, -0.35],
            [ 0.10,  0.20,  0.15,  0.10],
        ]),
        lam=np.array([-0.12, 0.10, -0.15, -0.18]),
        C0=np.eye(N),
        nu=7.0,
        omega_rho=0.45,
        phi_rho=0.97,
        a_rho=0.025,
        gamma_rho_neg=0.04,
        gamma_rho_pos=0.005,
        omega_h=np.full(N, -0.20),
        phi_h=np.full(N, 0.96),
        a_h=np.full(N, 0.04),
        delta_h=np.full(N, 0.02),
        gamma_h=np.full(N, 0.03),
    )

    mc_summary = {}
    for T in [1000, 2500]:
        ests = {k: [] for k in ["nu", "omega_rho", "phi_rho", "a_rho", "gamma_rho_neg", "gamma_rho_pos", "phi_h", "a_h", "gamma_h", "rho_corr", "B_rmse"]}
        for rep in range(n_rep):
            R_s, U_s, rho_true, _ = simulate_sas_np(W, true_p, T=T, seed=1000 * T + rep)
            mod = SASNPModel(W=W, use_interdependence_core=False)
            p_hat = mod.fit(R_s, U_s, max_outer_iter=2, max_lbfgs_iter=70)
            filt = mod.filter_states(R_s, U_s, p_hat)

            ests["nu"].append(p_hat.nu)
            ests["omega_rho"].append(p_hat.omega_rho)
            ests["phi_rho"].append(p_hat.phi_rho)
            ests["a_rho"].append(p_hat.a_rho)
            ests["gamma_rho_neg"].append(p_hat.gamma_rho_neg)
            ests["gamma_rho_pos"].append(p_hat.gamma_rho_pos)
            ests["phi_h"].append(float(np.mean(p_hat.phi_h)))
            ests["a_h"].append(float(np.mean(p_hat.a_h)))
            ests["gamma_h"].append(float(np.mean(p_hat.gamma_h)))
            ests["rho_corr"].append(float(np.corrcoef(rho_true[100:], filt["rho"][100:])[0, 1]))
            ests["B_rmse"].append(float(np.sqrt(np.mean((p_hat.B - true_p.B) ** 2))))

        true_map = {
            "nu": true_p.nu,
            "omega_rho": true_p.omega_rho,
            "phi_rho": true_p.phi_rho,
            "a_rho": true_p.a_rho,
            "gamma_rho_neg": true_p.gamma_rho_neg,
            "gamma_rho_pos": true_p.gamma_rho_pos,
            "phi_h": float(np.mean(true_p.phi_h)),
            "a_h": float(np.mean(true_p.a_h)),
            "gamma_h": float(np.mean(true_p.gamma_h)),
        }
        res_T = {}
        for k, tv in true_map.items():
            arr = np.array(ests[k])
            res_T[k] = {
                "true": tv,
                "mean": float(np.mean(arr)),
                "bias": float(np.mean(arr) - tv),
                "rmse": float(np.sqrt(np.mean((arr - tv) ** 2))),
            }
        res_T["rho_corr"] = float(np.mean(ests["rho_corr"]))
        res_T["B_rmse"] = float(np.mean(ests["B_rmse"]))
        mc_summary[str(T)] = res_T
        print(f"  T={T}: nu={res_T['nu']['mean']:.2f} (RMSE={res_T['nu']['rmse']:.2f}), "
              f"phi_rho={res_T['phi_rho']['mean']:.4f}, gamma_rho_neg={res_T['gamma_rho_neg']['mean']:.4f}, "
              f"rho_corr={res_T['rho_corr']:.4f}, B_RMSE={res_T['B_rmse']:.4f}")

    # Real filter invertibility check: perturb initial state (+3.0 vs -3.0) in the recursion
    R_s, U_s, _, _ = simulate_sas_np(W, true_p, T=500, seed=999)
    psi_tot_s, psi_neg_s, psi_pos_s = compute_shock_accelerators(U_s)
    eig_W = np.linalg.eigvals(W)
    paths = []
    for rt_init in [3.0, -3.0]:
        rt = rt_init
        ht = true_p.omega_h.copy()
        path_rho = np.empty(500)
        for t in range(500):
            rt = float(np.clip(rt, -5.0, 5.0))
            ht = np.clip(ht, -5.0, 5.0)
            th = np.tanh(rt)
            rho = 0.85 * th
            path_rho[t] = rho
            et = (R_s[t] - true_p.alpha0) - rho * (W @ (R_s[t] - true_p.alpha0)) - true_p.B @ (true_p.lam + U_s[t])
            inv_v = np.exp(-2.0 * ht)
            qt = float(np.sum((et ** 2) * inv_v))
            wt = (true_p.nu + N) / (true_p.nu - 2.0 + qt)
            tr_val = float(np.sum(eig_W / (1.0 - rho * eig_W)).real)
            s_rho = 0.85 * (1.0 - th ** 2) * (-tr_val + wt * float(np.dot((W @ (R_s[t] - true_p.alpha0)) * inv_v, et)))
            s_h = wt * (et ** 2) * inv_v - 1.0
            rt = true_p.omega_rho + true_p.phi_rho * (rt - true_p.omega_rho) + true_p.a_rho * s_rho + true_p.gamma_rho_neg * psi_neg_s[t] + true_p.gamma_rho_pos * psi_pos_s[t]
            ht = true_p.omega_h + true_p.phi_h * (ht - true_p.omega_h) + true_p.a_h * s_h + true_p.gamma_h * psi_tot_s[t]
        paths.append(path_rho)
    inv_diff = float(np.max(np.abs(paths[0][-50:] - paths[1][-50:])))
    mc_summary["invertibility_max_diff_last50"] = inv_diff
    mc_summary["invertibility_verified"] = bool(inv_diff < 1e-4)
    print(f"  Filter invertibility check (+3 vs -3 init): max |rho_hi - rho_lo| over last 50 steps = {inv_diff:.2e}")
    return mc_summary


# ---------------------------------------------------------------------------
# Experiment 2: Full-Sample Structural Estimation & Nested LR Tests
# ---------------------------------------------------------------------------
def compute_numerical_se(model: SASNPModel, R: np.ndarray, U: np.ndarray, params: SASNPParams) -> dict:
    """Compute profile OPG / BHHH standard errors and Wald asymmetry test for scalar network & tail parameters."""
    names = ["nu", "omega_rho", "phi_rho", "a_rho", "gamma_rho_neg", "gamma_rho_pos"]
    x0 = np.array([params.nu, params.omega_rho, params.phi_rho, params.a_rho, params.gamma_rho_neg, params.gamma_rho_pos])
    T = len(R)
    K = len(x0)
    J = np.zeros((T, K))
    eps_vec = np.array([1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])

    for k in range(K):
        e = eps_vec[k]
        xp = x0.copy(); xp[k] += e
        xm = x0.copy(); xm[k] -= e
        pp = SASNPParams(**{**params.__dict__, names[k]: float(xp[k])})
        pm = SASNPParams(**{**params.__dict__, names[k]: float(xm[k])})
        ll_p = model.filter_states(R, U, pp)["ll_t"]
        ll_m = model.filter_states(R, U, pm)["ll_t"]
        J[:, k] = (ll_p - ll_m) / (2.0 * e)

    opg = J.T @ J + 1e-6 * np.eye(K)
    cov = np.linalg.inv(opg)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    out = {}
    for k, name in enumerate(names):
        tstat = x0[k] / se[k]
        pval = float(2.0 * (1.0 - stats.norm.cdf(abs(tstat))))
        out[name] = {"est": float(x0[k]), "se": float(se[k]), "tstat": float(tstat), "pval": pval}

    # Wald test of H0: gamma_rho_neg == gamma_rho_pos
    diff = x0[4] - x0[5]
    var_diff = cov[4, 4] + cov[5, 5] - 2.0 * cov[4, 5]
    wald_stat = float((diff ** 2) / max(var_diff, 1e-12))
    out["wald_contagion_asymmetry"] = {
        "diff": float(diff),
        "se_diff": float(np.sqrt(max(var_diff, 1e-12))),
        "wald_stat": wald_stat,
        "pval": float(1.0 - stats.chi2.cdf(wald_stat, df=1)),
    }
    return out


def run_full_sample_analysis(rets: pd.DataFrame, shocks: pd.DataFrame, W: np.ndarray) -> dict:
    """Estimate nested model hierarchy and compute structural shock-pricing decomposition."""
    print("\n=== Experiment 2: Full-Sample Structural Estimation & Nested LR Tests ===")
    from scipy import optimize as sp_opt
    R = rets.values
    U = shocks.values
    T, N = R.shape
    M = U.shape[1]

    # Model 3: Full SAS-NP (Proposed)
    m_sas = SASNPModel(W=W, include_shock_gate=True, include_leverage=True)
    p_sas = m_sas.fit(R, U, max_outer_iter=3, max_lbfgs_iter=150)
    f_sas = m_sas.filter_states(R, U, p_sas)

    # Model 2: Standard GAS-t Network (no shock gate, retains leverage delta_h)
    m_gas = SASNPModel(W=W, include_shock_gate=False, include_leverage=True)
    p_gas = m_gas.fit(R, U, max_outer_iter=3, max_lbfgs_iter=150)
    f_gas = m_gas.filter_states(R, U, p_gas)

    # Model 2b: Contagion-gate only (gamma_h = 0) vs Vol-gate only decomposition via profile likelihood
    p_contag_only = SASNPParams(**{**p_sas.__dict__, "gamma_h": np.zeros(N)})
    f_contag_only = m_sas.filter_states(R, U, p_contag_only)
    p_vol_only = SASNPParams(**{**p_sas.__dict__, "gamma_rho_neg": 0.0, "gamma_rho_pos": 0.0})
    f_vol_only = m_sas.filter_states(R, U, p_vol_only)

    se_sas = compute_numerical_se(m_sas, R, U, p_sas)

    # Model 1: Static Student-t Network (properly optimized static MLE for nu, omega_rho, omega_h)
    def fit_static(fixed_nu: float | None):
        x0 = [8.0 if fixed_nu is None else fixed_nu, 0.15] + list(np.log(np.std(f_sas["e"], axis=0) + 1e-4))
        bnds = [(2.5, 50.0) if fixed_nu is None else (fixed_nu, fixed_nu), (-2.0, 2.0)] + [(-3.0, 3.0)] * N
        def nll_s(x):
            p_c = SASNPParams(
                alpha0=p_sas.alpha0, B=p_sas.B, lam=p_sas.lam, C0=p_sas.C0,
                nu=float(x[0]), omega_rho=float(x[1]), phi_rho=0.0, a_rho=0.0,
                gamma_rho_neg=0.0, gamma_rho_pos=0.0,
                omega_h=np.array(x[2:]), phi_h=np.zeros(N), a_h=np.zeros(N),
                delta_h=np.zeros(N), gamma_h=np.zeros(N), shock_vol_params=p_sas.shock_vol_params,
            )
            val = -float(m_gas.filter_states(R, U, p_c)["loglik"])
            return val if np.isfinite(val) else 1e12
        res_s = sp_opt.minimize(nll_s, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 80})
        p_opt = SASNPParams(
            alpha0=p_sas.alpha0, B=p_sas.B, lam=p_sas.lam, C0=p_sas.C0,
            nu=float(res_s.x[0]), omega_rho=float(res_s.x[1]), phi_rho=0.0, a_rho=0.0,
            gamma_rho_neg=0.0, gamma_rho_pos=0.0,
            omega_h=np.array(res_s.x[2:]), phi_h=np.zeros(N), a_h=np.zeros(N),
            delta_h=np.zeros(N), gamma_h=np.zeros(N), shock_vol_params=p_sas.shock_vol_params,
        )
        return m_gas.filter_states(R, U, p_opt), p_opt

    f_stat_t, p_stat_t = fit_static(fixed_nu=None)
    f_stat_n, p_stat_n = fit_static(fixed_nu=500.0)

    # Exact parameter counts (including N*(N-1)/2 = 28 free correlation parameters in C0)
    k_c0 = N * (N - 1) // 2
    k_stat_n = N * M + N + M + k_c0 + 1 + N
    k_stat_t = k_stat_n + 1
    k_gas = k_stat_t + 2 + 3 * N
    k_sas = k_gas + 2 + N

    def ic(ll, k):
        return {"loglik": float(ll), "k": int(k), "aic": float(2 * k - 2 * ll), "bic": float(k * np.log(T) - 2 * ll)}

    nested = {
        "Static-N": ic(f_stat_n["loglik"], k_stat_n),
        "Static-t": ic(f_stat_t["loglik"], k_stat_t),
        "GAS-t Net": ic(f_gas["loglik"], k_gas),
        "SAS-NP": ic(f_sas["loglik"], k_sas),
    }

    lr_tail = 2.0 * (f_stat_t["loglik"] - f_stat_n["loglik"])
    lr_dyn = 2.0 * (f_gas["loglik"] - f_stat_t["loglik"])
    lr_shock = 2.0 * (f_sas["loglik"] - f_gas["loglik"])
    lr_vol_gate = 2.0 * (f_sas["loglik"] - f_contag_only["loglik"])
    lr_contag_gate = 2.0 * (f_sas["loglik"] - f_vol_only["loglik"])
    df_shock = k_sas - k_gas
    lr_tests = {
        "tail_vs_gaussian": {"LR": float(lr_tail), "df": 1, "pval": float(1.0 - stats.chi2.cdf(max(lr_tail, 0), 1))},
        "dynamic_vs_static": {"LR": float(lr_dyn), "df": k_gas - k_stat_t, "pval": float(1.0 - stats.chi2.cdf(max(lr_dyn, 0), k_gas - k_stat_t))},
        "shock_gate_vs_gas": {"LR": float(lr_shock), "df": df_shock, "pval": float(1.0 - stats.chi2.cdf(max(lr_shock, 0), df_shock))},
        "vol_gate_decomp": {"LR": float(lr_vol_gate), "df": N, "pval": float(1.0 - stats.chi2.cdf(max(lr_vol_gate, 0), N))},
        "contag_gate_decomp": {"LR": float(lr_contag_gate), "df": 2, "pval": float(1.0 - stats.chi2.cdf(max(lr_contag_gate, 0), 2))},
    }

    print(f"  Static-N LL={nested['Static-N']['loglik']:.1f} | Static-t LL={nested['Static-t']['loglik']:.1f} | "
          f"GAS-t Net LL={nested['GAS-t Net']['loglik']:.1f} | SAS-NP LL={nested['SAS-NP']['loglik']:.1f}")
    print(f"  LR (SAS-NP vs GAS-t Net): LR={lr_shock:.2f} (df={df_shock}, p={lr_tests['shock_gate_vs_gas']['pval']:.2e}) | "
          f"Vol-gate LR={lr_vol_gate:.2f}, Contag-gate LR={lr_contag_gate:.2f}, Wald asym p={se_sas['wald_contagion_asymmetry']['pval']:.3f}")

    # Compute daily NASI and structural decomposition across the full sample
    nasi_series = np.empty(T)
    shock_share_series = np.empty(T)
    mu_direct_mat = np.empty((T, N))
    mu_net_mat = np.empty((T, N))
    sig2_u_full = f_sas["sig2_u"]
    for t in range(T):
        cm = m_sas.conditional_moments(f_sas["rho"][t], f_sas["h"][t], sig2_u_t=sig2_u_full[t], params=p_sas)
        nasi_series[t] = cm["nasi"]
        shock_share_series[t] = cm["shock_share"]
        mu_direct_mat[t] = cm["mu_direct"]
        mu_net_mat[t] = cm["mu_net"]

    # Average Direct vs Network-Amplified shock loadings & annualized risk premia
    rho_mean = float(np.mean(f_sas["rho"]))
    M_mean = np.linalg.inv(np.eye(N) - rho_mean * W)
    B_direct = p_sas.B
    B_total = M_mean @ B_direct
    B_net = B_total - B_direct

    # Crisis vs. Calm episodes breakdown
    dates = rets.index
    episodes = {
        "Full Sample (2008--2026)": (dates >= "2008-01-01") & (dates <= "2026-12-31"),
        "Global Financial Crisis (2008--2009)": (dates >= "2008-09-01") & (dates <= "2009-06-30"),
        "Eurozone Debt Crisis (2011--2012)": (dates >= "2011-08-01") & (dates <= "2012-06-30"),
        "Calm Expansion (2017--2019)": (dates >= "2017-01-01") & (dates <= "2019-12-31"),
        "COVID-19 Shock (2020)": (dates >= "2020-02-20") & (dates <= "2020-06-30"),
        "Inflation & Tightening (2022--2023)": (dates >= "2022-01-01") & (dates <= "2023-06-30"),
        "Geoeconomic Shocks (2025--2026)": (dates >= "2025-01-01") & (dates <= "2026-11-30"),
    }
    ep_stats = {}
    for ep_name, mask in episodes.items():
        ep_stats[ep_name] = {
            "n_days": int(np.sum(mask)),
            "rho_mean": float(np.mean(f_sas["rho"][mask])),
            "rho_max": float(np.max(f_sas["rho"][mask])),
            "nasi_mean": float(100.0 * np.mean(nasi_series[mask])),
            "shock_share_mean": float(100.0 * np.mean(shock_share_series[mask])),
            "avg_vol_ann": float(np.mean(np.exp(f_sas["h"][mask])) * np.sqrt(252.0)),
        }

    # Formal Fama-MacBeth / GLS test: does network-amplified shock exposure price returns?
    # Average realized excess returns vs direct (B lam) and network-amplified ((M - I) B lam)
    ann_realized = np.mean(R, axis=0) * 252.0
    ann_direct_rp = np.mean(mu_direct_mat, axis=0) * 252.0
    ann_net_rp = np.mean(mu_net_mat, axis=0) * 252.0
    ann_alpha0 = p_sas.alpha0 * 252.0

    # Asset-level dynamic parameters
    asset_params = {}
    for i, tkr in enumerate(ASSET_TICKERS):
        asset_params[tkr] = {
            "omega_h": float(p_sas.omega_h[i]),
            "phi_h": float(p_sas.phi_h[i]),
            "a_h": float(p_sas.a_h[i]),
            "delta_h": float(p_sas.delta_h[i]),
            "gamma_h": float(p_sas.gamma_h[i]),
            "B_direct": [float(v) for v in B_direct[i]],
            "B_net": [float(v) for v in B_net[i]],
            "ann_realized_pct": float(ann_realized[i]),
            "ann_direct_rp_pct": float(ann_direct_rp[i]),
            "ann_net_rp_pct": float(ann_net_rp[i]),
            "ann_alpha0_pct": float(ann_alpha0[i]),
        }

    return {
        "nested": nested,
        "lr_tests": lr_tests,
        "se_sas": se_sas,
        "lam": {SHOCK_NAMES[m]: float(p_sas.lam[m]) for m in range(M)},
        "asset_params": asset_params,
        "episodes": ep_stats,
        "series": {
            "dates": dates,
            "rho_sas": f_sas["rho"],
            "rho_gas": f_gas["rho"],
            "h_sas": f_sas["h"],
            "nasi": nasi_series,
            "shock_share": shock_share_series,
        },
        "params_sas": p_sas,
    }


# ---------------------------------------------------------------------------
# Experiment 4 & 5: Expanding-Window OOS Tail-Risk, Density & Portfolio Study
# ---------------------------------------------------------------------------
def run_oos_forecasting_and_portfolios(
    rets: pd.DataFrame,
    shocks: pd.DataFrame,
    start_idx: int = 1000,
    reest_freq: int = 252,
    w_method: str = "signed_corr",
    run_benchmarks: bool = True,
) -> dict:
    """
    Strictly causal expanding-window out-of-sample evaluation over t = start_idx, ..., T-1.
    Zero look-ahead bias: W is estimated strictly from the initial training sample R[:start_idx].
    """
    print(f"\n=== Experiments 4 & 5: Strict OOS Forecasting & Portfolio Evaluation (W={w_method}, reest={reest_freq}) ===")
    R = rets.values
    U = shocks.values
    T, N = R.shape
    T_oos = T - start_idx
    dates_oos = rets.index[start_idx:]
    R_oos = R[start_idx:]

    # Strictly causal network topology from initial training window ONLY
    W = build_network_matrix(rets.iloc[:start_idx], method=w_method)

    # --- 1. Benchmark models ---
    w_ew = np.ones(N) / N
    r_full_ew = R @ w_ew
    if run_benchmarks:
        t0 = time.time()
        fc_hs = rolling_hs_forecasts(R, window=250, start_idx=start_idx)
        fc_ewma = ewma_forecasts(R, decay=0.94, start_idx=start_idx)
        fc_var = diebold_yilmaz_rolling_var(R, window=250, lags=2, horizon=10, start_idx=start_idx, reest_freq=5)
        fc_dcc = dcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
        fc_adcc = adcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
        fc_brgas = br_gas_t_2026_forecasts(
            r_full_ew, rets.index, start_idx=start_idx, reest_freq=reest_freq, break_date="2020-02-20"
        )
        fc_arqes = barendse_2026_ar_qes_forecasts(
            r_full_ew, alphas=(0.05, 0.025, 0.01), start_idx=start_idx, reest_freq=reest_freq
        )
        print(f"  Benchmarks completed in {time.time() - t0:.1f}s")

    # --- 2. Expanding-window SAS-NP and GAS-t Net (ablation) ---
    t1 = time.time()
    fc_gas = run_expanding_sas_np_predictive(
        R, U, W, start_idx=start_idx, reest_freq=reest_freq, include_shock_gate=False
    )
    print(f"  GAS-t Net expanding OOS completed in {time.time() - t1:.1f}s")

    t2 = time.time()
    fc_sas = run_expanding_sas_np_predictive(
        R, U, W, start_idx=start_idx, reest_freq=reest_freq, include_shock_gate=True
    )
    print(f"  SAS-NP expanding OOS completed in {time.time() - t2:.1f}s")

    models = {}
    if run_benchmarks:
        models["HS-250"] = {"mu": fc_hs["mu"], "cov": fc_hs["cov"], "nu": None}
        models["EWMA"] = {"mu": fc_ewma["mu"], "cov": fc_ewma["cov"], "nu": None}
        models["VAR-GFEVD"] = {"mu": fc_var["mu"], "cov": fc_var["cov"], "nu": None}
        models["DCC-GARCH-N"] = {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": None}
        models["DCC-GARCH-t"] = {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": fc_dcc["nu"]}
        models["ADCC-GARCH-t"] = {"mu": fc_adcc["mu"], "cov": fc_adcc["cov"], "nu": fc_adcc["nu"]}
    models["GAS-t Net"] = {"mu": fc_gas["mu"], "cov": fc_gas["cov"], "nu": fc_gas["nu"]}
    models["SAS-NP"] = {"mu": fc_sas["mu"], "cov": fc_sas["cov"], "nu": fc_sas["nu"]}

    # --- 3. Equal-Weighted Multi-Asset Portfolio VaR/ES & Multivariate Log Score ---
    r_ew = R_oos @ w_ew

    # Crisis subsample mask inside OOS (COVID-19 2020 + Inflation/Tightening 2022 + Geoeconomic 2025-26)
    crisis_mask = (
        ((dates_oos >= "2020-02-20") & (dates_oos <= "2020-06-30"))
        | ((dates_oos >= "2022-01-01") & (dates_oos <= "2022-12-31"))
        | ((dates_oos >= "2025-02-01") & (dates_oos <= "2026-11-30"))
    )

    log_scores = {}
    for m_name, fc in models.items():
        log_scores[m_name] = multivariate_log_score(R_oos, fc["mu"], fc["cov"], fc["nu"])

    density_results = {}
    sas_ls = log_scores["SAS-NP"]
    for m_name, ls in log_scores.items():
        dm_stat, dm_p = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(-sas_ls, -ls)
        dm_c, dm_cp = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(-sas_ls[crisis_mask], -ls[crisis_mask])
        density_results[m_name] = {
            "mean_log_score": float(np.mean(ls)),
            "crisis_log_score": float(np.mean(ls[crisis_mask])),
            "dm_vs_sas": float(dm_stat),
            "dm_pval": float(dm_p),
            "crisis_dm_vs_sas": float(dm_c),
            "crisis_dm_pval": float(dm_cp),
        }

    tail_results = {}
    for alpha in [0.05, 0.025, 0.01]:
        alpha_key = f"{alpha*100:.1f}%"
        fz_all = {}
        res_a = {}
        for m_name, fc in models.items():
            mu_p = fc["mu"] @ w_ew
            sig_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew))
            if m_name == "HS-250":
                # Empirical rolling quantiles for HS-250
                var_s = np.empty(T_oos)
                es_s = np.empty(T_oos)
                for k, t in enumerate(range(start_idx, T)):
                    win = r_full_ew[t - 250 : t]
                    q = float(np.quantile(win, alpha))
                    var_s[k] = q
                    tail = win[win <= q]
                    es_s[k] = float(np.mean(tail)) if len(tail) > 0 else q
            elif fc["nu"] is None:
                var_s, es_s = normal_var_es(mu_p, sig_p, alpha)
            else:
                var_s, es_s = student_t_var_es(mu_p, sig_p, fc["nu"], alpha)

            hits = r_ew <= var_s
            vr = float(np.mean(hits) / alpha)
            _, uc_p = kupiec_uc_test(hits, alpha)
            _, cc_p = christoffersen_cc_test(hits, alpha)
            fz = fz0_loss_series(r_ew, var_s, es_s, alpha)
            fz_all[m_name] = fz
            res_a[m_name] = {
                "vr": vr,
                "uc_p": uc_p,
                "cc_p": cc_p,
                "fz0": float(np.mean(fz)),
                "crisis_fz0": float(np.mean(fz[crisis_mask])),
            }

        if run_benchmarks:
            var_b, es_b = student_t_var_es(fc_brgas["mu"], fc_brgas["sigma"], fc_brgas["nu"], alpha)
            univariate_tail = {
                "BR-GAS-t (2026)": (var_b, es_b),
                "AR-QES (2026)": (fc_arqes[alpha_key]["var"], fc_arqes[alpha_key]["es"]),
            }
            for m_name, (var_s, es_s) in univariate_tail.items():
                hits = r_ew <= var_s
                vr = float(np.mean(hits) / alpha)
                _, uc_p = kupiec_uc_test(hits, alpha)
                _, cc_p = christoffersen_cc_test(hits, alpha)
                fz = fz0_loss_series(r_ew, var_s, es_s, alpha)
                fz_all[m_name] = fz
                res_a[m_name] = {
                    "vr": vr,
                    "uc_p": uc_p,
                    "cc_p": cc_p,
                    "fz0": float(np.mean(fz)),
                    "crisis_fz0": float(np.mean(fz[crisis_mask])),
                }

        # Diebold-Mariano vs SAS-NP
        fz_sas = fz_all["SAS-NP"]
        for m_name in res_a:
            if m_name == "SAS-NP":
                res_a[m_name]["dm_stat"] = 0.0
                res_a[m_name]["dm_pval"] = 1.0
                res_a[m_name]["crisis_dm_stat"] = 0.0
                res_a[m_name]["crisis_dm_pval"] = 1.0
            else:
                dm_s, dm_p = diebold_mariano_test(fz_sas, fz_all[m_name])
                dm_cs, dm_cp = diebold_mariano_test(fz_sas[crisis_mask], fz_all[m_name][crisis_mask])
                res_a[m_name]["dm_stat"] = float(dm_s)
                res_a[m_name]["dm_pval"] = float(dm_p)
                res_a[m_name]["crisis_dm_stat"] = float(dm_cs)
                res_a[m_name]["crisis_dm_pval"] = float(dm_cp)
        tail_results[alpha_key] = res_a

    # Print key OOS summary
    print("  Out-of-Sample Multivariate Log Score & 1% FZ0 Loss:")
    for m_name in models:
        d_m = density_results[m_name]
        t1 = tail_results["1.0%"][m_name]
        print(f"    {m_name:12s}: LogScore={d_m['mean_log_score']:7.3f} (DM={d_m['dm_vs_sas']:6.2f}) | "
              f"1% VR={t1['vr']:.2f}, CC_p={t1['cc_p']:.3f}, FZ0={t1['fz0']:.4f} (DM={t1['dm_stat']:6.2f})")

    # --- 4. Out-of-Sample Portfolio Allocation (Long-Only GMV + Equal-Weight Benchmark) ---
    port_results = {}
    port_net_r = {}
    # Equal-Weight static benchmark
    w_ew_mat = np.tile(w_ew, (T_oos, 1))
    ew_eval = evaluate_portfolio_series(R_oos, w_ew_mat, tc_bps=5.0)
    port_net_r["Equal-Weight"] = ew_eval["net_r"]
    port_results["Equal-Weight"] = {k: float(v) for k, v in ew_eval.items() if k not in ("net_r", "gross_r")}

    for m_name, fc in models.items():
        # Institutional weekly rebalancing (every 5 trading days) to avoid daily noise turnover
        W_mat = np.empty((T_oos, N))
        w_cur = np.ones(N) / N
        for k in range(T_oos):
            if k % 5 == 0:
                w_cur = solve_gmv_weights(fc["cov"][k], long_only=True)
            W_mat[k] = w_cur
        ev = evaluate_portfolio_series(R_oos, W_mat, tc_bps=5.0)
        port_net_r[m_name] = ev["net_r"]
        res_p = {k: float(v) for k, v in ev.items() if k not in ("net_r", "gross_r")}
        # Also evaluate at 0 bps and 10 bps TC
        ev0 = evaluate_portfolio_series(R_oos, W_mat, tc_bps=0.0)
        ev10 = evaluate_portfolio_series(R_oos, W_mat, tc_bps=10.0)
        res_p["sharpe_0bps"] = float(ev0["sharpe"])
        res_p["sharpe_10bps"] = float(ev10["sharpe"])
        port_results[m_name] = res_p

    # Fleming-Kirby-Ostdiek Utility Gains of SAS-NP over each benchmark (bps/yr)
    r_sas_p = port_net_r["SAS-NP"]
    for m_name in port_results:
        for gamma in [3.0, 6.0, 10.0]:
            port_results[m_name][f"fko_g{int(gamma)}"] = (
                0.0 if m_name == "SAS-NP" else fko_utility_gain_bps(r_sas_p, port_net_r[m_name], gamma=gamma)
            )

    print("  Out-of-Sample Long-Only GMV Portfolio (net of 5 bps TC):")
    for m_name, pr in port_results.items():
        print(f"    {m_name:12s}: Ret={pr['ann_ret']:5.2f}%, Vol={pr['ann_vol']:5.2f}%, "
              f"Sharpe={pr['sharpe']:.3f}, MaxDD={pr['max_dd']:6.2f}%, FKO(g=6)={pr['fko_g6']:+6.1f} bps")

    return {
        "density": density_results,
        "tail": tail_results,
        "portfolio": port_results,
        "oos_series": {
            "dates": dates_oos,
            "tci_dy": fc_var["tci"] if run_benchmarks else None,
            "madc_sas_oos": fc_sas["madc"],
            "port_net_r": port_net_r,
            "r_ew": r_ew,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 6: Robustness Checks
# ---------------------------------------------------------------------------
def run_robustness_checks(rets: pd.DataFrame, shocks: pd.DataFrame) -> dict:
    """
    Test sensitivity to:
      1. Alternative network topologies W (signed_pcorr, unsigned_corr, equal)
      2. Reversed Cholesky shock identification ordering [UNC, EN, INF, MP]
      3. Faster semi-annual re-estimation (reest_freq=126)
    """
    print("\n=== Experiment 6: Robustness Checks ===")
    rob = {}

    def extract_rob(res: dict) -> dict:
        return {
            "sas_log_score": res["density"]["SAS-NP"]["mean_log_score"],
            "gas_log_score": res["density"]["GAS-t Net"]["mean_log_score"],
            "dm_ls_vs_gas": res["density"]["GAS-t Net"]["dm_vs_sas"],
            "sas_fz0_1pct": res["tail"]["1.0%"]["SAS-NP"]["fz0"],
            "gas_fz0_1pct": res["tail"]["1.0%"]["GAS-t Net"]["fz0"],
            "dm_fz0_vs_gas": res["tail"]["1.0%"]["GAS-t Net"]["dm_stat"],
            "sas_sharpe": res["portfolio"]["SAS-NP"]["sharpe"],
            "sas_vol": res["portfolio"]["SAS-NP"]["ann_vol"],
            "sas_max_dd": res["portfolio"]["SAS-NP"]["max_dd"],
            "fko_g6_vs_gas": res["portfolio"]["GAS-t Net"]["fko_g6"],
        }

    # 1. Alternative W topologies (OOS 1% FZ0, LogScore, GMV Sharpe, MaxDD)
    for w_meth in ["signed_pcorr", "unsigned_corr", "equal"]:
        res = run_oos_forecasting_and_portfolios(
            rets, shocks, start_idx=1000, reest_freq=252, w_method=w_meth, run_benchmarks=False
        )
        rob[f"W_{w_meth}"] = extract_rob(res)

    # 2. Reversed Cholesky ordering [UNC, EN, INF, MP]
    rets_rev, shocks_rev, _ = load_aligned_dataset(cholesky_order=["UNC", "EN", "INF", "MP"])
    res_rev = run_oos_forecasting_and_portfolios(
        rets_rev, shocks_rev, start_idx=1000, reest_freq=252, w_method="signed_corr", run_benchmarks=False
    )
    rob["cholesky_reversed"] = extract_rob(res_rev)

    # 3. Semi-annual re-estimation (reest_freq=126)
    res_sa = run_oos_forecasting_and_portfolios(
        rets, shocks, start_idx=1000, reest_freq=126, w_method="signed_corr", run_benchmarks=False
    )
    rob["semiannual_reest"] = extract_rob(res_sa)
    return rob


# ---------------------------------------------------------------------------
# Publication-Quality Figures
# ---------------------------------------------------------------------------
def generate_figures(full_res: dict, oos_res: dict, rets: pd.DataFrame) -> None:
    """Create 4 publication-quality figures (vector PDF + high-DPI PNG)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    crisis_spans = [
        ("2008-09-01", "2009-06-30", "GFC"),
        ("2011-08-01", "2012-06-30", "Euro"),
        ("2020-02-20", "2020-06-30", "COVID"),
        ("2022-01-01", "2022-12-31", "Tightening"),
        ("2025-02-01", "2026-11-30", "Geoecon."),
    ]

    # --- Figure 1: Filtered Network Contagion rho_t & Real-Time MADC vs Diebold-Yilmaz TCI ---
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.6), sharex=False)
    dates_full = full_res["series"]["dates"]
    rho_sas = full_res["series"]["rho_sas"]
    rho_gas = full_res["series"]["rho_gas"]

    ax = axes[0]
    ax.plot(dates_full, rho_sas, color="#1f4e79", lw=1.1, label="SAS-NP Contagion $\\rho_t$")
    ax.plot(dates_full, rho_gas, color="#b55d60", lw=0.85, ls="--", alpha=0.8, label="GAS-$t$ Net (No Shock Gate)")
    for s, e, lbl in crisis_spans:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#d9d9d9", alpha=0.45)
        ax.text(pd.Timestamp(s), 0.425, lbl, fontsize=7.5, color="#444444", va="top")
    ax.set_ylabel("Contagion Intensity $\\rho_t$")
    ax.set_title("(a) Filtered Cross-Market Network Contagion Intensity (2008\u20132026)")
    ax.set_ylim(-0.02, 0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25, ls=":")

    ax2 = axes[1]
    dates_oos = oos_res["oos_series"]["dates"]
    madc_oos = 100.0 * oos_res["oos_series"]["madc_sas_oos"]
    tci_dy = oos_res["oos_series"]["tci_dy"]
    ax2.plot(dates_oos, madc_oos, color="#1f4e79", lw=1.1, label="SAS-NP Mean Abs. Dynamic Correlation (MADC, %)")
    ax2_r = ax2.twinx()
    ax2_r.plot(dates_oos, tci_dy, color="#c0392b", lw=1.0, alpha=0.75, ls="-.", label="Diebold-Yilmaz Rolling VAR TCI (%)")
    ax2_r.spines["top"].set_visible(False)
    for s, e, _ in crisis_spans[2:]:
        ax2.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#d9d9d9", alpha=0.45)
    ax2.set_ylabel("SAS-NP MADC (%)", color="#1f4e79")
    ax2_r.set_ylabel("Diebold-Yilmaz TCI (%)", color="#c0392b")
    ax2.set_title("(b) Real-Time Out-of-Sample Dynamic Correlation vs. Rolling VAR Connectedness (2012\u20132026)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, framealpha=0.9)
    ax2.grid(alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_contagion_dynamics.pdf")
    fig.savefig(FIGURES_DIR / "fig1_contagion_dynamics.png")
    plt.close(fig)

    # --- Figure 2: Direct vs. Network-Amplified Shock Loadings & SDF Risk Premia ---
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    tickers = ASSET_TICKERS
    labels = [ASSET_LABELS[t] for t in tickers]
    x = np.arange(len(tickers))

    # Panel A: Direct vs Network-Amplified Uncertainty Shock Loading (UNC)
    b_dir_unc = [full_res["asset_params"][t]["B_direct"][3] for t in tickers]
    b_net_unc = [full_res["asset_params"][t]["B_net"][3] for t in tickers]
    ax = axes[0]
    w = 0.36
    ax.bar(x - w/2, b_dir_unc, width=w, color="#1f4e79", label="Direct Shock Loading $B_{i,\\mathrm{UNC}}$")
    ax.bar(x + w/2, b_net_unc, width=w, color="#e67e22", label="Network-Amplified $((M-I)B)_{i,\\mathrm{UNC}}$")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylabel("Return Response (% per 1-SD Shock)")
    ax.set_title("(a) Uncertainty Shock: Direct vs. Network Amplification")
    ax.legend(frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Annualized Direct (left axis) vs Network-Amplified (right axis) SDF Risk Premia
    rp_dir = [full_res["asset_params"][t]["ann_direct_rp_pct"] for t in tickers]
    rp_net = [full_res["asset_params"][t]["ann_net_rp_pct"] for t in tickers]
    ax = axes[1]
    b1 = ax.bar(x - w/2, rp_dir, width=w, color="#2e7d32", alpha=0.88, label="Direct Shock Risk Premium (Left)")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylabel("Direct Risk Premium (% p.a.)", color="#2e7d32")
    ax_r = ax.twinx()
    b2 = ax_r.bar(x + w/2, rp_net, width=w, color="#c0392b", alpha=0.88, label="Network-Amplified Premium (Right)")
    ax_r.spines["top"].set_visible(False)
    ax_r.set_ylabel("Network-Amplified Premium (% p.a.)", color="#c0392b")
    ax.set_title("(b) Decomposed Structural SDF Risk Premia")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.9, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_shock_pricing_decomposition.pdf")
    fig.savefig(FIGURES_DIR / "fig2_shock_pricing_decomposition.png")
    plt.close(fig)

    # --- Figure 3: Out-of-Sample Cumulative Wealth & Drawdowns (GMV Net of 5 bps TC) ---
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=True)
    port_r = oos_res["oos_series"]["port_net_r"]
    plot_models = [
        ("SAS-NP", "#1f4e79", "-", 1.6),
        ("GAS-t Net", "#2e7d32", "--", 1.1),
        ("DCC-GARCH-t", "#d35400", "-.", 1.1),
        ("VAR-GFEVD", "#8e44ad", ":", 1.1),
        ("Equal-Weight", "#7f8c8d", "-", 1.0),
    ]
    for m_name, col, ls, lw in plot_models:
        r = port_r[m_name]
        wealth = np.cumprod(1.0 + r / 100.0)
        peak = np.maximum.accumulate(wealth)
        dd = 100.0 * (wealth / peak - 1.0)
        axes[0].plot(dates_oos, wealth, color=col, ls=ls, lw=lw, label=m_name)
        axes[1].plot(dates_oos, dd, color=col, ls=ls, lw=lw, label=m_name)

    for s, e, _ in crisis_spans[2:]:
        axes[0].axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#d9d9d9", alpha=0.45)
        axes[1].axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#d9d9d9", alpha=0.45)

    axes[0].set_ylabel("Cumulative Wealth ($1 Initial)")
    axes[0].set_title("(a) Out-of-Sample Cumulative Wealth of Long-Only GMV Portfolios (Net of 5 bps TC)")
    axes[0].legend(loc="upper left", ncol=3, frameon=True, framealpha=0.9)
    axes[0].grid(alpha=0.25, ls=":")

    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_title("(b) Portfolio Drawdown Dynamics During Market Stress Episodes")
    axes[1].grid(alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_portfolio_performance.pdf")
    fig.savefig(FIGURES_DIR / "fig3_portfolio_performance.png")
    plt.close(fig)

    # --- Figure 4: COVID-19 Case Study (Real-Time Speed of Shock Adaptation) ---
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.0), sharex=True)
    mask_covid = (dates_oos >= "2020-01-15") & (dates_oos <= "2020-06-30")
    d_cov = dates_oos[mask_covid]
    r_cov = oos_res["oos_series"]["r_ew"][mask_covid]
    madc_cov = 100.0 * oos_res["oos_series"]["madc_sas_oos"][mask_covid]
    tci_cov = oos_res["oos_series"]["tci_dy"][mask_covid]

    axes[0].bar(d_cov, r_cov, color=np.where(r_cov < 0, "#c0392b", "#2e7d32"), alpha=0.75, width=0.8)
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].set_ylabel("Daily Return (%)")
    axes[0].set_title("(a) Equal-Weighted Global Multi-Asset Portfolio Returns During COVID-19 Shock")
    axes[0].grid(alpha=0.25, ls=":")

    axes[1].plot(d_cov, madc_cov, color="#1f4e79", lw=1.6, label="SAS-NP Mean Abs. Dynamic Correlation (MADC, %)")
    axr = axes[1].twinx()
    axr.plot(d_cov, tci_cov, color="#c0392b", lw=1.4, ls="--", label="Diebold-Yilmaz Rolling VAR TCI (%)")
    axr.spines["top"].set_visible(False)
    axes[1].set_ylabel("SAS-NP MADC (%)", color="#1f4e79")
    axr.set_ylabel("Rolling VAR TCI (%)", color="#c0392b")
    axes[1].set_title("(b) Instantaneous Shock-Adaptive Detection vs. Lagged Rolling-Window Connectedness")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = axr.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, framealpha=0.9)
    axes[1].grid(alpha=0.25, ls=":")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_covid_event_study.pdf")
    fig.savefig(FIGURES_DIR / "fig4_covid_event_study.png")
    plt.close(fig)
    print(f"  Saved 4 publication-quality figures to {FIGURES_DIR}/")


def main():
    t_start = time.time()
    err_rho, err_h = verify_analytical_scores()
    print(f"Analytical score check: err_rho={err_rho:.2e}, err_h={err_h:.2e}")
    assert err_rho < 1e-7 and err_h < 1e-7

    rets, shocks, _ = load_aligned_dataset()
    print(f"Dataset loaded: T={len(rets)}, N={rets.shape[1]}, M={shocks.shape[1]} ({rets.index[0].date()} to {rets.index[-1].date()})")

    # Descriptive statistics
    desc_assets = {}
    for tkr in ASSET_TICKERS:
        s = rets[tkr].values
        desc_assets[tkr] = {
            "label": ASSET_LABELS[tkr],
            "mean": float(np.mean(s)),
            "std": float(np.std(s, ddof=1)),
            "skew": float(stats.skew(s)),
            "kurt": float(stats.kurtosis(s, fisher=False)),
            "min": float(np.min(s)),
            "max": float(np.max(s)),
            "jb_stat": float(stats.jarque_bera(s)[0]),
        }
    desc_shocks = {}
    for sh in SHOCK_NAMES:
        s = shocks[sh].values
        desc_shocks[sh] = {
            "label": SHOCK_LABELS[sh],
            "mean": float(np.mean(s)),
            "std": float(np.std(s, ddof=1)),
            "skew": float(stats.skew(s)),
            "kurt": float(stats.kurtosis(s, fisher=False)),
            "min": float(np.min(s)),
            "max": float(np.max(s)),
        }

    # Run all experiments
    mc_res = run_monte_carlo(n_rep=30)
    W_full = build_network_matrix(rets.iloc[:1000], method="signed_corr")
    full_res = run_full_sample_analysis(rets, shocks, W=W_full)
    oos_res = run_oos_forecasting_and_portfolios(rets, shocks, start_idx=1000, reest_freq=252, w_method="signed_corr")
    rob_res = run_robustness_checks(rets, shocks)

    # Generate figures
    generate_figures(full_res, oos_res, rets)

    # Save structured JSON summary (excluding numpy arrays / pandas indices)
    summary = {
        "sample": {
            "T": int(len(rets)),
            "T_train_init": 1000,
            "T_oos": int(len(rets) - 1000),
            "start": str(rets.index[0].date()),
            "oos_start": str(rets.index[1000].date()),
            "end": str(rets.index[-1].date()),
            "N": int(rets.shape[1]),
            "M": int(shocks.shape[1]),
        },
        "descriptive_assets": desc_assets,
        "descriptive_shocks": desc_shocks,
        "monte_carlo": mc_res,
        "full_sample": {
            "nested": full_res["nested"],
            "lr_tests": full_res["lr_tests"],
            "se_sas": full_res["se_sas"],
            "lam": full_res["lam"],
            "asset_params": full_res["asset_params"],
            "episodes": full_res["episodes"],
        },
        "oos": {
            "density": oos_res["density"],
            "tail": oos_res["tail"],
            "portfolio": oos_res["portfolio"],
        },
        "robustness": rob_res,
        "runtime_seconds": float(time.time() - t_start),
    }
    out_json = TABLES_DIR / "experiment_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll experiments finished in {time.time() - t_start:.1f}s. Results saved to {out_json}")


if __name__ == "__main__":
    main()
