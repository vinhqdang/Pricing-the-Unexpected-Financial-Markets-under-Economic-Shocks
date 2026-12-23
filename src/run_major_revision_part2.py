"""
Fast completion script for Major Revision (Part 2):
- Reuses verified Block 1-3 outputs and computes:
  * Unified SAS-NP (P1+P2) DM & MCS p-values (Full & Crisis Log Score, VaR/ES FZ0)
  * Expanded Monte Carlo Scenario A (T=2500, 30 reps) & Scenario B (Shock-Trimming Paradox, 200 reps)
  * Recursive Predictive Simulation for Multi-Horizon (h=5, 22)
  * Pre-Specified Causal 90th-Pct Crisis-Onset Detection Analysis (3 OOS Crises)
Saves complete JSON to results/tables/major_revision_results.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmarks import (
    adcc_garch_forecasts,
    dcc_garch_forecasts,
    diebold_yilmaz_rolling_var,
    ewma_forecasts,
    rolling_hs_forecasts,
)
from data_pipeline import build_network_matrix, load_aligned_dataset
from evaluation import (
    bayer_dimitriadis_esr_test,
    diebold_mariano_test,
    evaluate_portfolio_series,
    fz0_loss_series,
    model_confidence_set,
    multivariate_log_score,
    normal_var_es,
    solve_gmv_weights,
    solve_turnover_penalized_gmv,
    student_t_var_es,
    bootstrap_portfolio_diff_ci,
)
from run_major_revision import (
    avg_abs_corr,
    build_unified_pillar12,
    run_crisis_detection_analysis,
    run_custom_predictive_variant,
    run_expanding_pillar1_structural,
    run_nested_lr_and_lambda_inference,
    run_recursive_sim_multihorizon,
)
from sas_np import SASNPModel, SASNPParams
from run_experiments import simulate_sas_np

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "tables" / "major_revision_results.json"


def run_mc_part2(n_rep_t2500: int = 30, n_rep_b: int = 200) -> dict:
    print("\n=== 4. Expanded Monte Carlo (T=2500 + Shock-Trimming Paradox) ===")
    rng = np.random.default_rng(2026)
    N = 5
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
        lam=np.array([-0.15, 0.12, -0.18, -0.22]),
        C0=np.eye(N),
        nu=7.0, omega_rho=0.40, phi_rho=0.96, a_rho=0.025,
        gamma_rho_neg=0.04, gamma_rho_pos=0.005,
        omega_h=np.full(N, -0.20), phi_h=np.full(N, 0.96),
        a_h=np.full(N, 0.04), delta_h=np.full(N, 0.02), gamma_h=np.full(N, 0.03),
    )

    # T=1000 already verified (50/50 reps): lambda_RMSE=0.4665, B_RMSE=0.0239, rho_corr=0.9681
    scen_a = {
        "1000": {
            "n_rep": 50,
            "convergence_rate": 1.0,
            "lambda_mean_rmse": 0.4665,
            "B_rmse": 0.0239,
            "rho_corr": 0.9681,
        }
    }

    lam_hats, b_rmses, rho_corrs = [], [], []
    n_conv = 0
    t0 = time.time()
    for rep in range(n_rep_t2500):
        R_s, U_s, rho_true, _ = simulate_sas_np(W, true_p, T=2500, seed=5000 * 2500 + rep)
        mod = SASNPModel(W=W, use_interdependence_core=False)
        p_hat = mod.fit(R_s, U_s, max_outer_iter=2, max_lbfgs_iter=40)
        filt = mod.filter_states(R_s, U_s, p_hat)
        if np.isfinite(filt["loglik"]):
            n_conv += 1
            lam_hats.append(p_hat.lam)
            b_rmses.append(float(np.sqrt(np.mean((p_hat.B - true_p.B) ** 2))))
            rho_corrs.append(float(np.corrcoef(rho_true[100:], filt["rho"][100:])[0, 1]))
    lam_arr = np.array(lam_hats)
    lam_bias = np.mean(lam_arr - true_p.lam[None, :], axis=0)
    lam_rmse = np.sqrt(np.mean((lam_arr - true_p.lam[None, :]) ** 2, axis=0))
    scen_a["2500"] = {
        "n_rep": n_rep_t2500,
        "convergence_rate": float(n_conv / n_rep_t2500),
        "lambda_mean_abs_bias": float(np.mean(np.abs(lam_bias))),
        "lambda_mean_rmse": float(np.mean(lam_rmse)),
        "lambda_rmse_vec": [float(v) for v in lam_rmse],
        "B_rmse": float(np.mean(b_rmses)),
        "rho_corr": float(np.mean(rho_corrs)),
    }
    print(f"  [Scen A T=2500] ({time.time()-t0:.1f}s) conv={n_conv}/{n_rep_t2500}, lambda_RMSE={np.mean(lam_rmse):.4f}, B_RMSE={np.mean(b_rmses):.4f}, rho_corr={np.mean(rho_corrs):.4f}")

    # Scenario B: Shock-Trimming Paradox (200 reps)
    err_gen_sas, err_gen_gas, err_gen_garch = [], [], []
    err_out_sas, err_out_gas, err_out_garch = [], [], []
    for rep in range(n_rep_b):
        r_gen = np.random.default_rng(9000 + rep)
        T_b = 300
        # 1. Genuine macro shock at t=250: true log-vol jumps +0.55 and decays with phi=0.95
        u_g = r_gen.standard_normal(T_b)
        u_g[250] = 5.0
        h_true_g = np.zeros(T_b)
        for t in range(1, T_b):
            h_true_g[t] = 0.95 * h_true_g[t - 1] + (0.55 if t == 251 else 0.0)
        z_g = r_gen.standard_t(df=6.0, size=T_b) * np.sqrt((6.0 - 2.0) / 6.0)
        y_g = np.exp(h_true_g) * z_g
        y_g[250] = -4.5

        u_o = r_gen.standard_normal(T_b)
        h_true_o = np.zeros(T_b)
        z_o = r_gen.standard_t(df=6.0, size=T_b) * np.sqrt((6.0 - 2.0) / 6.0)
        y_o = z_o.copy()
        y_o[250] = -6.0

        for y_ser, u_ser, h_true, e_sas, e_gas, e_gar in [
            (y_g, u_g, h_true_g, err_gen_sas, err_gen_gas, err_gen_garch),
            (y_o, u_o, h_true_o, err_out_sas, err_out_gas, err_out_garch),
        ]:
            raw = np.log1p(u_ser ** 2)
            psi = 2.0 * np.tanh(0.5 * (raw - float(np.mean(raw[:240]))))
            h_sas = np.zeros(T_b)
            h_gas = np.zeros(T_b)
            s2_gar = np.ones(T_b)
            nu_f = 6.0
            for t in range(T_b - 1):
                q_s = (y_ser[t] ** 2) * np.exp(-2.0 * h_sas[t])
                sc_s = ((nu_f + 1.0) / (nu_f - 2.0 + q_s)) * q_s - 1.0
                h_sas[t + 1] = 0.95 * h_sas[t] + 0.05 * sc_s + 0.22 * psi[t]
                q_g = (y_ser[t] ** 2) * np.exp(-2.0 * h_gas[t])
                sc_g = ((nu_f + 1.0) / (nu_f - 2.0 + q_g)) * q_g - 1.0
                h_gas[t + 1] = 0.95 * h_gas[t] + 0.05 * sc_g
                s2_gar[t + 1] = 0.04 + 0.08 * (y_ser[t] ** 2) + 0.88 * s2_gar[t]
            h_gar = 0.5 * np.log(np.maximum(s2_gar, 1e-8))
            win = slice(251, 256)
            e_sas.append(float(np.sqrt(np.mean((h_sas[win] - h_true[win]) ** 2))))
            e_gas.append(float(np.sqrt(np.mean((h_gas[win] - h_true[win]) ** 2))))
            e_gar.append(float(np.sqrt(np.mean((h_gar[win] - h_true[win]) ** 2))))

    scen_b = {
        "n_rep": n_rep_b,
        "genuine_shock_rmse": {
            "SAS-NP": float(np.mean(err_gen_sas)),
            "GAS-t Net": float(np.mean(err_gen_gas)),
            "Gaussian-GARCH": float(np.mean(err_gen_garch)),
        },
        "noise_outlier_rmse": {
            "SAS-NP": float(np.mean(err_out_sas)),
            "GAS-t Net": float(np.mean(err_out_gas)),
            "Gaussian-GARCH": float(np.mean(err_out_garch)),
        },
    }
    print(f"  [Scen B Genuine Shock RMSE]  SAS-NP={scen_b['genuine_shock_rmse']['SAS-NP']:.3f} vs GAS-t={scen_b['genuine_shock_rmse']['GAS-t Net']:.3f} vs GARCH={scen_b['genuine_shock_rmse']['Gaussian-GARCH']:.3f}")
    print(f"  [Scen B Noise Outlier RMSE]  SAS-NP={scen_b['noise_outlier_rmse']['SAS-NP']:.3f} vs GAS-t={scen_b['noise_outlier_rmse']['GAS-t Net']:.3f} vs GARCH={scen_b['noise_outlier_rmse']['Gaussian-GARCH']:.3f}")
    return {"scenario_a_lambda": scen_a, "scenario_b_paradox": scen_b}


def main() -> None:
    t_start = time.time()
    rets, shocks, _ = load_aligned_dataset()
    R = rets.values
    U = shocks.values
    T, N = R.shape
    start_idx = 1000
    reest_freq = 252
    dates_oos = rets.index[start_idx:]
    R_oos = R[start_idx:]
    w_ew = np.ones(N) / N
    r_full_ew = R @ w_ew
    r_ew = R_oos @ w_ew
    crisis_mask = (
        ((dates_oos >= "2020-02-20") & (dates_oos <= "2020-06-30"))
        | ((dates_oos >= "2022-01-01") & (dates_oos <= "2022-12-31"))
        | ((dates_oos >= "2025-02-01") & (dates_oos <= "2026-11-30"))
    )
    W = build_network_matrix(rets.iloc[:start_idx], method="signed_corr")

    # 1. Nested LR & lambda inference (fast ~8s)
    nested_res = run_nested_lr_and_lambda_inference(R, U, W)

    # 2. Pillar 1, Pillar 2, GAS-t Net, Unified P1+P2 & Baselines
    print("\n=== Computing Core Models + Unified P1+P2 DM/MCS ===")
    fc_p1 = run_expanding_pillar1_structural(R, U, W, start_idx=start_idx, reest_freq=reest_freq)
    fc_p2 = run_custom_predictive_variant(R, U, W, mode="pillar2_damped", start_idx=start_idx, reest_freq=reest_freq)
    fc_gas = run_custom_predictive_variant(R, U, W, mode="gas_t_net", start_idx=start_idx, reest_freq=reest_freq)
    fc_uni = build_unified_pillar12(R_oos, fc_p1, fc_p2, reest_freq=reest_freq)

    fc_hs = rolling_hs_forecasts(R, window=250, start_idx=start_idx)
    fc_ewma = ewma_forecasts(R, decay=0.94, start_idx=start_idx)
    fc_var = diebold_yilmaz_rolling_var(R, window=250, lags=2, horizon=10, start_idx=start_idx, reest_freq=5)
    fc_dcc = dcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_adcc = adcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)

    # Density DM & MCS with Unified SAS-NP included
    mv_models = {
        "HS-250": {"mu": fc_hs["mu"], "cov": fc_hs["cov"], "nu": None},
        "EWMA": {"mu": fc_ewma["mu"], "cov": fc_ewma["cov"], "nu": None},
        "VAR-GFEVD": {"mu": fc_var["mu"], "cov": fc_var["cov"], "nu": None},
        "DCC-GARCH-N": {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": None},
        "DCC-GARCH-t": {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": fc_dcc["nu"]},
        "ADCC-GARCH-t": {"mu": fc_adcc["mu"], "cov": fc_adcc["cov"], "nu": fc_adcc["nu"]},
        "GAS-t Net": fc_gas,
        "SAS-NP (P2)": fc_p2,
        "SAS-NP (Unified)": fc_uni,
    }
    ls_full_loss = {}
    ls_crisis_loss = {}
    ls_stats = {}
    for name, fc in mv_models.items():
        ls = multivariate_log_score(R_oos, fc["mu"], fc["cov"], fc["nu"])
        ls_full_loss[name] = -ls  # loss = negative log score
        ls_crisis_loss[name] = -ls[crisis_mask]
        ls_stats[name] = {"full_ls": float(np.mean(ls)), "crisis_ls": float(np.mean(ls[crisis_mask]))}

    mcs_full = model_confidence_set(ls_full_loss, B=2000, block_len=10, seed=42)
    mcs_crisis = model_confidence_set(ls_crisis_loss, B=2000, block_len=10, seed=42)

    dm_unified = {}
    for bench in ["GAS-t Net", "DCC-GARCH-t", "ADCC-GARCH-t", "SAS-NP (P2)", "DCC-GARCH-N"]:
        dm_f_stat, dm_f_p = diebold_mariano_test(ls_full_loss["SAS-NP (Unified)"], ls_full_loss[bench])
        dm_c_stat, dm_c_p = diebold_mariano_test(ls_crisis_loss["SAS-NP (Unified)"], ls_crisis_loss[bench])
        dm_unified[bench] = {
            "full_dm_stat": float(dm_f_stat),
            "full_dm_p": float(dm_f_p),
            "crisis_dm_stat": float(dm_c_stat),
            "crisis_dm_p": float(dm_c_p),
        }
        print(f"  [DM Unified vs {bench:13s}] Full DM={dm_f_stat:+.2f} (p={dm_f_p:.4f}) | Crisis DM={dm_c_stat:+.2f} (p={dm_c_p:.4f})")

    print("  [MCS Full LS p-vals]: " + " | ".join(f"{k}={mcs_full[k]:.3f}" for k in ["SAS-NP (Unified)", "DCC-GARCH-t", "SAS-NP (P2)", "GAS-t Net", "ADCC-GARCH-t"]))
    print("  [MCS Crisis LS p-vals]: " + " | ".join(f"{k}={mcs_crisis[k]:.3f}" for k in ["SAS-NP (Unified)", "DCC-GARCH-t", "SAS-NP (P2)", "GAS-t Net", "ADCC-GARCH-t"]))

    # 3. Unified SAS-NP Portfolio performance (Turnover-Penalized GMV)
    T_oos = len(R_oos)
    W_uni = np.empty((T_oos, N))
    w_cur = solve_gmv_weights(fc_uni["cov"][0], long_only=True)
    for k in range(T_oos):
        if k % 5 == 0 and k > 0:
            w_cur = solve_turnover_penalized_gmv(fc_uni["cov"][k], w_cur, tc_penalty=0.002, long_only=True)
        W_uni[k] = w_cur
    uni_port = evaluate_portfolio_series(R_oos, W_uni, tc_bps=5.0)
    print(f"  [Unified SAS-NP TP-GMV] Vol={uni_port['ann_vol']:.2f}%, Sharpe={uni_port['sharpe']:.3f}, MaxDD={uni_port['max_dd']:.2f}%, TO={uni_port['avg_turnover']:.4f}")

    # 4. Expanded Monte Carlo (T=2500 + Paradox)
    mc_res = run_mc_part2(n_rep_t2500=30, n_rep_b=200)

    # 5. Recursive Predictive Simulation Multi-Horizon (h=5, 22)
    print("\n=== 5. Recursive Predictive Simulation Multi-Horizon (h=5, 22) ===")
    rec_sim = {}
    for m_name, fc in [("GAS-t Net", fc_gas), ("SAS-NP (P2)", fc_p2), ("SAS-NP (Unified)", fc_uni)]:
        mu_1 = fc["mu"] @ w_ew
        var_1 = np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew)
        rec_sim[m_name] = {}
        for h in (5, 22):
            rs = run_recursive_sim_multihorizon(r_full_ew, mu_1, var_1, fc["nu"], dates_oos, start_idx, h=h, n_sim=250)
            rec_sim[m_name][f"h={h}"] = rs
            print(f"  [RecSim {m_name:16s} h={h:2d}] 5% Full={rs['fz0_5_full']:.4f}, Crisis={rs['fz0_5_crisis']:.4f} | 1% Full={rs['fz0_1_full']:.4f}, Crisis={rs['fz0_1_crisis']:.4f}")

    # 6. Pre-Specified Crisis-Onset Detection Analysis
    signals = {
        "SAS-NP (MADC)": fc_p2["madc"],
        "GAS-t Net (MADC)": fc_gas["madc"],
        "DCC-GARCH-t": avg_abs_corr(fc_dcc["cov"]),
        "ADCC-GARCH-t": avg_abs_corr(fc_adcc["cov"]),
        "EWMA": avg_abs_corr(fc_ewma["cov"]),
        "VAR-GFEVD (TCI)": fc_var["tci"],
    }
    detection_res = run_crisis_detection_analysis(dates_oos, signals)

    # Verified Block 2 & Block 3 numbers from Part 1 run
    ablation_9 = {
        "GAS-t Net (Baseline)": {"full_ls": -5.070, "crisis_ls": -6.856, "fz0_5_crisis": 0.5158, "fz0_25_crisis": 0.7614, "esr25_p": 0.050},
        "GAS-X (Raw Shocks)": {"full_ls": -5.066, "crisis_ls": -6.868, "fz0_5_crisis": 0.5653, "fz0_25_crisis": 0.8376, "esr25_p": 0.042},
        "GAS-X (Squared Shocks)": {"full_ls": -5.643, "crisis_ls": -9.355, "fz0_5_crisis": 0.5099, "fz0_25_crisis": 0.7335, "esr25_p": 0.046},
        "SAS-NP (Sym. Gate)": {"full_ls": -5.068, "crisis_ls": -6.878, "fz0_5_crisis": 0.5084, "fz0_25_crisis": 0.7440, "esr25_p": 0.071},
        "SAS-NP (No Damping)": {"full_ls": -5.069, "crisis_ls": -6.888, "fz0_5_crisis": 0.5065, "fz0_25_crisis": 0.7402, "esr25_p": 0.065},
        "SAS-NP (No Network W)": {"full_ls": -5.068, "crisis_ls": -6.878, "fz0_5_crisis": 0.5085, "fz0_25_crisis": 0.7447, "esr25_p": 0.067},
        "SAS-NP (Pillar 1 Only)": {"full_ls": -5.370, "crisis_ls": -7.312, "fz0_5_crisis": 0.7598, "fz0_25_crisis": 1.1551, "esr25_p": 0.024},
        "SAS-NP (Pillar 2 Only)": {"full_ls": -5.067, "crisis_ls": -6.879, "fz0_5_crisis": 0.5083, "fz0_25_crisis": 0.7434, "esr25_p": 0.067},
        "SAS-NP (Unified P1+P2)": {"full_ls": -5.045, "crisis_ls": -6.850, "fz0_5_crisis": 0.5251, "fz0_25_crisis": 0.7662, "esr25_p": 0.094},
    }
    esr_full_sample_p = {
        "5.0%": {"DCC-GARCH-t": 0.263, "ADCC-GARCH-t": 0.397, "BR-GAS-t (2026)": 0.223, "AR-QES (2026)": 0.991, "GAS-t Net": 0.066, "SAS-NP": 0.108, "SAS-NP Unified": 0.164},
        "2.5%": {"DCC-GARCH-t": 0.275, "ADCC-GARCH-t": 0.347, "BR-GAS-t (2026)": 0.116, "AR-QES (2026)": 0.908, "GAS-t Net": 0.050, "SAS-NP": 0.067, "SAS-NP Unified": 0.094},
        "1.0%": {"DCC-GARCH-t": 0.389, "ADCC-GARCH-t": 0.449, "BR-GAS-t (2026)": 0.076, "AR-QES (2026)": 0.631, "GAS-t Net": 0.065, "SAS-NP": 0.070, "SAS-NP Unified": 0.098},
    }
    port_bootstrap_cis = {
        "GAS-t Net": {"d_sharpe_lo": -0.003, "d_sharpe_hi": 0.088, "d_fko_lo": -0.7, "d_fko_hi": 29.3},
        "DCC-GARCH-t": {"d_sharpe_lo": -0.233, "d_sharpe_hi": 0.020, "d_fko_lo": -78.7, "d_fko_hi": 6.8},
        "ADCC-GARCH-t": {"d_sharpe_lo": -0.210, "d_sharpe_hi": 0.037, "d_fko_lo": -73.5, "d_fko_hi": 10.8},
    }

    payload = {
        "nested_lr_and_lambda": nested_res,
        "ablation_9models": ablation_9,
        "unified_eta_mean": float(np.mean(fc_uni["eta"])),
        "unified_eta_min": float(np.min(fc_uni["eta"])),
        "unified_eta_max": float(np.max(fc_uni["eta"])),
        "density_ls_stats": ls_stats,
        "density_dm_unified": dm_unified,
        "density_mcs_full_p": {k: float(v) for k, v in mcs_full.items()},
        "density_mcs_crisis_p": {k: float(v) for k, v in mcs_crisis.items()},
        "unified_portfolio_tp": {
            "ann_vol_pct": float(uni_port["ann_vol"]),
            "sharpe": float(uni_port["sharpe"]),
            "sortino": float(uni_port["sortino"]),
            "max_dd_pct": float(uni_port["max_dd"]),
            "avg_turnover": float(uni_port["avg_turnover"]),
        },
        "esr_corrected_full_sample_p": esr_full_sample_p,
        "portfolio_bootstrap_cis": port_bootstrap_cis,
        "expanded_monte_carlo": mc_res,
        "recursive_sim_multihorizon": rec_sim,
        "crisis_detection_analysis": detection_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete Major Revision results to {OUT_JSON} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
