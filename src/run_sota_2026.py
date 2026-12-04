"""
Evaluate 2026 state-of-the-art (SOTA) benchmarks on the exact same out-of-sample
window (2012-2026, T_OOS = 3,689) as SAS-NP and merge into experiment_results.json:
  1. ADCC-GARCH-t (Cappiello et al., 2006; Cheong et al., 2026)
  2. BR-GAS-t (Gong & Zheng, 2026) - univariate portfolio tail-risk model
  3. AR-QES (Barendse, 2026) - univariate Neyman-orthogonal VaR/ES regression
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline import load_aligned_dataset, build_network_matrix
from sas_np import run_expanding_sas_np_predictive
from benchmarks import (
    adcc_garch_forecasts,
    br_gas_t_2026_forecasts,
    barendse_2026_ar_qes_forecasts,
)
from evaluation import (
    student_t_var_es,
    kupiec_uc_test,
    christoffersen_cc_test,
    fz0_loss_series,
    diebold_mariano_test,
    multivariate_log_score,
    solve_gmv_weights,
    evaluate_portfolio_series,
    fko_utility_gain_bps,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_JSON = os.path.join(REPO_ROOT, "results", "tables", "experiment_results.json")


def main() -> None:
    rets, shocks, _ = load_aligned_dataset()
    R = rets.values
    U = shocks.values
    T, N = R.shape
    start_idx = 1000
    reest_freq = 252
    T_oos = T - start_idx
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

    print(f"Loaded dataset: T={T}, N={N}, T_OOS={T_oos}, Crisis days={int(np.sum(crisis_mask))}")

    # 1. Recompute SAS-NP OOS predictions to obtain exact daily arrays for DM & FKO tests
    W = build_network_matrix(rets.iloc[:start_idx], method="signed_corr")
    t0 = time.time()
    fc_sas = run_expanding_sas_np_predictive(
        R, U, W, start_idx=start_idx, reest_freq=reest_freq, include_shock_gate=True
    )
    print(f"SAS-NP OOS recomputed in {time.time() - t0:.1f}s")

    # 2. Run 2026 SOTA Benchmark 1: ADCC-GARCH-t (Multivariate)
    t1 = time.time()
    fc_adcc = adcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    print(f"ADCC-GARCH-t completed in {time.time() - t1:.1f}s")

    # 3. Run 2026 SOTA Benchmark 2: BR-GAS-t (Gong & Zheng, 2026, Univariate Tail)
    t2 = time.time()
    fc_brgas = br_gas_t_2026_forecasts(
        r_full_ew, rets.index, start_idx=start_idx, reest_freq=reest_freq, break_date="2020-02-20"
    )
    print(f"BR-GAS-t (2026) completed in {time.time() - t2:.1f}s")

    # 4. Run 2026 SOTA Benchmark 3: AR-QES (Barendse, 2026, Univariate Tail)
    t3 = time.time()
    fc_arqes = barendse_2026_ar_qes_forecasts(
        r_full_ew, alphas=(0.05, 0.025, 0.01), start_idx=start_idx, reest_freq=reest_freq
    )
    print(f"AR-QES (2026) completed in {time.time() - t3:.1f}s")

    # Load existing experiment_results.json
    with open(RES_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    # --- Evaluate Multivariate Density Log Score (SAS-NP vs ADCC-GARCH-t) ---
    ls_sas = multivariate_log_score(R_oos, fc_sas["mu"], fc_sas["cov"], fc_sas["nu"])
    ls_adcc = multivariate_log_score(R_oos, fc_adcc["mu"], fc_adcc["cov"], fc_adcc["nu"])
    dm_ls, dm_ls_p = diebold_mariano_test(-ls_sas, -ls_adcc)
    dm_lsc, dm_lsc_p = diebold_mariano_test(-ls_sas[crisis_mask], -ls_adcc[crisis_mask])

    print(
        f"\n[Density] SAS-NP LogScore={np.mean(ls_sas):.4f} (saved={results['oos']['density']['SAS-NP']['mean_log_score']:.4f})"
    )
    print(
        f"[Density] ADCC-GARCH-t LogScore={np.mean(ls_adcc):.4f} (DM={dm_ls:.2f}, p={dm_ls_p:.4f}) | "
        f"Crisis={np.mean(ls_adcc[crisis_mask]):.4f} (DM={dm_lsc:.2f}, p={dm_lsc_p:.4f})"
    )

    results["oos"]["density"]["ADCC-GARCH-t"] = {
        "mean_log_score": float(np.mean(ls_adcc)),
        "crisis_log_score": float(np.mean(ls_adcc[crisis_mask])),
        "dm_vs_sas": float(dm_ls),
        "dm_pval": float(dm_ls_p),
        "crisis_dm_vs_sas": float(dm_lsc),
        "crisis_dm_pval": float(dm_lsc_p),
    }

    # --- Evaluate Tail Risk (5%, 2.5%, 1%) ---
    mu_sas_p = fc_sas["mu"] @ w_ew
    sig_sas_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc_sas["cov"], w_ew))

    mu_adcc_p = fc_adcc["mu"] @ w_ew
    sig_adcc_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc_adcc["cov"], w_ew))

    for alpha in (0.05, 0.025, 0.01):
        akey = f"{alpha*100:.1f}%"
        var_sas, es_sas = student_t_var_es(mu_sas_p, sig_sas_p, fc_sas["nu"], alpha)
        fz_sas = fz0_loss_series(r_ew, var_sas, es_sas, alpha)

        candidates = {}
        # ADCC-GARCH-t
        var_a, es_a = student_t_var_es(mu_adcc_p, sig_adcc_p, fc_adcc["nu"], alpha)
        candidates["ADCC-GARCH-t"] = (var_a, es_a)
        # BR-GAS-t (2026)
        var_b, es_b = student_t_var_es(fc_brgas["mu"], fc_brgas["sigma"], fc_brgas["nu"], alpha)
        candidates["BR-GAS-t (2026)"] = (var_b, es_b)
        # AR-QES (2026)
        candidates["AR-QES (2026)"] = (fc_arqes[akey]["var"], fc_arqes[akey]["es"])

        print(f"\n[Tail {akey}] SAS-NP FZ0={np.mean(fz_sas):.4f} (Crisis={np.mean(fz_sas[crisis_mask]):.4f})")
        for m_name, (v_s, e_s) in candidates.items():
            hits = r_ew <= v_s
            vr = float(np.mean(hits) / alpha)
            _, uc_p = kupiec_uc_test(hits, alpha)
            _, cc_p = christoffersen_cc_test(hits, alpha)
            fz = fz0_loss_series(r_ew, v_s, e_s, alpha)
            dm_s, dm_p = diebold_mariano_test(fz_sas, fz)
            dm_cs, dm_cp = diebold_mariano_test(fz_sas[crisis_mask], fz[crisis_mask])
            results["oos"]["tail"][akey][m_name] = {
                "vr": vr,
                "uc_p": float(uc_p),
                "cc_p": float(cc_p),
                "fz0": float(np.mean(fz)),
                "crisis_fz0": float(np.mean(fz[crisis_mask])),
                "dm_stat": float(dm_s),
                "dm_pval": float(dm_p),
                "crisis_dm_stat": float(dm_cs),
                "crisis_dm_pval": float(dm_cp),
            }
            print(
                f"  {m_name:16s}: VR={vr:.2f}, UC_p={uc_p:.3f}, CC_p={cc_p:.3f}, "
                f"FZ0={np.mean(fz):.4f} (DM={dm_s:+.2f}, p={dm_p:.3f}) | "
                f"Crisis FZ0={np.mean(fz[crisis_mask]):.4f} (DM={dm_cs:+.2f}, p={dm_cp:.3f})"
            )

    # --- Evaluate Long-Only GMV Portfolio (SAS-NP vs ADCC-GARCH-t) ---
    def run_gmv(cov_arr: np.ndarray) -> tuple[dict, np.ndarray]:
        W_mat = np.empty((T_oos, N))
        w_cur = np.ones(N) / N
        for k in range(T_oos):
            if k % 5 == 0:
                w_cur = solve_gmv_weights(cov_arr[k], long_only=True)
            W_mat[k] = w_cur
        ev5 = evaluate_portfolio_series(R_oos, W_mat, tc_bps=5.0)
        ev0 = evaluate_portfolio_series(R_oos, W_mat, tc_bps=0.0)
        ev10 = evaluate_portfolio_series(R_oos, W_mat, tc_bps=10.0)
        res_p = {k: float(v) for k, v in ev5.items() if k not in ("net_r", "gross_r")}
        res_p["sharpe_0bps"] = float(ev0["sharpe"])
        res_p["sharpe_10bps"] = float(ev10["sharpe"])
        return res_p, ev5["net_r"]

    _, r_sas_p = run_gmv(fc_sas["cov"])
    adcc_port, r_adcc_p = run_gmv(fc_adcc["cov"])
    for gamma in (3.0, 6.0, 10.0):
        adcc_port[f"fko_g{int(gamma)}"] = float(fko_utility_gain_bps(r_sas_p, r_adcc_p, gamma=gamma))
    results["oos"]["portfolio"]["ADCC-GARCH-t"] = adcc_port

    print(
        f"\n[Portfolio] ADCC-GARCH-t: Ret={adcc_port['ann_ret']:.2f}%, Vol={adcc_port['ann_vol']:.2f}%, "
        f"Sharpe={adcc_port['sharpe']:.3f} (0bps={adcc_port['sharpe_0bps']:.3f}), "
        f"Sortino={adcc_port['sortino']:.3f}, MaxDD={adcc_port['max_dd']:.2f}%, "
        f"TO={adcc_port['avg_turnover']:.3f}, FKO(g=6)={adcc_port['fko_g6']:+.1f} bps"
    )

    with open(RES_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nMerged 2026 SOTA results into {RES_JSON}")


if __name__ == "__main__":
    main()
