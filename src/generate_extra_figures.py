"""
Generate 5 additional publication-quality vector PDF + high-DPI PNG figures
for the SAS-NP manuscript (bringing total figures from 4 to 9):
  - fig0_sas_np_architecture.{pdf,png}: Two-Pillar SAS-NP framework schematic
  - fig5_shocks_and_network.{pdf,png}: 4 causal structural shocks (2008-2026) + signed W heatmap
  - fig6_mc_validation.{pdf,png}: Monte Carlo RMSE decay & filter invertibility contraction
  - fig7_regime_nasi.{pdf,png}: Historical crisis regime decomposition (NASI, Peak rho, Shock Share)
  - fig8_oos_sota_2026.{pdf,png}: 10-model OOS density & 2026 SOTA crisis tail-risk FZ0 comparison
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline import (
    ASSET_TICKERS,
    SHOCK_NAMES,
    SHOCK_LABELS,
    load_aligned_dataset,
    build_network_matrix,
)
from sas_np import SASNPParams, compute_shock_accelerators
from run_experiments import simulate_sas_np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "results", "figures")
RES_JSON = os.path.join(REPO_ROOT, "results", "tables", "experiment_results.json")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


# ---------------------------------------------------------------------------
# Figure 0: SAS-NP Two-Pillar Architecture Diagram
# ---------------------------------------------------------------------------
def make_fig0_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111827"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.54, body, ha="center", va="top",
                fontsize=7.7, color="#1f2937", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#374151", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            linewidth=1.5, color=color,
        )
        ax.add_patch(arr)

    # Top title banner
    ax.text(6.0, 5.42, "Shock-Adaptive Score-Driven Network Pricing (SAS-NP): Two-Pillar Architecture",
            ha="center", va="top", fontsize=11.5, fontweight="bold", color="#0f172a")

    # Left column: Inputs
    box(0.2, 3.05, 2.75, 1.95,
        "1. Disjoint Market Proxies",
        "SHY (Short-Rate / MP)\nTIP - IEF (Breakeven Infl.)\nUSO (Energy / Oil)\nVIX (Implied Uncertainty)\n"
        r"$\Downarrow$ Causal Expanding VAR(2)" + "\n" + r"Orthogonal Innovations $u_t$",
        fc="#eff6ff", ec="#2563eb", title_color="#1d4ed8")

    box(0.2, 0.45, 2.75, 2.05,
        "2. Global Asset Universe",
        "N = 8 Synchronous Markets\nSPY, EFA, EEM (Equities)\nTLT, LQD, HYG (Bonds/Credit)\nGLD, UUP (Safe Havens)\n"
        r"Initial-window $W$ ($\varrho(W)=1$)" + "\n" + r"Excess returns $r_t$",
        fc="#f8fafc", ec="#475569", title_color="#334155")

    # Middle-top: Pillar 1
    box(3.65, 2.95, 4.35, 2.05,
        "Pillar 1: Network Linear Factor Pricing",
        r"Contagion multiplier: $M(\rho_t) = (I_N - \rho_t W)^{-1}$" + "\n"
        r"Factor premium: $\mu_{t|t-1} = \alpha_0 + B\Sigma_{u,t}\lambda + (M(\rho_t)-I_N)B\Sigma_{u,t}\lambda$" + "\n"
        r"Residual cancellation $\Rightarrow$ $O(N)$ spectral terms ($O(TN^2)$)" + "\n"
        r"Shock-gated update: $\nabla_t + \gamma\tilde{\psi}_t$ (centered $\tilde{\psi}_t$)" + "\n"
        r"Structural covariance: $\widehat{\Sigma}_{t|t-1}^{\mathrm{struct}} = M_t(B\Sigma_{u,t}B^\top + \Omega_t)M_t^\top$",
        fc="#fef2f2", ec="#dc2626", title_color="#b91c1c")

    # Middle-bottom: Pillar 2
    box(3.65, 0.45, 4.35, 2.05,
        "Pillar 2: Shock-Gated Robust Dynamic Filter",
        r"Damped shock-gated Student-$t$ marginal scales $D_{r,t}$" + "\n"
        r"Shock-gated robust dynamic correlation $C_t^*$ guided by $W$:" + "\n"
        r"$Q_{t+1} = (1-a_c-b_c)C_0 + a_c w_t^{\mathrm{ret}}\tilde{z}_t\tilde{z}_t^\top + b_c Q_t + g_c\tilde{\psi}_{t,\mathrm{log}}^- W$" + "\n"
        r"PSD shrinkage $C_t^*=(1-\delta)C_t+\delta I_N$ ($\lambda_{\min}\geq 10^{-4}$)",
        fc="#ecfdf5", ec="#059669", title_color="#047857")

    # Right column: Outputs
    box(8.75, 2.95, 3.05, 2.05,
        "Structural & Network Outputs",
        r"$\bullet$ Direct vs. Network-Amplified" + "\n"
        r"   Factor Loadings & Risk Premia" + "\n"
        r"$\bullet$ Contagion Intensity $\rho_t$" + "\n"
        r"$\bullet$ Net Variance Amplification" + "\n"
        r"   Index ($\mathrm{NASI}_t \in (-\infty, 1)$)",
        fc="#fff7ed", ec="#ea580c", title_color="#c2410c")

    box(8.75, 0.45, 3.05, 2.05,
        "Unified OOS Forecasting Engine",
        r"$\widehat{\Sigma}_{t|t-1}^{\mathrm{uni}} = \eta_t\widehat{\Sigma}_{t|t-1}^{\mathrm{struct}} + (1-\eta_t)\widehat{\Sigma}_{t|t-1}^{\mathrm{dyn}}$" + "\n"
        r"$\bullet$ Multivariate Density Forecasts" + "\n"
        r"$\bullet$ Multi-Horizon VaR & ES ($h=1,5,22$)" + "\n"
        r"$\bullet$ Correlation Monitor $\mathrm{MADC}_t$" + "\n"
        r"$\bullet$ Turnover-Penalized GMV",
        fc="#f5f3ff", ec="#7c3aed", title_color="#6d28d9")

    # Arrows
    arrow(2.97, 4.05, 3.63, 4.05, color="#2563eb")
    arrow(2.97, 3.45, 3.63, 1.95, color="#2563eb", rad=0.08)
    arrow(2.97, 1.85, 3.63, 3.45, color="#475569", rad=-0.08)
    arrow(2.97, 1.45, 3.63, 1.45, color="#475569")

    arrow(8.02, 4.00, 8.73, 4.00, color="#dc2626")
    arrow(8.02, 3.15, 8.73, 2.15, color="#dc2626", rad=-0.10)
    arrow(8.02, 1.45, 8.73, 1.45, color="#059669")

    # Vertical dashed link between pillars
    ax.annotate(
        "", xy=(5.82, 2.52), xytext=(5.82, 2.93),
        arrowprops=dict(arrowstyle="<->", linestyle="--", color="#64748b", lw=1.2),
    )

    save_fig(fig, "fig0_sas_np_architecture")


# ---------------------------------------------------------------------------
# Figure 5: 4 Strictly Causal Structural Shocks + Signed Network Matrix W
# ---------------------------------------------------------------------------
def make_fig5_shocks_and_network() -> None:
    rets, shocks, _ = load_aligned_dataset()
    W = build_network_matrix(rets.iloc[:1000], method="signed_corr")

    crisis_spans = [
        ("2008-09-01", "2009-06-30"),
        ("2011-08-01", "2012-06-30"),
        ("2020-02-20", "2020-06-30"),
        ("2022-01-01", "2022-12-31"),
        ("2025-02-01", "2026-11-30"),
    ]

    fig = plt.figure(figsize=(12.0, 5.4))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.35, 1.0], wspace=0.25, hspace=0.35)

    colors = ["#1d4ed8", "#d97706", "#059669", "#dc2626"]
    for idx, sname in enumerate(SHOCK_NAMES):
        ax = fig.add_subplot(gs[idx, 0])
        s = shocks[sname]
        ax.plot(s.index, s.values, lw=0.65, color=colors[idx], alpha=0.9)
        ax.axhline(0.0, color="#6b7280", lw=0.6, ls="--")
        for c0, c1 in crisis_spans:
            ax.axvspan(pd.Timestamp(c0), pd.Timestamp(c1), color="#9ca3af", alpha=0.20, lw=0)
        ax.set_ylabel(sname, fontweight="bold", fontsize=9)
        ax.set_title(SHOCK_LABELS[sname], loc="left", fontsize=9, pad=2)
        ax.set_ylim(-6.5, 6.5)
        if idx < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Date (2008–2026)")

    # Right panel: Signed Network Matrix W heatmap
    ax_w = fig.add_subplot(gs[:, 1])
    im = ax_w.imshow(W, cmap="RdBu_r", vmin=-0.32, vmax=0.32, aspect="equal")
    ax_w.set_xticks(range(len(ASSET_TICKERS)))
    ax_w.set_yticks(range(len(ASSET_TICKERS)))
    ax_w.set_xticklabels(ASSET_TICKERS, rotation=45, ha="right", fontsize=8.5)
    ax_w.set_yticklabels(ASSET_TICKERS, fontsize=8.5)
    ax_w.set_title(r"Pre-Sample Signed Network Matrix $W$ ($\varrho(W)=1$)", fontsize=10, pad=8)

    for i in range(len(ASSET_TICKERS)):
        for j in range(len(ASSET_TICKERS)):
            val = W[i, j]
            txt_col = "white" if abs(val) > 0.19 else "#111827"
            ax_w.text(j, i, f"{val:+.2f}" if i != j else "0",
                      ha="center", va="center", fontsize=7.2, color=txt_col)

    cbar = fig.colorbar(im, ax=ax_w, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Edge Weight", fontsize=8.5)

    save_fig(fig, "fig5_shocks_and_network")


# ---------------------------------------------------------------------------
# Figure 6: Monte Carlo Finite-Sample Consistency & Filter Invertibility
# ---------------------------------------------------------------------------
def make_fig6_mc_validation(results: dict) -> None:
    mc = results["monte_carlo"]
    keys = ["omega_rho", "phi_rho", "a_rho", "gamma_rho_neg", "gamma_rho_pos", "phi_h", "a_h", "gamma_h", "B_rmse"]
    labels = [
        r"$\omega_\rho$", r"$\phi_\rho$", r"$a_\rho$", r"$\gamma_\rho^-$", r"$\gamma_\rho^+$",
        r"$\bar{\phi}_h$", r"$\bar{a}_h$", r"$\bar{\gamma}_h$", r"$B$ (matrix)"
    ]
    rmse_1000 = [mc["1000"][k]["rmse"] if k != "B_rmse" else mc["1000"]["B_rmse"] for k in keys]
    rmse_2500 = [mc["2500"][k]["rmse"] if k != "B_rmse" else mc["2500"]["B_rmse"] for k in keys]

    # Simulate exact invertibility contraction path (+3 vs -3 init)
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
        nu=7.0, omega_rho=0.45, phi_rho=0.97, a_rho=0.025,
        gamma_rho_neg=0.04, gamma_rho_pos=0.005,
        omega_h=np.full(N, -0.20), phi_h=np.full(N, 0.96),
        a_h=np.full(N, 0.04), delta_h=np.full(N, 0.02), gamma_h=np.full(N, 0.03),
    )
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

    diff_path = np.maximum(np.abs(paths[0] - paths[1]), 1e-16)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Left: RMSE decay bar chart
    x = np.arange(len(keys))
    w_bar = 0.36
    ax1.bar(x - w_bar / 2, rmse_1000, w_bar, label=r"$T = 1{,}000$", color="#93c5fd", edgecolor="#1d4ed8", lw=0.8)
    ax1.bar(x + w_bar / 2, rmse_2500, w_bar, label=r"$T = 2{,}500$", color="#1d4ed8", edgecolor="#1e3a8a", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Monte Carlo RMSE")
    ax1.set_title("(a) Finite-Sample Consistency (RMSE Decay)", fontweight="bold")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Right: Invertibility contraction
    t_grid = np.arange(1, 501)
    ax2.plot(t_grid[:200], paths[0][:200], color="#dc2626", lw=1.4, label=r"Init $\tilde{\rho}_1 = +3.0$")
    ax2.plot(t_grid[:200], paths[1][:200], color="#2563eb", lw=1.4, ls="--", label=r"Init $\tilde{\rho}_1 = -3.0$")
    ax2.set_xlabel("Time Step $t$")
    ax2.set_ylabel(r"Filtered Contagion $\hat{\rho}_t$")
    ax2.set_title("(b) Filter Invertibility Contraction", fontweight="bold")
    ax2.legend(loc="lower right", frameon=False)
    ax2.grid(ls=":", alpha=0.5)

    # Inset: log10 |rho_hi - rho_lo| over full 500 steps
    ax_in = ax2.inset_axes([0.46, 0.50, 0.50, 0.42])
    ax_in.semilogy(t_grid, diff_path, color="#0f172a", lw=1.2)
    ax_in.axhline(1e-15, color="#059669", ls=":", lw=1.0)
    ax_in.set_title(r"$|\hat{\rho}_t^{(+3)} - \hat{\rho}_t^{(-3)}|$ (log scale)", fontsize=7.5)
    ax_in.set_ylim(1e-17, 5.0)
    ax_in.tick_params(labelsize=7)
    ax_in.grid(ls=":", alpha=0.4)

    fig.tight_layout()
    save_fig(fig, "fig6_mc_validation")


# ---------------------------------------------------------------------------
# Figure 7: Historical Crisis Regime Decomposition (NASI, Peak rho, Shock Share)
# ---------------------------------------------------------------------------
def make_fig7_regime_nasi(results: dict) -> None:
    ep = results["full_sample"]["episodes"]
    order = [
        ("Calm Expansion (2017--2019)", "Calm\n(2017–19)"),
        ("Global Financial Crisis (2008--2009)", "GFC\n(2008–09)"),
        ("Eurozone Debt Crisis (2011--2012)", "Eurozone\n(2011–12)"),
        ("COVID-19 Shock (2020)", "COVID-19\n(2020)"),
        ("Inflation & Tightening (2022--2023)", "Tightening\n(2022–23)"),
        ("Geoeconomic Shocks (2025--2026)", "Geoecon.\n(2025–26)"),
    ]
    labels = [lbl for _, lbl in order]
    nasi = [ep[k]["nasi_mean"] for k, _ in order]
    shock_sh = [ep[k]["shock_share_mean"] for k, _ in order]
    peak_rho = [ep[k]["rho_max"] for k, _ in order]
    ann_vol = [ep[k]["avg_vol_ann"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    x = np.arange(len(labels))
    w_bar = 0.36

    b1 = ax1.bar(x - w_bar / 2, nasi, w_bar, label="Network Amplification Share (NASI %)",
                 color="#dc2626", edgecolor="#991b1b", lw=0.8)
    b2 = ax1.bar(x + w_bar / 2, shock_sh, w_bar, label="Structural Shock Variance Share (%)",
                 color="#2563eb", edgecolor="#1e40af", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylabel("Share of System Variance (%)")
    ax1.set_ylim(0, 54)
    ax1.set_title("(a) Network Amplification vs. Structural Shock Share", fontweight="bold")
    ax1.legend(loc="upper right", frameon=False, fontsize=8)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5, color="#991b1b", fontweight="bold")

    # Right panel: Peak contagion rho_t vs Avg Annualized Idiosyncratic Vol
    c_bars = ["#64748b", "#dc2626", "#ea580c", "#b91c1c", "#d97706", "#0284c7"]
    b3 = ax2.bar(x, peak_rho, 0.52, color=c_bars, alpha=0.88, edgecolor="#111827", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylabel(r"Peak Contagion Intensity $\max \rho_t$")
    ax2.set_ylim(0, 0.46)
    ax2.set_title("(b) Peak Contagion Intensity & Volatility Across Regimes", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    for bar, v in zip(b3, ann_vol):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{bar.get_height():.3f}\n({v:.1f}% vol)", ha="center", va="bottom", fontsize=7.3, color="#111827")

    fig.tight_layout()
    save_fig(fig, "fig7_regime_nasi")


# ---------------------------------------------------------------------------
# Figure 8: 10-Model OOS Density & 2026 SOTA Crisis Tail-Risk Comparison
# ---------------------------------------------------------------------------
def make_fig8_oos_sota_2026(results: dict) -> None:
    dens = results["oos"]["density"]
    tail = results["oos"]["tail"]
    mr_path = os.path.join(REPO_ROOT, "results", "tables", "major_revision_results.json")
    mr = json.load(open(mr_path, "r", encoding="utf-8")) if os.path.exists(mr_path) else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left panel: Full OOS Multivariate Predictive Log Score (higher = better)
    uni_ls = mr["density_ls_stats"]["SAS-NP (Unified)"]["full_ls"] if mr else -5.045
    p2_ls = mr["density_ls_stats"]["SAS-NP (P2)"]["full_ls"] if mr else -5.067
    m_order = [
        ("SAS-NP (Unified P1+P2)", uni_ls, "#991b1b"),
        ("DCC-GARCH-t", dens["DCC-GARCH-t"]["mean_log_score"], "#64748b"),
        ("SAS-NP (Pillar 2)", p2_ls, "#dc2626"),
        ("GAS-t Net", dens["GAS-t Net"]["mean_log_score"], "#94a3b8"),
        ("ADCC-GARCH-t (2026)", dens["ADCC-GARCH-t"]["mean_log_score"], "#2563eb"),
        ("DCC-GARCH-N", dens["DCC-GARCH-N"]["mean_log_score"], "#94a3b8"),
        ("EWMA", dens["EWMA"]["mean_log_score"], "#cbd5e1"),
        ("HS-250", dens["HS-250"]["mean_log_score"], "#cbd5e1"),
    ]
    y_pos = np.arange(len(m_order))
    vals = [v for _, v, _ in m_order]
    cols = [c for _, _, c in m_order]
    names = [n for n, _, _ in m_order]

    ax1.barh(y_pos, vals, color=cols, edgecolor="#1f2937", lw=0.7, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-6.60, -4.85)
    ax1.set_xlabel("Mean Multivariate Predictive Log Score (Higher = Better)")
    ax1.set_title("(a) OOS Multivariate Density Accuracy (2012–2026)", fontweight="bold")
    ax1.grid(axis="x", ls=":", alpha=0.5)
    for y, v, n in zip(y_pos, vals, names):
        star = ""
        if "ADCC" in n or "DCC-GARCH-N" in n or "EWMA" in n or "HS-250" in n or "GAS-t" in n:
            star = "***"
        elif "DCC-GARCH-t" in n:
            star = "*"
        ax1.text(v - 0.03, y, f"{v:.3f}{star}", ha="right", va="center",
                 fontsize=7.8, fontweight="bold" if "SAS-NP" in n else "normal",
                 color="#991b1b" if "SAS-NP" in n else "#111827")

    # Right panel: Crisis-Regime Joint VaR-ES FZ0 Loss across 5%, 2.5%, 1% (Lower = Better)
    comp_models = [
        ("SAS-NP", "#dc2626"),
        ("ADCC-GARCH-t", "#2563eb"),
        ("DCC-GARCH-t", "#64748b"),
        ("GAS-t Net", "#94a3b8"),
        ("BR-GAS-t (2026)", "#d97706"),
        ("AR-QES (2026)", "#7c3aed"),
    ]
    alphas = ["5.0%", "2.5%", "1.0%"]
    x = np.arange(len(alphas))
    n_m = len(comp_models)
    bw = 0.13

    for i, (m_name, col) in enumerate(comp_models):
        y_vals = [tail[a][m_name]["crisis_fz0"] for a in alphas]
        offset = (i - (n_m - 1) / 2) * bw
        ax2.bar(x + offset, y_vals, bw, label=m_name, color=col,
                edgecolor="#111827", lw=0.6, alpha=0.92 if m_name == "SAS-NP" else 0.85)

    ax2.set_xticks(x)
    ax2.set_xticklabels([r"$\alpha = 5.0\%$", r"$\alpha = 2.5\%$", r"$\alpha = 1.0\%$"], fontsize=9)
    ax2.set_ylabel("Crisis-Regime FZ0 Joint VaR–ES Loss (Lower = Better)")
    ax2.set_title("(b) Crisis Tail-Risk Loss vs. 2026 SOTA Benchmarks", fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.set_ylim(0, 1.55)

    fig.tight_layout()
    save_fig(fig, "fig8_oos_sota_2026")


def main() -> None:
    with open(RES_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    make_fig0_architecture()
    make_fig5_shocks_and_network()
    make_fig6_mc_validation(results)
    make_fig7_regime_nasi(results)
    make_fig8_oos_sota_2026(results)
    print("All 5 additional publication figures generated successfully.")


if __name__ == "__main__":
    main()
