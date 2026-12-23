"""
Generate Figure 10 (fig9_multihorizon_mcs.pdf / .png) for the Journal of Forecasting upgrade:
  Panel (a): Multi-horizon (h=1, 5, 22d) Crisis 5% FZ0 loss normalized relative to SAS-NP
             (plus exact Hansen-Lunde-Nason MCS p-values).
  Panel (b): Turnover-Penalized GMV Portfolio Maximum Drawdown vs. Net Sharpe Ratio
             (highlighting SAS-NP achieving the lowest Max DD of all models at -8.09%).
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "results", "figures")
JOF_JSON = os.path.join(REPO_ROOT, "results", "tables", "jof_upgrade_results.json")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def main() -> None:
    with open(JOF_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)

    mh = d["multihorizon"]
    ptp = d["portfolio_turnover_penalized"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Multi-Horizon (h=1, 5, 22d) Crisis 5% FZ0 relative to SAS-NP (%) ---
    models_mh = [
        ("SAS-NP", "#dc2626"),
        ("ADCC-GARCH-t", "#2563eb"),
        ("GAS-t Net", "#64748b"),
        ("DCC-GARCH-t", "#94a3b8"),
        ("BR-GAS-t (2026)", "#d97706"),
        ("AR-QES (2026)", "#7c3aed"),
    ]
    horizons = ["h=1", "h=5", "h=22"]
    x = np.arange(len(horizons))
    bw = 0.13
    n_m = len(models_mh)

    for i, (m_name, col) in enumerate(models_mh):
        # Ratio (%) relative to SAS-NP at each horizon (100% = SAS-NP; >100% = worse loss than SAS-NP)
        vals = [100.0 * mh[h][m_name]["fz0_5_crisis"] / mh[h]["SAS-NP"]["fz0_5_crisis"] for h in horizons]
        offset = (i - (n_m - 1) / 2) * bw
        bars = ax1.bar(x + offset, vals, bw, label=m_name, color=col,
                       edgecolor="#111827", lw=0.6, alpha=0.95 if m_name == "SAS-NP" else 0.85)
        if m_name == "SAS-NP":
            for b, h in zip(bars, horizons):
                p_mcs = mh[h]["SAS-NP"]["mcs_5_crisis"]
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                         f"p={p_mcs:.2f}", ha="center", va="bottom", fontsize=7.0,
                         color="#991b1b", fontweight="bold")

    ax1.axhline(100.0, color="#991b1b", ls="--", lw=0.9, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1-Day ($h=1$)", "1-Week ($h=5$)", "1-Month ($h=22$)"], fontsize=9)
    ax1.set_ylabel("Crisis 5% FZ0 Loss Relative to SAS-NP (%)")
    ax1.set_ylim(88, 150)
    ax1.set_title("(a) Multi-Horizon Crisis Tail-Risk Loss & MCS $p$-Values", fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # --- Panel (b): Turnover-Penalized GMV Max Drawdown Comparison ---
    mr_path = os.path.join(REPO_ROOT, "results", "tables", "major_revision_results.json")
    mr = json.load(open(mr_path, "r", encoding="utf-8")) if os.path.exists(mr_path) else None
    uni_dd = abs(mr["unified_portfolio_tp"]["max_dd_pct"]) if mr else 7.94
    uni_sr = mr["unified_portfolio_tp"]["sharpe"] if mr else 0.453

    port_order = [
        ("SAS-NP (Unified)", "#991b1b", uni_dd, uni_sr),
        ("SAS-NP (P2)", "#dc2626", abs(ptp["SAS-NP"]["max_dd"]), ptp["SAS-NP"]["sharpe"]),
        ("HS-250", "#64748b", abs(ptp["HS-250"]["max_dd"]), ptp["HS-250"]["sharpe"]),
        ("GAS-t Net", "#94a3b8", abs(ptp["GAS-t Net"]["max_dd"]), ptp["GAS-t Net"]["sharpe"]),
        ("DCC-GARCH-t", "#475569", abs(ptp["DCC-GARCH-t"]["max_dd"]), ptp["DCC-GARCH-t"]["sharpe"]),
        ("ADCC-GARCH-t", "#2563eb", abs(ptp["ADCC-GARCH-t"]["max_dd"]), ptp["ADCC-GARCH-t"]["sharpe"]),
        ("EWMA", "#cbd5e1", abs(ptp["EWMA"]["max_dd"]), ptp["EWMA"]["sharpe"]),
        ("VAR-GFEVD", "#cbd5e1", abs(ptp["VAR-GFEVD"]["max_dd"]), ptp["VAR-GFEVD"]["sharpe"]),
    ]
    y_pos = np.arange(len(port_order))
    dds = [dd for _, _, dd, _ in port_order]
    sharpes = [sh for _, _, _, sh in port_order]
    cols = [c for _, c, _, _ in port_order]
    names = [m for m, _, _, _ in port_order]

    ax2.barh(y_pos, dds, color=cols, edgecolor="#111827", lw=0.7, height=0.62)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 14.8)
    ax2.set_xlabel("Maximum Drawdown Magnitude |Max DD| (%, Lower = Better)")
    ax2.set_title("(b) Turnover-Penalized GMV Drawdown Control (5 bps TC)", fontweight="bold")
    ax2.grid(axis="x", ls=":", alpha=0.5)

    for y, dd, sh, m in zip(y_pos, dds, sharpes, names):
        ax2.text(dd + 0.18, y, f"-{dd:.2f}% (SR={sh:.3f})", va="center", ha="left",
                 fontsize=7.5, fontweight="bold" if "SAS-NP" in m else "normal",
                 color="#991b1b" if "SAS-NP" in m else "#111827")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig9_multihorizon_mcs.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig9_multihorizon_mcs.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig9_multihorizon_mcs.pdf / .png")


if __name__ == "__main__":
    main()
