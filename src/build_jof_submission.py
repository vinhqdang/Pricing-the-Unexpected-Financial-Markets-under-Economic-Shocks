"""
Build the complete Wiley Journal of Forecasting (JoF) submission package
using the official Wiley NJD LaTeX template (USG.cls):
  1. manuscript/jof/jof_main.tex          (Wiley NJD with author details)
  2. manuscript/jof/jof_anonymous.tex     (Wiley NJD double-anonymous for peer review)
  3. manuscript/jof/title_page.docx       (Separate DOCX Title Page + Declarations)
  4. manuscript/jof/cover_letter_jof.tex  (Cover Letter to Journal of Forecasting Editors)
"""
from __future__ import annotations

import os
import re
import docx
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_TEX = os.path.join(REPO_ROOT, "manuscript", "main.tex")
JOF_DIR = os.path.join(REPO_ROOT, "manuscript", "jof")

SHORT_TITLE = "Shock-Adaptive Score-Driven Network Forecasting"
FULL_TITLE = "Shock-Adaptive Score-Driven Network Forecasting of Global Financial Risks, Tail Densities, and Contagion"

JOF_ABSTRACT = (
    r"Standard financial connectedness models measure reduced-form variance shares without "
    r"linking cross-market contagion to equilibrium risk premia, whereas conditional asset-pricing "
    r"models price aggregate factors while abstracting from endogenous shock amplification across "
    r"interconnected markets. Furthermore, conventional heavy-tailed score-driven filters downweight "
    r"extreme observations as noise, inadvertently muting genuine structural economic shocks. We "
    r"bridge these three gaps by introducing Shock-Adaptive Score-Driven Network Pricing (SAS-NP), "
    r"a unified econometric forecasting and no-arbitrage asset-pricing framework. SAS-NP embeds a "
    r"Leontief cross-market contagion multiplier $M(\rho_t) = (I_N - \rho_t W)^{-1}$ inside a "
    r"countercyclical linear conditional stochastic discount factor, yielding an exact additive "
    r"decomposition of expected excess returns into direct and network-amplified shock risk premia. "
    r"We derive closed-form multivariate Student-$t$ analytical scores in $O(N)$ operations, separate "
    r"permanent interdependence from crisis contagion, and introduce a dual-channel, smoothly damped "
    r"shock-gated score recursion that accelerates contagion and volatility upon unexpected economic "
    r"disturbances while preventing post-spike variance overshooting. Applied to eight global asset "
    r"classes and four strictly causal economic shock series over 2008--2026 ($4{,}689$ trading days), "
    r"SAS-NP overwhelmingly rejects shock-free and static alternatives ($\mathrm{LR} = 220.96$, "
    r"$p < 0.001$) and flags the 2020 COVID-19 shock roughly one month ahead of rolling VAR "
    r"connectedness. In strict expanding-window out-of-sample tests over 2012--2026 against nine "
    r"competitors---including 2026 ADCC-GARCH-$t$, break-regime GAS, and Neyman-orthogonal "
    r"quantile--Expected Shortfall models---SAS-NP belongs to the $90\%$ Model Confidence Set across "
    r"multivariate density, crisis tail-risk, and multi-horizon ($h = 1, 5, 22$ days) evaluations, "
    r"ranks first in one-month crisis tail loss, and achieves the lowest maximum drawdown ($-8.09\%$) "
    r"under turnover-penalized portfolio allocation."
)

JOF_ABSTRACT_PLAIN = (
    "Standard financial connectedness models measure reduced-form variance shares without linking "
    "cross-market contagion to equilibrium risk premia, whereas conditional asset-pricing models price "
    "aggregate factors while abstracting from endogenous shock amplification across interconnected markets. "
    "Furthermore, conventional heavy-tailed score-driven filters downweight extreme observations as noise, "
    "inadvertently muting genuine structural economic shocks. We bridge these three gaps by introducing "
    "Shock-Adaptive Score-Driven Network Pricing (SAS-NP), a unified econometric forecasting and "
    "no-arbitrage asset-pricing framework. SAS-NP embeds a Leontief cross-market contagion multiplier "
    "M(rho_t) = (I_N - rho_t W)^{-1} inside a countercyclical linear conditional stochastic discount "
    "factor, yielding an exact additive decomposition of expected excess returns into direct and "
    "network-amplified shock risk premia. We derive closed-form multivariate Student-t analytical scores "
    "in O(N) operations, separate permanent interdependence from crisis contagion, and introduce a "
    "dual-channel, smoothly damped shock-gated score recursion that accelerates contagion and volatility "
    "upon unexpected economic disturbances while preventing post-spike variance overshooting. Applied to "
    "eight global asset classes and four strictly causal economic shock series over 2008-2026 (4,689 "
    "trading days), SAS-NP overwhelmingly rejects shock-free and static alternatives (LR = 220.96, "
    "p < 0.001) and flags the 2020 COVID-19 shock roughly one month ahead of rolling VAR connectedness. "
    "In strict expanding-window out-of-sample tests over 2012-2026 against nine competitors—including "
    "2026 ADCC-GARCH-t, break-regime GAS, and Neyman-orthogonal quantile-Expected Shortfall models—"
    "SAS-NP belongs to the 90% Model Confidence Set across multivariate density, crisis tail-risk, and "
    "multi-horizon (h = 1, 5, 22 days) evaluations, ranks first in one-month crisis tail loss, and "
    "achieves the lowest maximum drawdown (-8.09%) under turnover-penalized portfolio allocation."
)

JOF_KEYWORDS = (
    "Economic shocks | Cross-market contagion | Score-driven forecasting | "
    "Model Confidence Set | Expected Shortfall | Multi-horizon volatility"
)


def extract_body(main_tex_path: str) -> str:
    with open(main_tex_path, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"(\\section\{Introduction\}.*?)\\bibliographystyle", txt, flags=re.S)
    if not m:
        raise RuntimeError("Could not locate body between Introduction and bibliographystyle")
    body = m.group(1)
    body = body.replace("../results/figures/", "")
    body = body.replace(r"\begin{figure}[H]", r"\begin{figure}[!htbp]")
    body = body.replace(r"\begin{table}[H]", r"\begin{table}[!htbp]")
    body = body.replace(r"\caption*{Algorithm 1:", r"\caption{Algorithm 1:")
    return body


def make_wiley_doc(body: str, anonymous: bool) -> str:
    if anonymous:
        author_block = r"""\author[1]{Anonymous Author}
\authormark{ANONYMOUS}
\titlemark{""" + SHORT_TITLE + r"""}
\address[1]{\orgname{Blinded for Double-Anonymous Peer Review}}"""
        declarations = r"""
\section*{Data Availability Statement}
The market price and index datasets analyzed in this study are publicly available through standard financial data providers, and full replication scripts will be archived in a public repository upon acceptance.

\section*{Conflict of Interest Disclosure}
The author declares no conflicts of interest.
"""
    else:
        author_block = r"""\author[1]{Quang-Vinh Dang}
\authormark{DANG}
\titlemark{""" + SHORT_TITLE + r"""}
\address[1]{\orgname{British University Vietnam}, \orgaddress{\state{Hung Yen}, \country{Vietnam}}}
\corres{Quang-Vinh Dang (\email{vinh.dq4@buv.edu.vn})}
\fundingInfo{This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.}"""
        declarations = r"""
\section*{Data Availability Statement}
All daily market data, estimation code, and replication scripts supporting the findings of this study are publicly available at \url{https://github.com/vinhqdang/Pricing-the-Unexpected-Financial-Markets-under-Economic-Shocks}.

\section*{Conflict of Interest Disclosure}
The author declares no financial or non-financial conflicts of interest.

\section*{Funding}
This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.
"""

    preamble = r"""\documentclass[CHICAGO]{USG}
\usepackage{anyfontsize}
\usepackage{amsmath,amssymb,amsthm,mathtools}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{hyperref}

\graphicspath{{./images/}}

\articletype{RESEARCH ARTICLE}
\journal{Journal of Forecasting}
\volume{0}
\copyyear{2026}
\startpage{1}
\articledoi{10.1002/for.0000}

\begin{document}

\title{""" + FULL_TITLE + r"""}

""" + author_block + r"""

\keywords{""" + JOF_KEYWORDS + r"""}

\abstract[ABSTRACT]{""" + JOF_ABSTRACT + r"""}

\maketitle

\noindent\textbf{JEL Classification:} G12, G15, C32, C58, E44, F36.

"""
    parts = body.split(r"\appendix", 1)
    if len(parts) == 2:
        full_body = parts[0] + "\n" + declarations + "\n\\appendix" + parts[1]
    else:
        full_body = body + "\n" + declarations

    return preamble + full_body + "\n\\bibliography{references}\n\n\\end{document}\n"


def make_title_page_docx(out_path: str) -> None:
    doc = docx.Document()
    for s in doc.sections:
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 1.5
    style.paragraph_format.space_after = Pt(6)

    def add_hr(p):
        pPr = p._p.get_or_add_pPr()
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "4")
        bottom.set(qn("w:color"), "888888")
        pBdr.append(bottom)
        pPr.append(pBdr)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(FULL_TITLE)
    r.bold = True
    r.font.size = Pt(15)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(16)
    r1 = p.add_run("Short Running Title: ")
    r1.bold = True
    p.add_run(SHORT_TITLE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Quang-Vinh Dang")
    r.bold = True
    r.font.size = Pt(13)

    for line, italic in [
        ("British University Vietnam, Hung Yen, Vietnam", False),
        ("Email: vinh.dq4@buv.edu.vn", False),
        ("(Corresponding Author)", True),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10 if italic else 2)
        run = p.add_run(line)
        run.italic = italic
        if italic:
            add_hr(p)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.add_run("Abstract").bold = True

    p = doc.add_paragraph(JOF_ABSTRACT_PLAIN)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def add_labeled(label: str, text: str):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(label + " ").bold = True
        p.add_run(text)

    add_labeled("Keywords:", "Economic shocks; Cross-market contagion; Score-driven forecasting; Model Confidence Set; Expected Shortfall; Multi-horizon volatility.")
    add_labeled("JEL Classification:", "G12, G15, C32, C58, E44, F36.")

    p_sep = doc.add_paragraph()
    p_sep.paragraph_format.space_after = Pt(8)
    add_hr(p_sep)

    add_labeled("Funding Statement:", "This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.")
    add_labeled("Conflict of Interest Disclosure:", "The author declares no financial or non-financial competing interests.")
    add_labeled("Data Availability Statement:", "The daily market price and index datasets analyzed in this study are publicly available through standard financial data providers. All replication code, processed scripts, and tables are openly archived at https://github.com/vinhqdang/Pricing-the-Unexpected-Financial-Markets-under-Economic-Shocks.")
    add_labeled("Ethics Approval Statement:", "Not applicable. This study uses exclusively publicly available aggregate financial market data and involves no human or animal subjects.")
    doc.save(out_path)


def make_cover_letter() -> str:
    return r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{mathptmx}
\usepackage{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{8pt}

\begin{document}
\thispagestyle{empty}

\textbf{Quang-Vinh Dang}\\
British University Vietnam\\
Hung Yen, Vietnam\\
Email: \texttt{vinh.dq4@buv.edu.vn}

\vspace{12pt}
\today

\vspace{12pt}
\textbf{To the Editors,}\\
\textit{Journal of Forecasting}\\
John Wiley \& Sons, Ltd.

\vspace{10pt}
\textbf{Subject:} Submission of Research Article --- ``""" + FULL_TITLE + r"""''

\vspace{6pt}
Dear Editors,

I am pleased to submit the original research manuscript entitled \textit{``""" + FULL_TITLE + r"""''} (short running title: \textit{``""" + SHORT_TITLE + r"""''}) for consideration for publication in the \textit{Journal of Forecasting}.

\textbf{Contribution to Forecasting Methodology and Empirical Risk Prediction:}
Forecasting multivariate financial densities, systemic contagion, and multi-horizon tail risks (Value-at-Risk and Expected Shortfall) during unexpected macroeconomic disturbances remains a core challenge in financial econometrics. Standard heavy-tailed Generalized Autoregressive Score (GAS) filters face an inherent ``shock-trimming paradox'': their Student-$t$ robustness weights downweight extreme returns as idiosyncratic noise, inadvertently muting genuine macroeconomic shocks precisely when rapid adaptation is most needed. Conversely, rolling-window spillover measures lag sudden regime transitions and remain disconnected from equilibrium risk pricing.

This paper introduces \textit{Shock-Adaptive Score-Driven Network Pricing} (SAS-NP), a unified two-pillar forecasting and conditional asset-pricing framework combining a Leontief cross-market contagion multiplier $M(\rho_t) = (I_N - \rho_t W)^{-1}$ with a smoothly damped, dual-channel shock-gated score recursion. Evaluated on nearly two decades of synchronous daily data across eight global asset classes and four strictly causal, disjointly identified economic shock series (2008--2026, $T = 4{,}689$ trading days) against nine competing benchmarks---including 2026 asymmetric Student-$t$ ADCC-GARCH, break-regime GAS, and Neyman-orthogonal quantile--Expected Shortfall regression models---our key forecasting findings are:
\begin{itemize}
  \item \textbf{Real-Time Early Warning \& Multivariate Density Accuracy:} SAS-NP's real-time dynamic correlation monitor ($\mathrm{MADC}_t$) flags the 2020 COVID-19 shock roughly one month ahead of rolling VAR connectedness, while smoothly damped shock gating significantly outperforms ADCC-GARCH-$t$ ($\mathrm{DM} = -2.90$, $p = 0.004$) and classical benchmarks ($p < 0.001$) in out-of-sample multivariate log score.
  \item \textbf{Model Confidence Set (MCS) \& Multi-Horizon ($h = 1, 5, 22$ Days) Superiority:} Using Hansen--Lunde--Nason stationary block-bootstrap MCS tests and Bayer--Dimitriadis Expected Shortfall regression backtests, SAS-NP survives inside the $90\%$ MCS across every multivariate density, crisis tail-risk, and multi-horizon criterion (whereas ADCC-GARCH-$t$ is excluded from the density MCS and 2026 univariate tail benchmarks are excluded from tail/volatility MCS), and ranks first overall in one-month ($h = 22$) crisis $5\%$ FZ0 loss ($2.3653$, MCS $p = 1.00$).
  \item \textbf{Economic Value:} Under $L_1$ turnover-penalized minimum-variance allocation net of $5$ bps transaction costs, SAS-NP achieves the lowest maximum drawdown ($-8.09\%$) of every competing model while improving net Sharpe by $+8.4\%$ and delivering $+14.2$ bps/year FKO utility gains over shock-free score-driven portfolios.
\end{itemize}

\textbf{Compliance Declarations:}
This manuscript is original, has not been published previously, and is not under consideration elsewhere. Both a blinded manuscript (PDF and LaTeX source ZIP formatted in Wiley's template) and a separate DOCX Title Page have been prepared for double-anonymous peer review. The author declares no conflicts of interest, and full replication data instructions and code are publicly archived.

Thank you very much for your time and consideration.

\vspace{10pt}
Sincerely,\\[16pt]
\textbf{Quang-Vinh Dang}\\
British University Vietnam, Hung Yen, Vietnam\\
\texttt{vinh.dq4@buv.edu.vn}

\end{document}
"""


def main() -> None:
    os.makedirs(JOF_DIR, exist_ok=True)
    body = extract_body(MAIN_TEX)
    abs_words = len(JOF_ABSTRACT_PLAIN.split())
    print(f"JoF Abstract word count: {abs_words} (limit: 250)")
    print(f"JoF Short title length: {len(SHORT_TITLE)} chars (limit: 70)")

    with open(os.path.join(JOF_DIR, "jof_main.tex"), "w", encoding="utf-8") as f:
        f.write(make_wiley_doc(body, anonymous=False))
    with open(os.path.join(JOF_DIR, "jof_anonymous.tex"), "w", encoding="utf-8") as f:
        f.write(make_wiley_doc(body, anonymous=True))
    with open(os.path.join(JOF_DIR, "cover_letter_jof.tex"), "w", encoding="utf-8") as f:
        f.write(make_cover_letter())
    make_title_page_docx(os.path.join(JOF_DIR, "title_page.docx"))
    print("Generated all Journal of Forecasting submission files in manuscript/jof/")


if __name__ == "__main__":
    main()
