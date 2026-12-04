"""
Build the complete Wiley International Journal of Finance & Economics (IJFE)
submission package using the official Wiley NJD LaTeX template (USG.cls):
  1. manuscript/ijfe/ijfe_main.tex       (Wiley NJD with author details)
  2. manuscript/ijfe/ijfe_anonymous.tex  (Wiley NJD double-anonymous for peer review)
  3. manuscript/ijfe/title_page.tex      (Standalone IJFE Title Page + Declarations)
  4. manuscript/ijfe/cover_letter_ijfe.tex (Cover Letter to IJFE Editors)
"""
from __future__ import annotations

import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_TEX = os.path.join(REPO_ROOT, "manuscript", "main.tex")
IJFE_DIR = os.path.join(REPO_ROOT, "manuscript", "ijfe")

SHORT_TITLE = "Shock-Adaptive Score-Driven Network Pricing"
FULL_TITLE = "Pricing the Unexpected: Shock-Adaptive Score-Driven Network Pricing across Global Financial Markets"

IJFE_ABSTRACT = (
    r"Standard financial connectedness models measure reduced-form variance shares without "
    r"linking cross-market contagion to equilibrium risk premia, whereas conditional asset-pricing "
    r"models price aggregate factors while abstracting from endogenous shock amplification across "
    r"interconnected markets. Furthermore, conventional heavy-tailed score-driven filters downweight "
    r"extreme observations as noise, inadvertently muting genuine structural economic shocks. We "
    r"bridge these three gaps by introducing Shock-Adaptive Score-Driven Network Pricing (SAS-NP), "
    r"a unified econometric and no-arbitrage asset-pricing framework. SAS-NP embeds a Leontief "
    r"cross-market contagion multiplier $M(\rho_t) = (I_N - \rho_t W)^{-1}$ inside a countercyclical "
    r"linear conditional stochastic discount factor, yielding an exact additive decomposition of "
    r"expected excess returns into direct and network-amplified structural shock risk premia. We "
    r"derive closed-form multivariate Student-$t$ analytical scores in $O(N)$ operations, separate "
    r"permanent interdependence from crisis contagion, and introduce a dual-channel shock-gated "
    r"score recursion that accelerates contagion and volatility upon unexpected economic disturbances "
    r"while preserving outlier robustness. Applied to eight global asset classes and four strictly "
    r"causal economic shock series over 2008--2026 ($4{,}689$ trading days), SAS-NP overwhelmingly "
    r"rejects shock-free and static alternatives ($\mathrm{LR} = 220.96$, $p < 0.001$). Network "
    r"amplification surges from $2.64\%$ of system variance in calm expansions to $18.98\%$--$29.59\%$ "
    r"during major crises, while our real-time dynamic correlation filter flags the 2020 COVID-19 "
    r"shock roughly one month ahead of rolling VAR connectedness. In strict expanding-window "
    r"out-of-sample tests over 2012--2026 against nine competitors---including 2026 ADCC-GARCH-$t$, "
    r"break-regime GAS, and Neyman-orthogonal quantile--Expected Shortfall models---SAS-NP delivers "
    r"superior multivariate density accuracy, crisis tail-risk protection, and drawdown control."
)

IJFE_KEYWORDS = (
    "Economic shocks | Cross-market contagion | Score-driven models | "
    "Stochastic discount factor | Expected Shortfall | Portfolio allocation"
)


def extract_body(main_tex_path: str) -> str:
    with open(main_tex_path, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"(\\section\{Introduction\}.*?)\\bibliographystyle", txt, flags=re.S)
    if not m:
        raise RuntimeError("Could not locate body between Introduction and bibliographystyle")
    body = m.group(1)
    # Point figure paths to ./images/ (since graphicspath is ./images/)
    body = body.replace("../results/figures/", "")
    # Replace \begin{figure}[H] and \begin{table}[H] with [!htbp] for clean Wiley layout
    body = body.replace(r"\begin{figure}[H]", r"\begin{figure}[!htbp]")
    body = body.replace(r"\begin{table}[H]", r"\begin{table}[!htbp]")
    # Ensure Algorithm 1 caption works without caption* if needed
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
\journal{International Journal of Finance \& Economics}
\volume{0}
\copyyear{2026}
\startpage{1}
\articledoi{10.1002/ijfe.0000}

\begin{document}

\title{""" + FULL_TITLE + r"""}

""" + author_block + r"""

\keywords{""" + IJFE_KEYWORDS + r"""}

\abstract[ABSTRACT]{""" + IJFE_ABSTRACT + r"""}

\maketitle

\noindent\textbf{JEL Classification:} G12, G15, C32, C58, E44, F36.

"""
    # Insert declarations right before \appendix
    parts = body.split(r"\appendix", 1)
    if len(parts) == 2:
        full_body = parts[0] + "\n" + declarations + "\n\\appendix" + parts[1]
    else:
        full_body = body + "\n" + declarations

    ending = r"""
\bibliography{references}

\end{document}
"""
    return preamble + full_body + ending


def make_title_page() -> str:
    return r"""\documentclass[12pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{mathptmx}
\usepackage{setspace}
\usepackage{hyperref}
\onehalfspacing

\begin{document}
\thispagestyle{empty}

\begin{center}
{\Large\bfseries """ + FULL_TITLE + r"""}\\[14pt]
{\large\textbf{Short Running Title:} """ + SHORT_TITLE + r"""}\\[24pt]
{\large\textbf{Quang-Vinh Dang}}\\[6pt]
British University Vietnam, Hung Yen, Vietnam\\
Email: \texttt{vinh.dq4@buv.edu.vn}\\[6pt]
\textit{(Corresponding Author)}
\end{center}

\vspace{18pt}
\hrule
\vspace{12pt}

\noindent\textbf{Abstract}\\[4pt]
""" + IJFE_ABSTRACT + r"""

\vspace{10pt}
\noindent\textbf{Keywords:} Economic shocks; Cross-market contagion; Score-driven models; Stochastic discount factor; Expected Shortfall; Portfolio allocation.

\vspace{6pt}
\noindent\textbf{JEL Classification:} G12, G15, C32, C58, E44, F36.

\vspace{12pt}
\hrule
\vspace{12pt}

\noindent\textbf{Funding Statement:} This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

\vspace{6pt}
\noindent\textbf{Conflict of Interest Disclosure:} The author declares no financial or non-financial competing interests.

\vspace{6pt}
\noindent\textbf{Data Availability Statement:} The daily market price and index datasets analyzed in this study are publicly available through standard financial data providers. All replication code, processed scripts, and tables are openly archived at \url{https://github.com/vinhqdang/Pricing-the-Unexpected-Financial-Markets-under-Economic-Shocks}.

\vspace{6pt}
\noindent\textbf{Ethics Approval Statement:} Not applicable. This study uses exclusively publicly available aggregate financial market data and involves no human or animal subjects.

\end{document}
"""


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
\textit{International Journal of Finance \& Economics}\\
John Wiley \& Sons, Ltd.

\vspace{10pt}
\textbf{Subject:} Submission of Original Research Article --- ``""" + FULL_TITLE + r"""''

\vspace{6pt}
Dear Editors,

I am pleased to submit the original research manuscript entitled \textit{``""" + FULL_TITLE + r"""''} (short running title: \textit{``""" + SHORT_TITLE + r"""''}) for consideration for publication as a Research Article in the \textit{International Journal of Finance \& Economics}.

\textbf{Summary and Contribution:}
Understanding how unexpected macroeconomic and geopolitical disturbances propagate across international financial markets and get priced into asset returns, tail risks, and portfolios is central to international finance. Existing spillover indices (such as Diebold--Yilmaz GFEVD and its TVP-VAR and quantile extensions) measure reduced-form variance shares without linking contagion to equilibrium risk premia, whereas conditional factor-pricing models abstract from endogenous network amplification. Meanwhile, standard heavy-tailed Generalized Autoregressive Score (GAS) filters suffer from a ``shock-trimming paradox,'' downweighting genuine macroeconomic shocks as idiosyncratic outliers.

This paper introduces \textit{Shock-Adaptive Score-Driven Network Pricing} (SAS-NP), a unified two-pillar econometric and no-arbitrage asset-pricing framework that embeds a time-varying Leontief contagion multiplier $M(\rho_t) = (I_N - \rho_t W)^{-1}$ inside a countercyclical linear stochastic discount factor and updates contagion and volatility via a dual-channel shock-gated score recursion. Using nearly two decades of synchronous daily data across eight global asset classes and four strictly causal, disjointly identified economic shock series (2008--2026, $T = 4{,}689$ trading days), we show that:
\begin{itemize}
  \item SAS-NP strongly rejects shock-free score-driven and static specifications ($\mathrm{LR} = 220.96$, $p < 0.001$) and reveals that endogenous network amplification surges from $2.64\%$ of system variance in calm expansions to $18.98\%$--$29.59\%$ during major systemic crises.
  \item Our real-time dynamic correlation monitor ($\mathrm{MADC}_t$) flags the 2020 COVID-19 shock approximately one month ahead of rolling VAR connectedness.
  \item In strict expanding-window out-of-sample tests over 2012--2026 ($3{,}689$ days) against nine competing benchmarks---including 2026 asymmetric Student-$t$ ADCC-GARCH, break-regime GAS, and Neyman-orthogonal quantile--Expected Shortfall regression models---SAS-NP delivers superior multivariate predictive density accuracy ($p = 0.006$ vs.\ ADCC-GARCH-$t$; $p < 0.001$ vs.\ classical benchmarks), outperforms 2026 univariate tail-risk benchmarks across all tails ($5\%, 2.5\%, 1\%$), and achieves tighter portfolio maximum drawdowns ($-8.21\%$ vs.\ $-8.81\%$ for ADCC-GARCH-$t$).
\end{itemize}

\textbf{Author Information and Compliance Declarations:}
\begin{itemize}
  \item \textbf{Author:} Quang-Vinh Dang, British University Vietnam, Hung Yen, Vietnam (\texttt{vinh.dq4@buv.edu.vn}).
  \item \textbf{Originality:} This manuscript is original, has not been published previously, and is not under consideration for publication elsewhere.
  \item \textbf{Word Count \& Formatting:} The main text adheres strictly to IJFE's 8,000-word limit, the abstract is under 250 words with no citations, and both a blinded manuscript and a separate title page have been prepared in Wiley's LaTeX template for double-anonymous peer review.
  \item \textbf{Conflicts of Interest \& Data:} The author declares no conflicts of interest. Full replication code and data instructions are publicly available.
\end{itemize}

Thank you very much for your time and consideration. I look forward to your editorial decision.

\vspace{10pt}
Sincerely,\\[16pt]
\textbf{Quang-Vinh Dang}\\
British University Vietnam, Hung Yen, Vietnam\\
\texttt{vinh.dq4@buv.edu.vn}

\end{document}
"""


def main() -> None:
    os.makedirs(IJFE_DIR, exist_ok=True)
    body = extract_body(MAIN_TEX)

    # Check abstract word count
    abs_words = len(re.sub(r"\\[a-zA-Z]+|\$[^$]*\$|[^a-zA-Z0-9\s-]", " ", IJFE_ABSTRACT).split())
    print(f"IJFE Abstract word count (approx): {abs_words} (limit: 250)")
    print(f"IJFE Short title length: {len(SHORT_TITLE)} chars (limit: 70)")

    with open(os.path.join(IJFE_DIR, "ijfe_main.tex"), "w", encoding="utf-8") as f:
        f.write(make_wiley_doc(body, anonymous=False))
    with open(os.path.join(IJFE_DIR, "ijfe_anonymous.tex"), "w", encoding="utf-8") as f:
        f.write(make_wiley_doc(body, anonymous=True))
    with open(os.path.join(IJFE_DIR, "title_page.tex"), "w", encoding="utf-8") as f:
        f.write(make_title_page())
    with open(os.path.join(IJFE_DIR, "cover_letter_ijfe.tex"), "w", encoding="utf-8") as f:
        f.write(make_cover_letter())

    print("Generated all 4 IJFE Wiley LaTeX files in manuscript/ijfe/")


if __name__ == "__main__":
    main()
