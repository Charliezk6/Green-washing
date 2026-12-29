# Same-auditor pairs and environmental disclosure gaps, 2021–2024

In 2021–2024, 7.49% of the 2,051,610 same-industry firm pairs shared an audit firm (153,692 pairs). After requiring a defined GI and complete controls, 1,467,029 pair-years remain, and 7.43% of those pairs share an audit firm (109,012 pairs). Same-auditor pairs have a GI gap close to that of other pairs. The raw symbolic-count gap is larger for same-auditor pairs under classical OLS standard errors. That association is weaker under two-way clustering, panel-corrected two-way clustering, and dyadic clustering. The raw geometric distance shows the same pattern. Log-count gaps and log distance sit close to zero.

The printable source is [discussion_report.html](discussion_report.html). The circulated file is [discussion_report.pdf](discussion_report.pdf). Figures keep their original Chinese labels; English captions are in the HTML and PDF.

## 1. Sample and profile

The firm-year panel is `combined_greenwashing_auditor_expertise_panel.csv`: 18,077 firm-years, 4,949 firms, 2021–2024. Manufacturing keeps the two-digit CSRC code; other industries keep the one-digit section code.

Auditor cleaning: 194 firm-years have disagreeing domestic-firm fields; 193 are remapped by name and 1 keeps the original code. After cleaning there are 64 domestic audit firms. The 2024 domestic Top 10 list is carried forward from 2023.

Pairs are unordered industry-year pairs. The pair file has 2,051,610 rows and 153,692 same-auditor pairs.

| Year | Firms | Industries | Pairs | Same-auditor pairs | SameAF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 4,080 | 47 | 396,621 | 29,525 | 7.44% |
| 2022 | 4,467 | 47 | 492,755 | 36,494 | 7.41% |
| 2023 | 4,765 | 47 | 578,249 | 41,924 | 7.25% |
| 2024 | 4,765 | 47 | 583,985 | 45,749 | 7.83% |
| All years | 4,949 | 47 | 2,051,610 | 153,692 | 7.49% |

Regression restrictions, in order: missing GI on either side removes 384,300 pairs; core controls remove 544; Big4 removes 0; AuditorTenure removes 424; LnAuditFee removes 3,899; Dual removes 56,256; Growth removes 139,158; merging eight channels removes 0. The regression sample has 1,467,029 pair-years, 4,604 firms, and 15,380 firm-years. There are 526,801 unordered firm pairs; 430,191 of those pairs appear in more than one year, and 93.4% of regression rows come from those repeated pairs. 4,506 firms appear as both i and j.

C39 (计算机、通信和其他电子设备制造业) accounts for 602,352 pairs (29.36%). The five largest domestic firms account for 82.74% of same-auditor pairs.

## 2. Same-auditor measures

$\mathit{SameAF}$ equals 1 when the two firms share a cleaned domestic audit firm. Switch variables require a previous-year record and are empty in 2021. Big 4, Top 10, and signing-auditor overlap are defined on same-auditor pairs. Among same-auditor pairs with signing auditors, 1.53% share at least one signing auditor and 0.18% have identical teams.

## 3. Competing channels

Nine 0/1 channels are measured on the full pair file. Same-province overlap is 19.77% among same-auditor pairs and 11.74% among other pairs. $\mathit{SameAF}$ VIF is 1.01 when all nine channels enter. $\mathit{BoardInterlock}$ and $\mathit{SameIndepDir}$ have Phi 0.85, so regressions keep eight channels and drop $\mathit{SameIndepDir}$.

## 4. Disclosure measures

$\mathit{GI}$ is the substantive share of total green-disclosure count, and is missing when the total is 0 (1,594 firm-years). $\mathit{AbsGI}=\lvert GI_i-GI_j\rvert$. Count gaps are industry-standardized absolute differences of raw counts and of $\log(1+\mathit{count})$. Geometric distance is the straight-line length in the two-count z-score plane: $\mathit{DistZ}=\sqrt{\mathit{AbsZ\_X}^{2}+\mathit{AbsZ\_Y}^{2}}$.

Existing figures:

- GI and AbsGI: `../Y variable+regression/GI绝对差回归/outputs/figures/gi_and_absdiff_distribution.png`
- Industry z-scores: `../Y variable+regression/GI绝对差回归/outputs/figures/gi_and_absdiff_zscore_distribution.png`
- Raw count gaps: `../Y variable+regression/两类披露数量标准化的绝对值差/outputs/figures/count_abs_z_distribution.png`
- Log count gaps: `../Y variable+regression/两类披露数量标准化的绝对值差/outputs/figures/count_log_abs_z_distribution.png`
- Raw geometric distance: `../Y variable+regression/两类披露数量的几何距离/outputs/figures/geometry_distance_distribution.png`
- Log geometric distance: `../Y variable+regression/两类披露数量的几何距离/outputs/figures/geometry_log_distance_distribution.png`

## 5. Associations

All regressions use 1,467,029 pair-years, industry and year fixed effects, and either $\mathit{SameAF}$ only or $\mathit{SameAF}$ plus 28 pair controls and 8 channels. Four standard errors are reported: the earlier two-way cluster by the two firm columns, classical OLS, a panel-corrected two-way cluster, and a dyadic cluster. Dyadic clustering is the main uncertainty. The earlier two-way variance is $(X'X)^{-1}(S_i+S_j-S_{\mathrm{row}})(X'X)^{-1}$. The panel correction replaces $S_{\mathrm{row}}$ with $S_{\mathrm{pair}}$, summing scores inside each unordered firm pair. The dyadic meat is $\sum_n S_n S_n'-\sum_p G_p G_p'$, where $S_n$ sums scores of every pair-year that contains firm $n$ and $G_p$ sums scores of every year of unordered pair $p$. The HTML and PDF show the corresponding code.

The HTML and PDF now report three regression groups: GI gap, count gap, and geometric distance. Each group writes the full specification, including
\[
Y_{ijt}=\beta\,\mathit{SameAF}_{ijt}+\gamma'\mathit{PairMin}_{ijt}+\delta'\mathit{PairAbs}_{ijt}+\theta'\mathit{Channels}_{ijt}+\mathit{Industry}_{ij}+\mathit{Year}_{t}+\varepsilon_{ijt},
\]
and a table with the $\mathit{SameAF}$ coefficient, four standard errors, observations, industry and year fixed effects, and Yes/No rows for pair minima, pair differences, and diffusion channels. Control coefficients are not listed.

- $\mathit{AbsGI}$ and $\mathit{AbsGI}$ z-score: $\mathit{SameAF}$ coefficients near 0 under all four standard errors.
- Raw symbolic-count gap: positive under classical OLS; weaker under two-way, panel two-way, and dyadic clustering.
- Raw geometric distance: same pattern as the symbolic-count gap.
- Log-count gaps and log distance: close to 0.

A positive gap coefficient means same-auditor pairs are farther apart on that outcome.

## 6. Checks and limitations

Completed checks: nested controls, four standard-error calculations, GI versus counts, raw versus log counts, and separate gaps versus geometric distance. Unfinished checks: dropping the large domestic firms that account for most same-auditor pairs, and year-by-year estimates. The estimates are industry-year pair associations.
