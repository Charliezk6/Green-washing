# GI 绝对差回归说明

本目录检验同一年度、同一行业内由同一家会计师事务所审计的两家公司，其环境信息披露结构的绝对差异是否更小。公司–年度的实质性披露占比记为 `GI`，配对绝对差记为 `AbsGI = |GI_i - GI_j|`，核心解释变量是双方当年是否同所审计（`SameAF`）。

当前阅读用第二版结果，主推断看 dyadic 标准误。第一版用了行交集双向聚类，文件在 [archive/Y变量回归_v1_有误双向聚类/GI绝对差回归](../../../archive/Y变量回归_v1_有误双向聚类/GI绝对差回归)。样本构造、分布图和描述统计两版共用。第二版重跑只读本目录的构造产物和 [shared/pair_panel_se.py](../shared/pair_panel_se.py)。

## 一、文件夹

### 共用构造：scripts

- [01_build_gi_abs_sample.py](scripts/01_build_gi_abs_sample.py)：构造最终配对回归样本。
- [02_describe_regression_variables.py](scripts/02_describe_regression_variables.py)：对进入回归的变量做描述统计。
- [03_plot_xy_fit.py](scripts/03_plot_xy_fit.py)：画下面两张分布图。

### 第二版：scripts

- [04_diagnose_pair_panel.py](scripts/04_diagnose_pair_panel.py)：写出配对–年度面板诊断表。
- [05_run_gi_abs_se_compare.py](scripts/05_run_gi_abs_se_compare.py)：在现有点估计上计算四套标准误，写出 `AbsGI` 行业缩放，并与 StatsPAI 核对 dyadic 结果。

### data

- [gi_abs_regression_sample.parquet](data/gi_abs_regression_sample.parquet)：最终配对样本，三套回归共用。

### outputs/figures

- [gi_and_absdiff_distribution.png](outputs/figures/gi_and_absdiff_distribution.png)：公司–年度 `GI` 与配对 `AbsGI` 的直方图。
- [gi_and_absdiff_zscore_distribution.png](outputs/figures/gi_and_absdiff_zscore_distribution.png)：上述两个变量做行业内 z-score 后的直方图。

### outputs/logs

- [gi_abs_data_checks.json](outputs/logs/gi_abs_data_checks.json)：样本构造的核对结果。
- [pair_panel_diagnostics.txt](outputs/logs/pair_panel_diagnostics.txt)：面板诊断表的运行记录。
- [gi_abs_se_compare.txt](outputs/logs/gi_abs_se_compare.txt)：四套标准误的运行记录，以及 StatsPAI 核对。

### outputs/tables/sample

- [gi_abs_sample_flow.csv](outputs/tables/sample/gi_abs_sample_flow.csv)：从原始配对到最终样本的筛选流水。
- [pair_panel_diagnostics.csv](outputs/tables/sample/pair_panel_diagnostics.csv)：无序公司对数、每对出现年数、跨年重复行占比，以及同时作为 i 和 j 出现的公司数。
- [gi_abs_winsor_bounds.csv](outputs/tables/sample/gi_abs_winsor_bounds.csv)：连续控制变量的 1%/99% 缩尾边界。
- [gi_abs_descriptive_statistics.csv](outputs/tables/sample/gi_abs_descriptive_statistics.csv)：回归变量在最终样本上的描述统计。

### outputs/tables/regression

- [gi_abs_sameaf_se_compare.csv](outputs/tables/regression/gi_abs_sameaf_se_compare.csv)：两条因变量、两条规格、四套标准误的 `SameAF` 对照。
- [gi_abs_sameaf_se_compare_long.csv](outputs/tables/regression/gi_abs_sameaf_se_compare_long.csv)：同一对照的长表。
- [gi_abs_coefficients_se_compare.csv](outputs/tables/regression/gi_abs_coefficients_se_compare.csv)：四套标准误下的全部系数。
- [gi_abs_se_compare_notes.txt](outputs/tables/regression/gi_abs_se_compare_notes.txt)：对照表注释。
- [gi_abs_zscore_industry_scale.csv](outputs/tables/regression/gi_abs_zscore_industry_scale.csv)：每个行业用来做 `AbsGI` z-score 的配对数、均值和标准差。

### 第一版归档

[archive/Y变量回归_v1_有误双向聚类/GI绝对差回归](../../../archive/Y变量回归_v1_有误双向聚类/GI绝对差回归) 保存第一版脚本、V0–V3 表和运行日志。说明见该目录的 [README.md](../../../archive/Y变量回归_v1_有误双向聚类/GI绝对差回归/README.md)。

## 二、分布图

两张图都由 [03_plot_xy_fit.py](scripts/03_plot_xy_fit.py) 在最终配对样本上画出。

第一张图的左栏是进入最终配对的公司–年度 `GI`，同一公司同一年只计一次；右栏是配对绝对差 `AbsGI = |GI_i - GI_j|`。两栏共用 `[0, 1]`、箱宽 0.02，纵轴是该箱内的观测占比，并画出均值和中位数。

![公司–年度 GI 与配对绝对差的分布](outputs/figures/gi_and_absdiff_distribution.png)

第二张图对上面两个变量分别做行业内 z-score。行业是 `ExpertiseIndustryCode`，2021–2024 年合在同一行业里计算：减去该行业均值，再除以该行业样本标准差。两栏共用箱宽 0.20。

![GI 与绝对差的行业内 z-score 分布](outputs/figures/gi_and_absdiff_zscore_distribution.png)

## 三、第二版回归

两条因变量使用同一套 1,467,029 对，都吸收行业固定效应和年度固定效应。每条因变量有两条规格：只有 `SameAF`，以及 `SameAF` 加上 28 个控制项和 8 个扩散通道。四套标准误共用同一组系数。

- **AbsGI**：因变量是配对绝对差。
- **AbsGI_z**：因变量是 `AbsGI` 的行业内 z-score，口径与第二张图的右栏相同。

四套标准误是：

- 经典 OLS
- 行交集双向聚类：第一版公式，交集项是 `S_row`，这里只作为对照
- 面板修正双向聚类：交集项改为同一公司对跨年加总后的 `S_pair`
- dyadic：主推断

配对样本是 2021–2024 年的配对–年度面板：无序公司对 526,801 个，其中 430,191 对跨年重复，93.4% 的回归行来自这些重复对。`SameAF` 的四套标准误对照见 [gi_abs_sameaf_se_compare.csv](outputs/tables/regression/gi_abs_sameaf_se_compare.csv)。

| 因变量 | 规格 | SameAF系数 | dyadic标准误 | t值 | p值 | 星号 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `AbsGI` | 只有自变量 | -0.000772 | 0.001495 | -0.516 | 0.6057 | |
| `AbsGI` | 全部控制变量 | 0.000070 | 0.001423 | 0.049 | 0.9610 | |
| `AbsGI_z` | 只有自变量 | -0.005117 | 0.010053 | -0.509 | 0.6108 | |
| `AbsGI_z` | 全部控制变量 | 0.000574 | 0.009583 | 0.060 | 0.9522 | |

`AbsGI` 和 `AbsGI_z` 在 dyadic 标准误下仍接近 0，且不显著。

其他变量的系数见 [gi_abs_coefficients_se_compare.csv](outputs/tables/regression/gi_abs_coefficients_se_compare.csv)。样本筛选、缩尾边界和描述统计分别见 [gi_abs_sample_flow.csv](outputs/tables/sample/gi_abs_sample_flow.csv)、[gi_abs_winsor_bounds.csv](outputs/tables/sample/gi_abs_winsor_bounds.csv) 和 [gi_abs_descriptive_statistics.csv](outputs/tables/sample/gi_abs_descriptive_statistics.csv)。行业缩放见 [gi_abs_zscore_industry_scale.csv](outputs/tables/regression/gi_abs_zscore_industry_scale.csv)。面板诊断见 [pair_panel_diagnostics.csv](outputs/tables/sample/pair_panel_diagnostics.csv)。
