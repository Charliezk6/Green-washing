# GI 绝对差回归说明

本目录检验同一年度、同一行业内由同一家会计师事务所审计的两家公司，其环境信息披露结构的绝对差异是否更小。公司–年度的实质性披露占比记为 `GI`，配对绝对差记为 `AbsGI = |GI_i - GI_j|`，核心解释变量是双方当年是否同所审计（`SameAF`）。

## 一、文件夹

### scripts

- [01_build_gi_abs_sample.py](scripts/01_build_gi_abs_sample.py)：构造最终配对回归样本。
- [02_run_gi_abs_regression.py](scripts/02_run_gi_abs_regression.py)：估计 V0。
- [03_describe_regression_variables.py](scripts/03_describe_regression_variables.py)：对进入回归的变量做描述统计。
- [04_plot_xy_fit.py](scripts/04_plot_xy_fit.py)：画下面两张分布图。
- [05_run_gi_abs_variants.py](scripts/05_run_gi_abs_variants.py)：估计 V1–V3，并与 V0 叠成对照表。

### data

- [gi_abs_regression_sample.parquet](data/gi_abs_regression_sample.parquet)：最终配对样本，四版回归共用。

### outputs/figures

- [gi_and_absdiff_distribution.png](outputs/figures/gi_and_absdiff_distribution.png)：公司–年度 `GI` 与配对 `AbsGI` 的直方图。
- [gi_and_absdiff_zscore_distribution.png](outputs/figures/gi_and_absdiff_zscore_distribution.png)：上述两个变量做行业内 z-score 后的直方图。

### outputs/logs

- [gi_abs_data_checks.json](outputs/logs/gi_abs_data_checks.json)：样本构造的核对结果。
- [gi_abs_regression.txt](outputs/logs/gi_abs_regression.txt)：V0 的运行日志。
- [gi_abs_variants.txt](outputs/logs/gi_abs_variants.txt)：V1–V3 的运行日志，以及系数核对。

### outputs/tables/sample

- [gi_abs_sample_flow.csv](outputs/tables/sample/gi_abs_sample_flow.csv)：从原始配对到最终样本的筛选流水。
- [gi_abs_winsor_bounds.csv](outputs/tables/sample/gi_abs_winsor_bounds.csv)：连续控制变量的 1%/99% 缩尾边界。
- [gi_abs_descriptive_statistics.csv](outputs/tables/sample/gi_abs_descriptive_statistics.csv)：回归变量在最终样本上的描述统计。

### outputs/tables/regression

- [gi_abs_version_index.csv](outputs/tables/regression/gi_abs_version_index.csv)：V0–V3 各改了什么，以及点估计与哪一版相同。
- [gi_abs_sameaf.csv](outputs/tables/regression/gi_abs_sameaf.csv)：四版、两条规格的 `SameAF` 结果。
- [gi_abs_coefficients.csv](outputs/tables/regression/gi_abs_coefficients.csv)：四版的全部系数。
- [gi_abs_zscore_industry_scale.csv](outputs/tables/regression/gi_abs_zscore_industry_scale.csv)：每个行业用来做 `AbsGI` z-score 的配对数、均值和标准差。

[baseline](outputs/tables/regression/baseline) 是脚本 02 写出的 V0 原始表：[gi_abs_sameaf_v0.csv](outputs/tables/regression/baseline/gi_abs_sameaf_v0.csv) 和 [gi_abs_coefficients_v0.csv](outputs/tables/regression/baseline/gi_abs_coefficients_v0.csv)。这组系数已经在上面的长表里，阅读时用长表即可。

## 二、分布图怎么做的

两张图都由 [04_plot_xy_fit.py](scripts/04_plot_xy_fit.py) 在最终配对样本上画出。

第一张图的左栏是进入最终配对的公司–年度 `GI`，同一公司同一年只计一次；右栏是配对绝对差 `AbsGI = |GI_i - GI_j|`。两栏共用 `[0, 1]`、箱宽 0.02，纵轴是该箱内的观测占比，并画出均值和中位数。

![公司–年度 GI 与配对绝对差的分布](outputs/figures/gi_and_absdiff_distribution.png)

第二张图对上面两个变量分别做行业内 z-score。行业是 `ExpertiseIndustryCode`，2021–2024 年合在同一行业里计算：减去该行业均值，再除以该行业样本标准差。两栏共用箱宽 0.20。

![GI 与绝对差的行业内 z-score 分布](outputs/figures/gi_and_absdiff_zscore_distribution.png)

## 三、四个回归版本

四版使用同一套 1,467,029 对，都吸收行业固定效应和年度固定效应。每版有两条规格：只有 `SameAF`，以及 `SameAF` 加上 28 个控制项和 8 个扩散通道。

- **V0**：因变量是 `AbsGI`。标准误按 `证券代码_i` 和 `证券代码_j` 做双向聚类。
- **V1**：因变量仍是 `AbsGI`。标准误改为经典 OLS。点估计与 V0 相同。
- **V2**：因变量改为 `AbsGI` 的行业内 z-score，口径与第二张图的右栏相同。标准误仍是双向聚类。
- **V3**：因变量与 V2 相同。标准误改为经典 OLS。点估计与 V2 相同。

`SameAF` 的系数、标准误、t 值和 p 值见 [gi_abs_sameaf.csv](outputs/tables/regression/gi_abs_sameaf.csv)。四版对照见 [gi_abs_version_index.csv](outputs/tables/regression/gi_abs_version_index.csv)。

其他变量的系数见 [gi_abs_coefficients.csv](outputs/tables/regression/gi_abs_coefficients.csv)。样本筛选、缩尾边界和描述统计分别见 [gi_abs_sample_flow.csv](outputs/tables/sample/gi_abs_sample_flow.csv)、[gi_abs_winsor_bounds.csv](outputs/tables/sample/gi_abs_winsor_bounds.csv) 和 [gi_abs_descriptive_statistics.csv](outputs/tables/sample/gi_abs_descriptive_statistics.csv)。行业缩放见 [gi_abs_zscore_industry_scale.csv](outputs/tables/regression/gi_abs_zscore_industry_scale.csv)。
