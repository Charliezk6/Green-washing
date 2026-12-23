# 两类披露数量标准化绝对差

本目录在 GI 绝对差的最终配对上，构造实质性披露条数和象征性披露条数的标准化绝对差，画出分布，并按 GI 绝对差回归的规格估计 `SameAF`。

## 一、文件夹

### scripts

- [01_plot_abs_z_distribution.py](scripts/01_plot_abs_z_distribution.py)：构造四条因变量、核对恒等式，并画下面两张分布图。
- [02_run_count_abs_z_regression.py](scripts/02_run_count_abs_z_regression.py)：估计四条因变量对 `SameAF` 的回归。
- [03_run_count_abs_z_se_compare.py](scripts/03_run_count_abs_z_se_compare.py)：在现有点估计上重算四套标准误。

### data

- [count_abs_z_pairs.parquet](data/count_abs_z_pairs.parquet)：配对键和四条因变量，供以后回归使用。

### outputs/figures

- [count_abs_z_distribution.png](outputs/figures/count_abs_z_distribution.png)：原始条数标准化之后的配对绝对差。
- [count_log_abs_z_distribution.png](outputs/figures/count_log_abs_z_distribution.png)：`log(1+条数)` 标准化之后的配对绝对差。

### outputs/tables

- [count_z_industry_scale.csv](outputs/tables/count_z_industry_scale.csv)：每个行业的公司–年度数、均值和标准差。原始条数和对数各有一组。
- [count_abs_z_version_index.csv](outputs/tables/regression/count_abs_z_version_index.csv)：四条因变量各是什么，以及两种标准误共用点估计。
- [count_abs_z_sameaf.csv](outputs/tables/regression/count_abs_z_sameaf.csv)：四条因变量、两种标准误、两条规格的 `SameAF` 结果。
- [count_abs_z_coefficients.csv](outputs/tables/regression/count_abs_z_coefficients.csv)：同样划分下的全部系数。
- [count_abs_z_sameaf_se_compare.csv](outputs/tables/regression/count_abs_z_sameaf_se_compare.csv)：四条因变量、两条规格、四套标准误的 `SameAF` 对照。
- [count_abs_z_sameaf_se_compare_long.csv](outputs/tables/regression/count_abs_z_sameaf_se_compare_long.csv)：同一对照的长表。
- [count_abs_z_coefficients_se_compare.csv](outputs/tables/regression/count_abs_z_coefficients_se_compare.csv)：四套标准误下的全部系数。
- [count_abs_z_se_compare_notes.txt](outputs/tables/regression/count_abs_z_se_compare_notes.txt)：对照表注释。

### outputs/logs

- [count_abs_z_regression.txt](outputs/logs/count_abs_z_regression.txt)：因变量分布、每个 `SameAF` 结果，以及聚类方差回退。
- [count_abs_z_se_compare.txt](outputs/logs/count_abs_z_se_compare.txt)：四套标准误的运行记录。

## 二、构造

配对来自 [gi_abs_regression_sample.parquet](../GI绝对差回归/data/gi_abs_regression_sample.parquet)，共 1,467,029 对，双方处于同一年度、同一 `ExpertiseIndustryCode`。披露条数来自 [combined_greenwashing_auditor_expertise_panel.csv](../../../Regression/data/input/combined_greenwashing_auditor_expertise_panel.csv) 的 `X_实质性披露` 和 `Y_象征性披露`。

标准化只用这 1,467,029 对里出现过的公司–年度，每家公司每年只计一次，共 15,380 行、47 个行业。2021–2024 年合在同一行业里计算：减去该行业均值，再除以该行业样本标准差。均值和标准差按公司–年度计算，不按配对计算。

同一行业内均值会消掉，所以

`|Z_i − Z_j| = |数量_i − 数量_j| / 该行业公司–年度标准差`

这是用披露条数本身的离散程度当尺度。四条因变量是：

- `AbsZ_X`、`AbsZ_Y`：原始条数的行业内 z-score 之绝对差。
- `AbsZ_logX`、`AbsZ_logY`：先取 `log(1+条数)`，再做同样的 z-score 和绝对差。

`log(1+·)` 严格递增，两侧条数相等时，原始绝对差和对数绝对差同时为 0。实质性披露的零占比是 13.0%，象征性披露是 2.0%。脚本核对了这两组零值位置一致，以及绝对差与“条数差 / 行业标准差”的最大误差小于 `1e-8`。47 个行业的四组标准差都大于 0。

## 三、分布图

两张图都由 [01_plot_abs_z_distribution.py](scripts/01_plot_abs_z_distribution.py) 在全部 1,467,029 对上画出。左栏是实质性披露，右栏是象征性披露，两栏共用横轴和纵轴。纵轴是该箱内观测占全部配对的比例，实线是均值，虚线是中位数。柱子权重按全部配对计算；超过横轴右端的观测不画进柱子，占比写在标题里。

第一张图是原始条数，横轴 0 到 6，箱宽 0.20。实质性披露的均值是 0.890，中位数是 0.526，标准差是 1.110，超过 6 的占 0.50%。象征性披露的均值是 0.954，中位数是 0.635，标准差是 1.051，超过 6 的占 0.49%。

![原始条数的标准化绝对差](outputs/figures/count_abs_z_distribution.png)

第二张图先取 `log(1+条数)`，再做同样的标准化和绝对差。横轴 0 到 4，箱宽 0.10。实质性披露的均值是 1.099，中位数是 0.951，标准差是 0.885，超过 4 的占 0.05%。象征性披露的均值是 1.131，中位数是 0.968，标准差是 0.842，超过 4 的占 0.21%。

![对数条数的标准化绝对差](outputs/figures/count_log_abs_z_distribution.png)

## 四、回归

四条因变量使用同一套 1,467,029 对，都吸收行业固定效应和年度固定效应。每条因变量有两条规格：只有 `SameAF`，以及 `SameAF` 加上 28 个控制项和 8 个扩散通道。每种点估计报告两种标准误。

- **AbsZ_X，双向聚类**：因变量是原始实质性披露条数的标准化绝对差。标准误按 `证券代码_i` 和 `证券代码_j` 做双向聚类。
- **AbsZ_X，经典 OLS**：因变量仍是 `AbsZ_X`。标准误改为经典 OLS。点估计与双向聚类相同。
- **AbsZ_Y，双向聚类**：因变量是原始象征性披露条数的标准化绝对差。标准误仍是双向聚类。
- **AbsZ_Y，经典 OLS**：因变量仍是 `AbsZ_Y`。标准误改为经典 OLS。点估计与双向聚类相同。
- **AbsZ_logX，双向聚类**：因变量是 `log(1+实质性披露条数)` 的标准化绝对差。标准误仍是双向聚类。
- **AbsZ_logX，经典 OLS**：因变量仍是 `AbsZ_logX`。标准误改为经典 OLS。点估计与双向聚类相同。
- **AbsZ_logY，双向聚类**：因变量是 `log(1+象征性披露条数)` 的标准化绝对差。标准误仍是双向聚类。
- **AbsZ_logY，经典 OLS**：因变量仍是 `AbsZ_logY`。标准误改为经典 OLS。点估计与双向聚类相同。

值得关注的结果如下，标准误都是经典 OLS。

| 因变量 | 规格 | SameAF系数 | 标准误 | t值 | p值 | 星号 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `AbsZ_X` | 只有自变量 | 0.000514 | 0.003470 | 0.148 | 0.8822 | |
| `AbsZ_X` | 全部控制变量 | 0.005818 | 0.003406 | 1.708 | 0.0876 | * |
| `AbsZ_Y` | 只有自变量 | 0.010213 | 0.003295 | 3.099 | 0.0019 | *** |
| `AbsZ_Y` | 全部控制变量 | 0.017332 | 0.003265 | 5.308 | <0.001 | *** |

以上结果和原有的假设相反，这里体现同所配对的公司对实质性披露没什么影响，但是会让公司对的象征性披露差距变大

主推断改用 dyadic 标准误后，`AbsZ_Y` 在全部控制变量规格下的 `SameAF` 系数仍是 0.017332，标准误是 0.012870，p 值是 0.1780。四套标准误对照见 [count_abs_z_sameaf_se_compare.csv](outputs/tables/regression/count_abs_z_sameaf_se_compare.csv)。

`其他SameAF` 的系数、标准误、t 值和 p 值见 [count_abs_z_sameaf.csv](outputs/tables/regression/count_abs_z_sameaf.csv)。四条因变量的对照见 [count_abs_z_version_index.csv](outputs/tables/regression/count_abs_z_version_index.csv)。

其他变量的系数见 [count_abs_z_coefficients.csv](outputs/tables/regression/count_abs_z_coefficients.csv)。运行记录见 [count_abs_z_regression.txt](outputs/logs/count_abs_z_regression.txt)。行业缩放见 [count_z_industry_scale.csv](outputs/tables/count_z_industry_scale.csv)。
