# 两类披露数量的几何距离（个人认为这个只能表现披露本身的相似度，好像区分不了两类披露的区别）

本目录在两类披露数量标准化绝对差的最终配对上，把实质性披露和象征性披露的标准化绝对差合成几何距离，画出分布，并按披露条数标准化绝对差回归的规格估计 `SameAF`。

## 一、文件夹

### scripts

- [01_plot_geometry_distance.py](scripts/01_plot_geometry_distance.py)：由四条标准化绝对差计算两条几何距离，核对斜边公式，并画下面两张分布图。
- [02_run_geometry_distance_regression.py](scripts/02_run_geometry_distance_regression.py)：估计两条几何距离对 `SameAF` 的回归。
- [03_run_geometry_distance_se_compare.py](scripts/03_run_geometry_distance_se_compare.py)：在现有点估计上重算四套标准误。

### data

- [geometry_distance_pairs.parquet](data/geometry_distance_pairs.parquet)：配对键、`DistZ` 和 `DistZ_log`，回归直接读取这个文件。

### outputs/figures

- [geometry_distance_distribution.png](outputs/figures/geometry_distance_distribution.png)：原始条数标准化之后的配对几何距离。
- [geometry_log_distance_distribution.png](outputs/figures/geometry_log_distance_distribution.png)：`log(1+条数)` 标准化之后的配对几何距离。

### outputs/tables

- [geometry_distance_version_index.csv](outputs/tables/regression/geometry_distance_version_index.csv)：两条因变量各是什么，以及两种标准误共用点估计。
- [geometry_distance_sameaf.csv](outputs/tables/regression/geometry_distance_sameaf.csv)：两条因变量、两种标准误、两条规格的 `SameAF` 结果。
- [geometry_distance_coefficients.csv](outputs/tables/regression/geometry_distance_coefficients.csv)：同样划分下的全部系数。
- [geometry_distance_sameaf_se_compare.csv](outputs/tables/regression/geometry_distance_sameaf_se_compare.csv)：两条因变量、两条规格、四套标准误的 `SameAF` 对照。
- [geometry_distance_sameaf_se_compare_long.csv](outputs/tables/regression/geometry_distance_sameaf_se_compare_long.csv)：同一对照的长表。
- [geometry_distance_coefficients_se_compare.csv](outputs/tables/regression/geometry_distance_coefficients_se_compare.csv)：四套标准误下的全部系数。
- [geometry_distance_se_compare_notes.txt](outputs/tables/regression/geometry_distance_se_compare_notes.txt)：对照表注释。

### outputs/logs

- [geometry_distance_regression.txt](outputs/logs/geometry_distance_regression.txt)：因变量分布、每个 `SameAF` 结果，以及聚类方差回退。
- [geometry_distance_se_compare.txt](outputs/logs/geometry_distance_se_compare.txt)：四套标准误的运行记录。

## 二、构造

配对来自 [count_abs_z_pairs.parquet](../两类披露数量标准化的绝对值差/data/count_abs_z_pairs.parquet)，共 1,467,029 对，双方处于同一年度、同一 `ExpertiseIndustryCode`。`AbsZ_X`、`AbsZ_Y`、`AbsZ_logX`、`AbsZ_logY` 的定义见该目录。行业均值和标准差仍用 [count_z_industry_scale.csv](../两类披露数量标准化的绝对值差/outputs/tables/count_z_industry_scale.csv)，按公司–年度计算，这里不重新计算。

公司落在实质性披露 z-score 和象征性披露 z-score 构成的平面上。几何距离是连接配对两点的直线长度，也就是两条绝对差构成的直角三角形的斜边：

`DistZ = sqrt(AbsZ_X² + AbsZ_Y²)`

`DistZ_log = sqrt(AbsZ_logX² + AbsZ_logY²)`

`DistZ = 0` 当且仅当两侧的实质性条数相同，并且象征性条数也相同。这样的配对有 18,640 对，占 1.3%。`log(1+·)` 严格递增，所以 `DistZ_log` 的零值落在同一批配对上。脚本核对了几何距离与斜边公式的最大误差小于 `1e-8`。距离不小于其中任何一条绝对差，也不大于两条绝对差之和。

## 三、分布图

两张图都由 [01_plot_geometry_distance.py](scripts/01_plot_geometry_distance.py) 在全部 1,467,029 对上画出。每张图只有一栏，因为两类披露已经合成一个距离。纵轴是该箱内观测占全部配对的比例，实线是均值，虚线是中位数。柱子权重按全部配对计算；超过横轴右端的观测不画进柱子，占比写在标题里。横轴右端取不小于 99% 分位数的最小 0.5 倍数，使右尾不超过 1%。箱宽在 0.01 的倍数里选取，使柱子落在 30 到 40 根。

第一张图是原始条数，横轴 0 到 7，箱宽 0.20，共 35 根柱子。均值是 1.407，中位数是 0.993，标准差是 1.436，超过 7 的占 0.88%。

![原始条数的几何距离](outputs/figures/geometry_distance_distribution.png)

第二张图先取 `log(1+条数)`，再做同样的几何距离。横轴 0 到 4.5，箱宽 0.15，共 30 根柱子。均值是 1.670，中位数是 1.485，标准差是 1.091，超过 4.5 的占 0.93%。

![对数条数的几何距离](outputs/figures/geometry_log_distance_distribution.png)

## 四、回归

两条因变量使用同一套 1,467,029 对，都吸收行业固定效应和年度固定效应。每条因变量有两条规格：只有 `SameAF`，以及 `SameAF` 加上 28 个控制项和 8 个扩散通道。每种点估计报告两种标准误。因变量已经是行业内 z-score 平面上的距离，这里不再对距离做第二次 z-score。

- **DistZ，双向聚类，只有自变量**：因变量是原始披露条数的几何距离。标准误按 `证券代码_i` 和 `证券代码_j` 做双向聚类。
- **DistZ，经典 OLS，只有自变量**：因变量仍是 `DistZ`。标准误改为经典 OLS。点估计与双向聚类相同。
- **DistZ，双向聚类，全部控制变量**：因变量仍是 `DistZ`。标准误仍是双向聚类。
- **DistZ，经典 OLS，全部控制变量**：因变量仍是 `DistZ`。标准误改为经典 OLS。点估计与双向聚类相同。
- **DistZ_log，双向聚类，只有自变量**：因变量是 `log(1+条数)` 的几何距离。标准误仍是双向聚类。
- **DistZ_log，经典 OLS，只有自变量**：因变量仍是 `DistZ_log`。标准误改为经典 OLS。点估计与双向聚类相同。
- **DistZ_log，双向聚类，全部控制变量**：因变量仍是 `DistZ_log`。标准误仍是双向聚类。
- **DistZ_log，经典 OLS，全部控制变量**：因变量仍是 `DistZ_log`。标准误改为经典 OLS。点估计与双向聚类相同。

`SameAF` 的系数是同所配对相对其他配对的几何距离差距，单位是行业标准差。正号表示同所配对在实质性披露和象征性披露构成的平面上更远。值得关注的结果如下，标准误都是经典 OLS。

| 因变量 | 规格 | SameAF系数 | 标准误 | t值 | p值 | 星号 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `DistZ` | 只有自变量 | 0.007479 | 0.004494 | 1.664 | 0.0961 | * |
| `DistZ` | 全部控制变量 | 0.016752 | 0.004406 | 3.802 | 0.0001 | *** |


原始条数的几何距离在加入全部控制变量后，同所配对远 0.017 个行业标准差，大约是该距离均值 1.407 的 1.2%。`log(1+条数)` 的几何距离在两个规格里都接近 0。

全部 `SameAF` 的系数、标准误、t 值和 p 值见 [geometry_distance_sameaf.csv](outputs/tables/regression/geometry_distance_sameaf.csv)。两条因变量的对照见 [geometry_distance_version_index.csv](outputs/tables/regression/geometry_distance_version_index.csv)。

主推断改用 dyadic 标准误后，`DistZ` 在全部控制变量规格下的 `SameAF` 系数仍是 0.016752，标准误是 0.018170，p 值是 0.3566。四套标准误对照见 [geometry_distance_sameaf_se_compare.csv](outputs/tables/regression/geometry_distance_sameaf_se_compare.csv)。

其他变量的系数见 [geometry_distance_coefficients.csv](outputs/tables/regression/geometry_distance_coefficients.csv)。运行记录见 [geometry_distance_regression.txt](outputs/logs/geometry_distance_regression.txt)。
