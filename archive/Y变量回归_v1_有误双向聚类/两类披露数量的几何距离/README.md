# 第一版：有误的双向聚类

本目录保存两类披露数量几何距离回归的第一版脚本、表和日志。当前阅读用 [两类披露数量的几何距离](../../../Diffusion%20of%20Environmental%20Disclosure/Y%20variable+regression/两类披露数量的几何距离) 里的第二版结果，主推断看 dyadic 标准误。

第一版按 `证券代码_i` 和 `证券代码_j` 做 Cameron–Gelbach–Miller 双向聚类，交集项是行层面的 `S_row`：

`Var = (X'X)^{-1} (S_i + S_j - S_row) (X'X)^{-1}`

这套公式只在“每对只出现一次”时成立。最终样本是 2021–2024 配对–年度面板，无序公司对 526,801 个，其中 430,191 对跨年重复。

第一版同时报告这套双向聚类和经典 OLS。经典 OLS 下显著的原始条数几何距离，在第二版 dyadic 标准误下不再显著。

这些脚本按历史快照保存，路径仍指向归档前的位置，不作为当前可重跑流程。

## 文件

- [scripts/02_run_geometry_distance_regression.py](scripts/02_run_geometry_distance_regression.py)：估计两条几何距离对 `SameAF` 的回归。
- [outputs/tables/regression/geometry_distance_sameaf.csv](outputs/tables/regression/geometry_distance_sameaf.csv)：两条因变量、两种标准误、两条规格的 `SameAF` 结果。
- [outputs/tables/regression/geometry_distance_coefficients.csv](outputs/tables/regression/geometry_distance_coefficients.csv)：同样划分下的全部系数。
- [outputs/tables/regression/geometry_distance_version_index.csv](outputs/tables/regression/geometry_distance_version_index.csv)：两条因变量各是什么。
- [outputs/logs/geometry_distance_regression.txt](outputs/logs/geometry_distance_regression.txt)：第一版运行记录。
