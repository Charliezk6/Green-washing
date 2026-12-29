# 第一版：有误的双向聚类

本目录保存 GI 绝对差回归的第一版脚本、表和日志。当前阅读用 [GI绝对差回归](../../../Diffusion%20of%20Environmental%20Disclosure/Y%20variable+regression/GI绝对差回归) 里的第二版结果，主推断看 dyadic 标准误。

第一版按 `证券代码_i` 和 `证券代码_j` 做 Cameron–Gelbach–Miller 双向聚类，交集项是行层面的 `S_row`：

`Var = (X'X)^{-1} (S_i + S_j - S_row) (X'X)^{-1}`

这套公式只在“每对只出现一次”时成立。最终样本是 2021–2024 配对–年度面板，无序公司对 526,801 个，其中 430,191 对跨年重复。

这里的 V0–V3 是第一版内部的四个格子：`AbsGI` 或 `AbsGI_z`，再配双向聚类或经典 OLS。它们和第二版的四套标准误不是同一套编号。

这些脚本按历史快照保存，路径仍指向归档前的位置，不作为当前可重跑流程。

## 文件

- [scripts/02_run_gi_abs_regression.py](scripts/02_run_gi_abs_regression.py)：估计 V0。
- [scripts/05_run_gi_abs_variants.py](scripts/05_run_gi_abs_variants.py)：估计 V1–V3，并与 V0 叠成对照表。
- [outputs/tables/regression/baseline/gi_abs_sameaf_v0.csv](outputs/tables/regression/baseline/gi_abs_sameaf_v0.csv)：V0 的 `SameAF` 结果。
- [outputs/tables/regression/baseline/gi_abs_coefficients_v0.csv](outputs/tables/regression/baseline/gi_abs_coefficients_v0.csv)：V0 的全部系数。
- [outputs/tables/regression/gi_abs_sameaf.csv](outputs/tables/regression/gi_abs_sameaf.csv)：V0–V3、两条规格的 `SameAF` 结果。
- [outputs/tables/regression/gi_abs_coefficients.csv](outputs/tables/regression/gi_abs_coefficients.csv)：V0–V3 的全部系数。
- [outputs/tables/regression/gi_abs_version_index.csv](outputs/tables/regression/gi_abs_version_index.csv)：V0–V3 各改了什么。
- [outputs/logs/gi_abs_regression.txt](outputs/logs/gi_abs_regression.txt)：V0 的运行日志。
- [outputs/logs/gi_abs_variants.txt](outputs/logs/gi_abs_variants.txt)：V1–V3 的运行日志。
