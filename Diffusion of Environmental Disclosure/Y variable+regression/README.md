# 环境信息披露差异的配对回归

本目录构造同一年度、同一行业公司对的披露差异，并估计双方当年是否同所审计（`SameAF`）与这些差异的关系。三套回归共用 [GI绝对差回归](GI绝对差回归) 写出的最终配对样本。

## 一、子目录

- [GI绝对差回归](GI绝对差回归)：构造最终配对样本，检验 `AbsGI = |GI_i - GI_j|`。
- [两类披露数量标准化的绝对值差](两类披露数量标准化的绝对值差)：在同一套配对上构造实质性、象征性披露条数的标准化绝对差。
- [两类披露数量的几何距离](两类披露数量的几何距离)：把两类标准化绝对差合成几何距离。
- [shared](shared)：第二版回归共用的固定效应吸收和四套标准误。
- 第一版文件在项目根目录的 [archive/Y变量回归_v1_有误双向聚类](../../archive/Y变量回归_v1_有误双向聚类)。

## 二、两版标准误

点估计、样本、因变量和固定效应两版相同。差别只在标准误。

**第一版**按 `证券代码_i` 和 `证券代码_j` 做 Cameron–Gelbach–Miller 双向聚类，交集项是行层面的 `S_row`：

`Var = (X'X)^{-1} (S_i + S_j - S_row) (X'X)^{-1}`

这套公式只在“每对只出现一次”时成立。最终样本是 2021–2024 配对–年度面板：无序公司对 526,801 个，其中 430,191 对跨年重复，93.4% 的回归行来自这些重复对。第一版脚本、表和日志放在 [archive/Y变量回归_v1_有误双向聚类](../../archive/Y变量回归_v1_有误双向聚类)。

**第二版**在同一组点估计上重算四套标准误：经典 OLS、行交集双向聚类、面板修正双向聚类、dyadic。面板修正双向聚类仍按这两列聚类，交集项改为同一公司对跨年加总后的 `S_pair`。dyadic 标准误把同一公司代码视为同一节点，允许共享一家公司的配对相关，并把同一无序对的各年收成一组。主推断用 dyadic。

行交集双向聚类在第二版里只作为对照列，由第二版脚本自己重算。第二版重跑只读构造产物和 [shared/pair_panel_se.py](shared/pair_panel_se.py)，不读 archive。

GI 目录第一版内部还有 V0–V3 四个格子。它们和第二版的四套标准误不是同一套编号。

## 三、当前阅读入口

- GI： [gi_abs_sameaf_se_compare.csv](GI绝对差回归/outputs/tables/regression/gi_abs_sameaf_se_compare.csv)
- 条数绝对差： [count_abs_z_sameaf_se_compare.csv](两类披露数量标准化的绝对值差/outputs/tables/regression/count_abs_z_sameaf_se_compare.csv)
- 几何距离： [geometry_distance_sameaf_se_compare.csv](两类披露数量的几何距离/outputs/tables/regression/geometry_distance_sameaf_se_compare.csv)

`AbsGI` 和 `AbsGI_z` 的 `SameAF` 系数接近 0。原始条数的象征性披露绝对差、以及原始条数的几何距离，在经典 OLS 下为正且显著；在 dyadic 标准误下不再显著。对数条数的绝对差和对数几何距离接近 0。
