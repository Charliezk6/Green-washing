"""估计 GI 绝对差的两条主回归。

因变量都是 AbsGI。两条规格使用同一套配对，都吸收行业固定效应和年度固定效应。
标准误对证券代码_i 和证券代码_j 做双向聚类。

    AbsGI 对 SameAF
    AbsGI 对 SameAF、14 个控制变量的最小值和绝对差、8 个扩散通道

脚本自上而下执行。数据核对没有通过时不估计。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

# %%
# 0. 路径、控制变量和两条规格的解释变量
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
CHECK_PATH = ROOT / "outputs" / "logs" / "gi_abs_data_checks.json"
TABLE_DIR = ROOT / "outputs" / "tables"
LOG_PATH = ROOT / "outputs" / "logs" / "gi_abs_regression.txt"

CONTROLS = [
    "Size", "Lev", "ROA", "CFO", "Growth", "FirmAge",
    "SOE", "Dual", "BoardSize", "IndependentDirectorRatio",
    "Big4", "LnAuditFee", "AuditorTenure", "IsChangeFirm",
]
CHANNELS = [
    "SameProvince", "SameCity", "SameOfficeZip4", "SameGroup",
    "SameBlockholder", "BoardInterlock", "BothInquired", "SupplyChainLink",
]
FULL_REGRESSORS = ["SameAF"]
for name in CONTROLS:
    FULL_REGRESSORS.extend([f"{name}_min", f"{name}_abs"])
FULL_REGRESSORS.extend(CHANNELS)

# %%
# 1. 读入样本。构造样本的脚本没有通过核对时，不继续估计。
checks = json.loads(CHECK_PATH.read_text(encoding="utf-8"))
if not checks.get("passed"):
    raise RuntimeError("数据核对没有通过，不运行回归")
data = pd.read_parquet(SAMPLE_PATH)

firms = pd.unique(np.concatenate([data["证券代码_i"].to_numpy(), data["证券代码_j"].to_numpy()]))
firm_years = set(zip(data["证券代码_i"], data["时间"])) | set(zip(data["证券代码_j"], data["时间"]))
facts = {
    "样本量": int(len(data)),
    "同所配对数": int(data["SameAF"].sum()),
    "行业数": int(data["ExpertiseIndustryCode"].nunique()),
    "年度数": int(data["时间"].nunique()),
    "行业年度格子数": int(data.groupby(["时间", "ExpertiseIndustryCode"]).ngroups),
    "聚类单位数_i": int(data["证券代码_i"].nunique()),
    "聚类单位数_j": int(data["证券代码_j"].nunique()),
    "公司数": int(len(firms)),
    "进入配对的公司年度数": int(len(firm_years)),
}
expected = {
    "样本量": 1467029,
    "同所配对数": 109012,
    "行业数": 47,
    "年度数": 4,
    "行业年度格子数": 187,
    "聚类单位数_i": 4554,
    "聚类单位数_j": 4556,
    "公司数": 4604,
    "进入配对的公司年度数": 15380,
}
for name, value in expected.items():
    if facts[name] != value:
        raise AssertionError(f"{name} 是 {facts[name]}，应为 {value}")

# %%
# 2. 记录 AbsGI 的分布，以及没有进入任何配对的那一个公司–年度
specifications = [("只有自变量", ["SameAF"]), ("全部控制变量", FULL_REGRESSORS)]
same_rows = []
full_rows = []
log_lines = []

quantiles = data["AbsGI"].quantile([0, 0.25, 0.5, 0.75, 1])
log_lines.append(f"AbsGI 均值 {data['AbsGI'].mean():.6f}，标准差 {data['AbsGI'].std():.6f}")
log_lines.append(
    "AbsGI 分位数 "
    + "，".join(f"{label} {quantiles.loc[label]:.6f}" for label in quantiles.index)
)
log_lines.append(
    f"聚类单位 i {facts['聚类单位数_i']}，j {facts['聚类单位数_j']}，样本量 {facts['样本量']}"
)
unused = checks["unused_firm_year"]
log_lines.append(
    f"未进入配对的公司–年度：{unused['时间']} 年 {unused['ExpertiseIndustryCode']}，证券代码 {unused['证券代码']}"
)

# %%
# 3. 逐条规格估计
# 行业和年度固定效应用可加的双向去均值吸收，不把虚拟变量放进回归。
# 年度效应里，数据中最先出现的那一年作为基准，并被吸收进行业效应。
# 同一家公司会作为许多配对的 i，也会作为许多配对的 j。
# 方差用 Cameron–Gelbach–Miller 双向聚类：
#     Var = (X'X)^{-1} (S_i + S_j - S_row) (X'X)^{-1}
# 样本量很大，t 统计量的双侧 p 值用标准正态分布计算。
for label, regressors in specifications:
    industry_values = data["ExpertiseIndustryCode"].to_numpy()
    year_values = data["时间"].to_numpy()
    values = np.column_stack([
        data["AbsGI"].to_numpy(dtype=float),
        data[regressors].to_numpy(dtype=float),
    ])
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]

    industry_codes, _ = pd.factorize(industry_values, sort=False)
    year_codes, _ = pd.factorize(year_values, sort=False)
    n_industry = int(industry_codes.max()) + 1
    n_year = int(year_codes.max()) + 1
    cell = industry_codes * n_year + year_codes
    n_cells = n_industry * n_year
    counts = np.bincount(cell, minlength=n_cells).astype(float).reshape(n_industry, n_year)
    sums = np.zeros((n_cells, values.shape[1]), dtype=float)
    np.add.at(sums, cell, values)
    sums = sums.reshape(n_industry, n_year, values.shape[1])

    width = n_industry + n_year - 1
    fe_cross = np.zeros((width, width), dtype=float)
    fe_product = np.zeros((width, values.shape[1]), dtype=float)
    industry_index = np.arange(n_industry)
    fe_cross[industry_index, industry_index] = counts.sum(axis=1)
    fe_product[:n_industry] = sums.sum(axis=1)
    for year_index in range(1, n_year):
        column = n_industry + year_index - 1
        fe_cross[:n_industry, column] = counts[:, year_index]
        fe_cross[column, :n_industry] = counts[:, year_index]
        fe_cross[column, column] = counts[:, year_index].sum()
        fe_product[column] = sums[:, year_index, :].sum(axis=0)
    fe_coefficients = np.linalg.solve(fe_cross, fe_product)
    industry_effect = fe_coefficients[:n_industry]
    year_effect = np.zeros((n_year, values.shape[1]), dtype=float)
    year_effect[1:] = fe_coefficients[n_industry:]
    demeaned = values - industry_effect[industry_codes] - year_effect[year_codes]

    industry_sum = np.zeros((n_industry, values.shape[1]), dtype=float)
    year_sum = np.zeros((n_year, values.shape[1]), dtype=float)
    np.add.at(industry_sum, industry_codes, demeaned)
    np.add.at(year_sum, year_codes, demeaned)
    industry_mean = industry_sum / counts.sum(axis=1)[:, None]
    year_mean = year_sum / counts.sum(axis=0)[:, None]
    if max(np.max(np.abs(industry_mean)), np.max(np.abs(year_mean))) > 1e-8:
        raise RuntimeError("去均值后的行业或年度均值没有落到 0 附近")

    outcome = demeaned[:, 0]
    design = demeaned[:, 1:]
    xtx = design.T @ design
    beta = np.linalg.solve(xtx, design.T @ outcome)
    residual = outcome - design @ beta
    scores = design * residual[:, None]

    # 组内得分加总后做有限样本修正：乘以 G/(G-1)。行层面的一块用同样的修正。
    codes_i = pd.factorize(data["证券代码_i"], sort=False)[0]
    n_groups_i = int(codes_i.max()) + 1
    summed_i = np.zeros((n_groups_i, scores.shape[1]), dtype=float)
    np.add.at(summed_i, codes_i, scores)
    meat_i = (summed_i.T @ summed_i) * (n_groups_i / (n_groups_i - 1))

    codes_j = pd.factorize(data["证券代码_j"], sort=False)[0]
    n_groups_j = int(codes_j.max()) + 1
    summed_j = np.zeros((n_groups_j, scores.shape[1]), dtype=float)
    np.add.at(summed_j, codes_j, scores)
    meat_j = (summed_j.T @ summed_j) * (n_groups_j / (n_groups_j - 1))

    n_rows = int(scores.shape[0])
    meat_row = (scores.T @ scores) * (n_rows / (n_rows - 1))
    xtx_inv = np.linalg.inv(xtx)
    variance = xtx_inv @ (meat_i + meat_j - meat_row) @ xtx_inv
    variance_i = xtx_inv @ meat_i @ xtx_inv
    variance_j = xtx_inv @ meat_j @ xtx_inv

    # 双向聚类的对角元偶尔不是有限正数时，改用较大的那一个单边聚类方差。
    fallbacks = []
    se_diagonal = np.diag(variance).copy()
    for index, name in enumerate(regressors):
        if not np.isfinite(se_diagonal[index]) or se_diagonal[index] <= 0:
            se_diagonal[index] = max(float(variance_i[index, index]), float(variance_j[index, index]))
            fallbacks.append(name)
            if not np.isfinite(se_diagonal[index]) or se_diagonal[index] <= 0:
                raise RuntimeError(f"{name} 的聚类方差不是有限正数")
    standard_error = np.sqrt(se_diagonal)
    t_value = beta / standard_error
    p_value = 2 * norm.sf(np.abs(t_value))
    stars = []
    for value in p_value:
        if value < 0.01:
            stars.append("***")
        elif value < 0.05:
            stars.append("**")
        elif value < 0.10:
            stars.append("*")
        else:
            stars.append("")

    estimates = pd.DataFrame({
        "变量": regressors,
        "系数": beta,
        "双向聚类标准误": standard_error,
        "t值": t_value,
        "p值": p_value,
        "星号": stars,
    })
    estimates.insert(0, "规格", label)
    for name, value in facts.items():
        estimates[name] = value
    full_rows.append(estimates)

    same = estimates.loc[estimates["变量"].eq("SameAF")].iloc[0]
    same_rows.append({
        "规格": label,
        "SameAF系数": same["系数"],
        "双向聚类标准误": same["双向聚类标准误"],
        "t值": same["t值"],
        "p值": same["p值"],
        "星号": same["星号"],
        **facts,
    })
    fallback_text = "无回退" if not fallbacks else "、".join(fallbacks) + " 改用较大的单边聚类方差"
    log_lines.append(f"{label}：行业与年度固定效应直接消去，{fallback_text}")
    log_lines.append(
        f"{label} SameAF 系数 {same['系数']:.6f}，标准误 {same['双向聚类标准误']:.6f}，"
        f"t {same['t值']:.3f}，p {same['p值']:.4f} {same['星号']}"
    )

# %%
# 4. 写出 SameAF 结果、全部系数和运行记录
TABLE_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(same_rows).to_csv(TABLE_DIR / "gi_abs_sameaf_results.csv", index=False, encoding="utf-8-sig")
pd.concat(full_rows, ignore_index=True).to_csv(TABLE_DIR / "gi_abs_full_coefficients.csv", index=False, encoding="utf-8-sig")
LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
