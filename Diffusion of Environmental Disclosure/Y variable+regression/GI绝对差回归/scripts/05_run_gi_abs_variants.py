"""估计 GI 绝对差回归的三个对照版本，并与现有基准叠成一张长表。

V0 是已经写好的 AbsGI、双向聚类结果，这里只读入，不重新落盘。
V1 仍用 AbsGI，标准误改为经典 OLS。
V2 把因变量换成 AbsGI 的行业内 z-score，标准误仍是双向聚类。
V3 与 V2 共用点估计，标准误改为经典 OLS。

样本、解释变量、行业与年度固定效应都与 02_run_gi_abs_regression.py 相同。
行业内 z-score 与 04_plot_xy_fit.py 相同：按 ExpertiseIndustryCode
把 2021–2024 年合在一起，减去行业均值，再除以该行业样本标准差。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

# %%
# 0. 路径、控制变量和四版说明
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
CHECK_PATH = ROOT / "outputs" / "logs" / "gi_abs_data_checks.json"
BASELINE_SAME_PATH = ROOT / "outputs" / "tables" / "regression" / "baseline" / "gi_abs_sameaf_v0.csv"
BASELINE_FULL_PATH = ROOT / "outputs" / "tables" / "regression" / "baseline" / "gi_abs_coefficients_v0.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "regression"
LOG_PATH = ROOT / "outputs" / "logs" / "gi_abs_variants.txt"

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
SPECIFICATIONS = [("只有自变量", ["SameAF"]), ("全部控制变量", FULL_REGRESSORS)]
FACT_COLUMNS = [
    "样本量", "同所配对数", "行业数", "年度数", "行业年度格子数",
    "聚类单位数_i", "聚类单位数_j", "公司数", "进入配对的公司年度数",
]
COEF_TOLERANCE = 1e-8

# %%
# 1. 读入样本。构造样本的脚本没有通过核对时，不继续估计。
checks = json.loads(CHECK_PATH.read_text(encoding="utf-8"))
if not checks.get("passed"):
    raise RuntimeError("数据核对没有通过，不运行回归")

columns = ["AbsGI", "ExpertiseIndustryCode", "时间", "证券代码_i", "证券代码_j", *FULL_REGRESSORS]
data = pd.read_parquet(SAMPLE_PATH, columns=columns)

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

industry_codes, _ = pd.factorize(data["ExpertiseIndustryCode"], sort=False)
year_codes, _ = pd.factorize(data["时间"], sort=False)
industry_codes = np.asarray(industry_codes)
year_codes = np.asarray(year_codes)
n_industry = int(industry_codes.max()) + 1
n_year = int(year_codes.max()) + 1
n_absorbed = n_industry + n_year - 1
if n_absorbed != 50:
    raise AssertionError(f"被吸收的固定效应个数是 {n_absorbed}，应为 50")

codes_i = np.asarray(pd.factorize(data["证券代码_i"], sort=False)[0])
codes_j = np.asarray(pd.factorize(data["证券代码_j"], sort=False)[0])

# %%
# 2. AbsGI 的行业内 z-score，并留下每个行业的均值和标准差
scale = (
    data.groupby("ExpertiseIndustryCode", sort=True)["AbsGI"]
    .agg(配对数="size", AbsGI均值="mean", AbsGI标准差="std")
    .reset_index()
)
bad_scale = scale["AbsGI标准差"].isna() | scale["AbsGI标准差"].eq(0) | scale["配对数"].lt(2)
if bad_scale.any():
    bad_codes = "、".join(scale.loc[bad_scale, "ExpertiseIndustryCode"].astype(str))
    raise AssertionError(f"这些行业无法做 z-score：{bad_codes}")
if len(scale) != facts["行业数"]:
    raise AssertionError(f"行业缩放表有 {len(scale)} 行，应为 {facts['行业数']}")

center = data["ExpertiseIndustryCode"].map(scale.set_index("ExpertiseIndustryCode")["AbsGI均值"])
spread = data["ExpertiseIndustryCode"].map(scale.set_index("ExpertiseIndustryCode")["AbsGI标准差"])
abs_gi_z = ((data["AbsGI"] - center) / spread).to_numpy(dtype=float)
if abs(float(abs_gi_z.mean())) > 1e-8:
    raise AssertionError(f"AbsGI_z 的均值是 {float(abs_gi_z.mean())}，应接近 0")

# %%
# 3. 行业、年度去均值后的 OLS，以及两种标准误
def stars_for(p_value):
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
    return stars


def blank_stars(series):
    """空星号在基准表里会被读成缺失，写回时保持空白。"""
    return pd.Series(
        ["" if pd.isna(value) else str(value) for value in series],
        index=series.index,
        dtype="object",
    )


def absorb_industry_year(values):
    """用与主回归相同的可加行业、年度效应把每一列变成残差。"""
    values = np.asarray(values, dtype=float)
    cell = industry_codes * n_year + year_codes
    n_cells = n_industry * n_year
    counts = np.bincount(cell, minlength=n_cells).astype(float).reshape(n_industry, n_year)
    sums = np.zeros((n_cells, values.shape[1]), dtype=float)
    np.add.at(sums, cell, values)
    sums = sums.reshape(n_industry, n_year, values.shape[1])

    width = n_absorbed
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
    return demeaned


def twoway_standard_error(design, residual, regressors):
    """Cameron–Gelbach–Miller 双向聚类，回退规则与主回归相同。"""
    scores = design * residual[:, None]
    n_groups_i = int(codes_i.max()) + 1
    summed_i = np.zeros((n_groups_i, scores.shape[1]), dtype=float)
    np.add.at(summed_i, codes_i, scores)
    meat_i = (summed_i.T @ summed_i) * (n_groups_i / (n_groups_i - 1))

    n_groups_j = int(codes_j.max()) + 1
    summed_j = np.zeros((n_groups_j, scores.shape[1]), dtype=float)
    np.add.at(summed_j, codes_j, scores)
    meat_j = (summed_j.T @ summed_j) * (n_groups_j / (n_groups_j - 1))

    n_rows = int(scores.shape[0])
    meat_row = (scores.T @ scores) * (n_rows / (n_rows - 1))
    xtx_inv = np.linalg.inv(design.T @ design)
    variance = xtx_inv @ (meat_i + meat_j - meat_row) @ xtx_inv
    variance_i = xtx_inv @ meat_i @ xtx_inv
    variance_j = xtx_inv @ meat_j @ xtx_inv

    fallbacks = []
    se_diagonal = np.diag(variance).copy()
    for index, name in enumerate(regressors):
        if not np.isfinite(se_diagonal[index]) or se_diagonal[index] <= 0:
            se_diagonal[index] = max(float(variance_i[index, index]), float(variance_j[index, index]))
            fallbacks.append(name)
            if not np.isfinite(se_diagonal[index]) or se_diagonal[index] <= 0:
                raise RuntimeError(f"{name} 的聚类方差不是有限正数")
    return np.sqrt(se_diagonal), fallbacks


def estimate(y, regressors, se_types):
    x = data.loc[:, regressors].to_numpy(dtype=float)
    demeaned = absorb_industry_year(np.column_stack([np.asarray(y, dtype=float), x]))
    outcome = demeaned[:, 0]
    design = demeaned[:, 1:]
    xtx = design.T @ design
    beta = np.linalg.solve(xtx, design.T @ outcome)
    residual = outcome - design @ beta
    n_rows = int(outcome.shape[0])
    k = int(design.shape[1])
    df = n_rows - k - n_absorbed
    if df <= 0:
        raise RuntimeError(f"自由度是 {df}")
    ssr = float(residual @ residual)
    s2 = ssr / df
    xtx_inv_diagonal = np.diag(np.linalg.inv(xtx))
    if np.any(~np.isfinite(xtx_inv_diagonal)) or np.any(xtx_inv_diagonal <= 0):
        raise RuntimeError("经典 OLS 的 (X'X) 逆对角元不是有限正数")
    standard_errors = {}
    fallbacks = {}
    if "经典OLS" in se_types:
        standard_errors["经典OLS"] = np.sqrt(s2 * xtx_inv_diagonal)
    if "双向聚类" in se_types:
        standard_errors["双向聚类"], fallbacks["双向聚类"] = twoway_standard_error(
            design, residual, regressors
        )
    return {
        "beta": beta,
        "df": df,
        "s2": s2,
        "k": k,
        "standard_errors": standard_errors,
        "fallbacks": fallbacks,
    }


def coefficient_frame(version, outcome, se_type, label, regressors, beta, standard_error):
    if np.any(~np.isfinite(standard_error)) or np.any(standard_error <= 0):
        raise RuntimeError(f"{version} {label} 的标准误不是有限正数")
    t_value = beta / standard_error
    p_value = 2 * norm.sf(np.abs(t_value))
    frame = pd.DataFrame({
        "版本": version,
        "因变量": outcome,
        "标准误类型": se_type,
        "规格": label,
        "变量": regressors,
        "系数": beta,
        "标准误": standard_error,
        "t值": t_value,
        "p值": p_value,
        "星号": stars_for(p_value),
    })
    for name, value in facts.items():
        frame[name] = value
    return frame


# %%
# 4. 估计 V1–V3。AbsGI 只算经典标准误；z-score 同时算两种标准误。
outcomes = {
    "AbsGI": data["AbsGI"].to_numpy(dtype=float),
    "AbsGI_z": abs_gi_z,
}
se_types_for_outcome = {
    "AbsGI": ["经典OLS"],
    "AbsGI_z": ["经典OLS", "双向聚类"],
}
fitted = {}
for outcome_name, y in outcomes.items():
    for label, regressors in SPECIFICATIONS:
        fitted[(outcome_name, label)] = estimate(y, regressors, se_types_for_outcome[outcome_name])

version_jobs = [
    ("V1", "AbsGI", "经典OLS"),
    ("V2", "AbsGI_z", "双向聚类"),
    ("V3", "AbsGI_z", "经典OLS"),
]
estimated_frames = []
for version, outcome_name, se_type in version_jobs:
    for label, regressors in SPECIFICATIONS:
        fit = fitted[(outcome_name, label)]
        estimated_frames.append(coefficient_frame(
            version, outcome_name, se_type, label, regressors,
            fit["beta"], fit["standard_errors"][se_type],
        ))
estimated_full = pd.concat(estimated_frames, ignore_index=True)

# %%
# 5. 读入 V0，核对点估计，再把四版叠在一起
baseline_full = pd.read_csv(BASELINE_FULL_PATH, encoding="utf-8-sig")
baseline_same = pd.read_csv(BASELINE_SAME_PATH, encoding="utf-8-sig")
baseline_full["星号"] = blank_stars(baseline_full["星号"])
if len(baseline_full) != 1 + len(FULL_REGRESSORS):
    raise AssertionError(f"基准完整系数有 {len(baseline_full)} 行，应为 {1 + len(FULL_REGRESSORS)}")
if len(baseline_same) != 2:
    raise AssertionError(f"基准 SameAF 表有 {len(baseline_same)} 行，应为 2")

v0_full = pd.DataFrame({
    "版本": "V0",
    "因变量": "AbsGI",
    "标准误类型": "双向聚类",
    "规格": baseline_full["规格"],
    "变量": baseline_full["变量"],
    "系数": baseline_full["系数"],
    "标准误": baseline_full["双向聚类标准误"],
    "t值": baseline_full["t值"],
    "p值": baseline_full["p值"],
    "星号": baseline_full["星号"],
})
for name in FACT_COLUMNS:
    v0_full[name] = baseline_full[name]
    if int(baseline_full[name].iloc[0]) != facts[name]:
        raise AssertionError(f"基准表的{name}与当前样本不一致")

full = pd.concat([v0_full, estimated_full], ignore_index=True)
full["星号"] = blank_stars(full["星号"])

v1_vs_v0 = (
    full.loc[full["版本"].eq("V1"), ["规格", "变量", "系数"]]
    .merge(full.loc[full["版本"].eq("V0"), ["规格", "变量", "系数"]], on=["规格", "变量"], suffixes=("_v1", "_v0"))
)
v3_vs_v2 = (
    full.loc[full["版本"].eq("V3"), ["规格", "变量", "系数"]]
    .merge(full.loc[full["版本"].eq("V2"), ["规格", "变量", "系数"]], on=["规格", "变量"], suffixes=("_v3", "_v2"))
)
if len(v1_vs_v0) != len(baseline_full) or len(v3_vs_v2) != len(baseline_full):
    raise AssertionError("版本之间的系数行没有对齐")
diff_v1 = float((v1_vs_v0["系数_v1"] - v1_vs_v0["系数_v0"]).abs().max())
diff_v3 = float((v3_vs_v2["系数_v3"] - v3_vs_v2["系数_v2"]).abs().max())

same = full.loc[full["变量"].eq("SameAF")].copy()
same = same.rename(columns={"系数": "SameAF系数"}).drop(columns=["变量"])
version_order = {"V0": 0, "V1": 1, "V2": 2, "V3": 3}
spec_order = {"只有自变量": 0, "全部控制变量": 1}
same["_版本"] = same["版本"].map(version_order)
same["_规格"] = same["规格"].map(spec_order)
same = same.sort_values(["_版本", "_规格"], kind="mergesort").drop(columns=["_版本", "_规格"]).reset_index(drop=True)
full["_版本"] = full["版本"].map(version_order)
full["_规格"] = full["规格"].map(spec_order)
full = full.sort_values(["_版本", "_规格"], kind="mergesort").drop(columns=["_版本", "_规格"]).reset_index(drop=True)

v0_same = same.loc[same["版本"].eq("V0"), ["规格", "SameAF系数", "标准误", "t值", "p值"]]
baseline_same_aligned = baseline_same.rename(columns={"双向聚类标准误": "标准误"})[
    ["规格", "SameAF系数", "标准误", "t值", "p值"]
]
same_gap = v0_same.merge(baseline_same_aligned, on="规格", suffixes=("_out", "_base"))
if len(same_gap) != 2:
    raise AssertionError("对照表里的 V0 没有和基准 SameAF 表对齐")
for column in ["SameAF系数", "标准误", "t值", "p值"]:
    gap = float((same_gap[f"{column}_out"] - same_gap[f"{column}_base"]).abs().max())
    if gap > 0:
        raise AssertionError(f"对照表 V0 的{column}与基准 SameAF 表不一致")

if len(same) != 8:
    raise AssertionError(f"SameAF 对照表有 {len(same)} 行，应为 8")
if len(full) != 4 * (1 + len(FULL_REGRESSORS)):
    raise AssertionError(f"完整系数表有 {len(full)} 行，应为 {4 * (1 + len(FULL_REGRESSORS))}")

se_gap_v1 = float((
    same.loc[same["版本"].eq("V1"), "标准误"].to_numpy()
    - same.loc[same["版本"].eq("V0"), "标准误"].to_numpy()
).__abs__().max())
se_gap_v3 = float((
    same.loc[same["版本"].eq("V3"), "标准误"].to_numpy()
    - same.loc[same["版本"].eq("V2"), "标准误"].to_numpy()
).__abs__().max())

# %%
# 6. 运行记录。系数核对失败时只写日志，不写出结果表。
log_lines = [
    f"样本量 {facts['样本量']}，同所配对 {facts['同所配对数']}，行业 {facts['行业数']}，年度 {facts['年度数']}",
    f"被吸收的行业与年度效应个数 {n_absorbed}",
    (
        f"行业缩放：{len(scale)} 个行业，最少配对 {int(scale['配对数'].min())}，"
        f"最小标准差 {float(scale['AbsGI标准差'].min()):.6f}"
    ),
    f"AbsGI_z 均值 {float(abs_gi_z.mean()):.8f}，标准差 {float(abs_gi_z.std(ddof=1)):.8f}",
]
for label, regressors in SPECIFICATIONS:
    fit_raw = fitted[("AbsGI", label)]
    fit_z = fitted[("AbsGI_z", label)]
    if fit_raw["df"] != fit_z["df"]:
        raise AssertionError(f"{label} 的两种因变量自由度不一致")
    log_lines.append(
        f"{label}：k={fit_raw['k']}，自由度={fit_raw['df']}，"
        f"AbsGI 的 s^2={fit_raw['s2']:.8f}，AbsGI_z 的 s^2={fit_z['s2']:.8f}"
    )
    fallbacks = fit_z["fallbacks"].get("双向聚类", [])
    fallback_text = "无回退" if not fallbacks else "、".join(fallbacks) + " 改用较大的单边聚类方差"
    log_lines.append(f"{label} 的 AbsGI_z 双向聚类：{fallback_text}")

log_lines.append(f"V1 与 V0 系数最大绝对差 {diff_v1:.3e}")
log_lines.append(f"V3 与 V2 系数最大绝对差 {diff_v3:.3e}")
log_lines.append(f"V1 与 V0 的 SameAF 标准误最大绝对差 {se_gap_v1:.3e}")
log_lines.append(f"V3 与 V2 的 SameAF 标准误最大绝对差 {se_gap_v3:.3e}")
for _, row in same.iterrows():
    log_lines.append(
        f"{row['版本']} {row['规格']} SameAF 系数 {row['SameAF系数']:.6f}，"
        f"{row['标准误类型']}标准误 {row['标准误']:.6f}，"
        f"t {row['t值']:.3f}，p {row['p值']:.4f} {row['星号']}"
    )

check_failed = diff_v1 > COEF_TOLERANCE or diff_v3 > COEF_TOLERANCE or se_gap_v1 == 0 or se_gap_v3 == 0
if check_failed:
    log_lines.append("核对没有通过")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    raise AssertionError("系数或标准误核对没有通过，结果表未写出")

log_lines.append("核对通过")
index = pd.DataFrame([
    {
        "版本": "V0",
        "因变量": "AbsGI",
        "标准误类型": "双向聚类",
        "说明": "现有基准，不重新估计",
        "点估计与哪一版相同": "V0",
    },
    {
        "版本": "V1",
        "因变量": "AbsGI",
        "标准误类型": "经典OLS",
        "说明": "原回归去掉双向聚类，只改标准误",
        "点估计与哪一版相同": "V0",
    },
    {
        "版本": "V2",
        "因变量": "AbsGI_z",
        "标准误类型": "双向聚类",
        "说明": "因变量改为 AbsGI 的行业内 z-score，其余不变",
        "点估计与哪一版相同": "V2",
    },
    {
        "版本": "V3",
        "因变量": "AbsGI_z",
        "标准误类型": "经典OLS",
        "说明": "在 V2 上去掉双向聚类，只改标准误",
        "点估计与哪一版相同": "V2",
    },
])

# %%
# 7. 写出对照表、行业缩放和运行记录。不覆盖原来的基准表。
TABLE_DIR.mkdir(parents=True, exist_ok=True)
index.to_csv(TABLE_DIR / "gi_abs_version_index.csv", index=False, encoding="utf-8-sig")
same.to_csv(TABLE_DIR / "gi_abs_sameaf.csv", index=False, encoding="utf-8-sig")
full.to_csv(TABLE_DIR / "gi_abs_coefficients.csv", index=False, encoding="utf-8-sig")
scale.to_csv(TABLE_DIR / "gi_abs_zscore_industry_scale.csv", index=False, encoding="utf-8-sig")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
