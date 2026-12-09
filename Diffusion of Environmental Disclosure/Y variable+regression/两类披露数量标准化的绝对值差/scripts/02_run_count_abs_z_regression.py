"""估计四条披露条数标准化绝对差对 SameAF 的回归。

样本、行业与年度固定效应、控制变量和标准误都与 GI 绝对差回归相同。
因变量已经是公司–年度条数的行业内 z-score 之绝对差，这里不再对配对绝对差做第二次 z-score。

每条因变量有两条规格：只有 SameAF，以及 SameAF 加上 28 个控制项和 8 个扩散通道。
每种点估计同时报告双向聚类和经典 OLS 标准误，两套系数必须相同。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

# %%
# 0. 路径、控制变量和预期样本量
ROOT = Path(__file__).resolve().parents[1]
GI_SAMPLE_PATH = ROOT.parents[0] / "GI绝对差回归" / "data" / "gi_abs_regression_sample.parquet"
OUTCOME_PATH = ROOT / "data" / "count_abs_z_pairs.parquet"
TABLE_DIR = ROOT / "outputs" / "tables" / "regression"
LOG_PATH = ROOT / "outputs" / "logs" / "count_abs_z_regression.txt"

CONTROLS = [
    "Size", "Lev", "ROA", "CFO", "Growth", "FirmAge",
    "SOE", "Dual", "BoardSize", "IndependentDirectorRatio",
    "Big4", "LnAuditFee", "AuditorTenure", "IsChangeFirm",
]
CHANNELS = [
    "SameProvince", "SameCity", "SameOfficeZip4", "SameGroup",
    "SameBlockholder", "BoardInterlock", "BothInquired", "SupplyChainLink",
]
PAIR_KEY = ["时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j"]
OUTCOMES = ["AbsZ_X", "AbsZ_Y", "AbsZ_logX", "AbsZ_logY"]
OUTCOME_NOTES = {
    "AbsZ_X": "原始实质性披露条数的行业内 z-score 之绝对差",
    "AbsZ_Y": "原始象征性披露条数的行业内 z-score 之绝对差",
    "AbsZ_logX": "log(1+实质性披露条数) 的行业内 z-score 之绝对差",
    "AbsZ_logY": "log(1+象征性披露条数) 的行业内 z-score 之绝对差",
}
FULL_REGRESSORS = ["SameAF"]
for name in CONTROLS:
    FULL_REGRESSORS.extend([f"{name}_min", f"{name}_abs"])
FULL_REGRESSORS.extend(CHANNELS)
SPECIFICATIONS = [("只有自变量", ["SameAF"]), ("全部控制变量", FULL_REGRESSORS)]
SE_TYPES = ["双向聚类", "经典OLS"]
FACT_COLUMNS = [
    "样本量", "同所配对数", "行业数", "年度数", "行业年度格子数",
    "聚类单位数_i", "聚类单位数_j", "公司数", "进入配对的公司年度数",
]
EXPECTED = {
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
COEF_TOLERANCE = 1e-8

# %%
# 1. 把四条因变量合并到 GI 绝对差的最终配对上
def normalize_pairs(frame):
    frame = frame.copy()
    frame["时间"] = pd.to_numeric(frame["时间"], errors="raise").astype(int)
    frame["ExpertiseIndustryCode"] = frame["ExpertiseIndustryCode"].astype(str).str.strip()
    for column in ("证券代码_i", "证券代码_j"):
        frame[column] = (
            frame[column].fillna("").astype(str).str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(6)
        )
    return frame


control_columns = [f"{name}_{suffix}" for name in CONTROLS for suffix in ("min", "abs")]
gi = normalize_pairs(pd.read_parquet(GI_SAMPLE_PATH, columns=PAIR_KEY + ["SameAF", *control_columns, *CHANNELS]))
outcomes = normalize_pairs(pd.read_parquet(OUTCOME_PATH, columns=PAIR_KEY + OUTCOMES))
if gi.duplicated(PAIR_KEY).any() or outcomes.duplicated(PAIR_KEY).any():
    raise AssertionError("配对键不唯一")

data = gi.merge(outcomes, on=PAIR_KEY, how="left", validate="one_to_one")
if len(data) != EXPECTED["样本量"]:
    raise AssertionError(f"合并后配对数是 {len(data)}，应为 {EXPECTED['样本量']}")
if data[OUTCOMES + FULL_REGRESSORS].isna().any().any():
    raise AssertionError("因变量或解释变量存在缺失")
data["SameAF"] = pd.to_numeric(data["SameAF"], errors="raise").astype(int)
if not data["SameAF"].isin([0, 1]).all():
    raise AssertionError("SameAF 不是 0/1")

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
for name, value in EXPECTED.items():
    if facts[name] != value:
        raise AssertionError(f"{name} 是 {facts[name]}，应为 {value}")

industry_codes = np.asarray(pd.factorize(data["ExpertiseIndustryCode"], sort=False)[0])
year_codes = np.asarray(pd.factorize(data["时间"], sort=False)[0])
n_industry = int(industry_codes.max()) + 1
n_year = int(year_codes.max()) + 1
n_absorbed = n_industry + n_year - 1
if n_absorbed != 50:
    raise AssertionError(f"被吸收的固定效应个数是 {n_absorbed}，应为 50")
codes_i = np.asarray(pd.factorize(data["证券代码_i"], sort=False)[0])
codes_j = np.asarray(pd.factorize(data["证券代码_j"], sort=False)[0])

# %%
# 2. 与 GI 回归相同的行业、年度去均值，以及两种标准误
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


def absorb_industry_year(values):
    """用可加的行业、年度效应把每一列变成残差。最先出现的年度作为基准。"""
    values = np.asarray(values, dtype=float)
    cell = industry_codes * n_year + year_codes
    n_cells = n_industry * n_year
    counts = np.bincount(cell, minlength=n_cells).astype(float).reshape(n_industry, n_year)
    sums = np.zeros((n_cells, values.shape[1]), dtype=float)
    np.add.at(sums, cell, values)
    sums = sums.reshape(n_industry, n_year, values.shape[1])

    fe_cross = np.zeros((n_absorbed, n_absorbed), dtype=float)
    fe_product = np.zeros((n_absorbed, values.shape[1]), dtype=float)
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
    """Cameron–Gelbach–Miller 双向聚类。对角元不是有限正数时改用较大的单边聚类方差。"""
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


def estimate(y, regressors):
    design_input = data.loc[:, regressors].to_numpy(dtype=float)
    demeaned = absorb_industry_year(np.column_stack([np.asarray(y, dtype=float), design_input]))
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
    clustered, fallbacks = twoway_standard_error(design, residual, regressors)
    return {
        "beta": beta,
        "df": df,
        "s2": s2,
        "k": k,
        "standard_errors": {
            "双向聚类": clustered,
            "经典OLS": np.sqrt(s2 * xtx_inv_diagonal),
        },
        "fallbacks": fallbacks,
    }


def coefficient_frame(outcome_name, se_type, label, regressors, beta, standard_error):
    if np.any(~np.isfinite(standard_error)) or np.any(standard_error <= 0):
        raise RuntimeError(f"{outcome_name} {label} {se_type} 的标准误不是有限正数")
    t_value = beta / standard_error
    p_value = 2 * norm.sf(np.abs(t_value))
    frame = pd.DataFrame({
        "因变量": outcome_name,
        "标准误类型": se_type,
        "规格": label,
        "变量": regressors,
        "系数": beta,
        "标准误": standard_error,
        "t值": t_value,
        "p值": p_value,
        "星号": stars_for(p_value),
    })
    for fact_name, value in facts.items():
        frame[fact_name] = value
    return frame


# %%
# 3. 四条因变量各拟合两条规格。两种标准误共用同一次点估计
log_lines = [
    f"样本量 {facts['样本量']}，同所配对 {facts['同所配对数']}，行业 {facts['行业数']}，年度 {facts['年度数']}",
    f"被吸收的行业与年度效应个数 {n_absorbed}",
]
for outcome_name in OUTCOMES:
    series = data[outcome_name]
    quantiles = series.quantile([0, 0.25, 0.5, 0.75, 1])
    log_lines.append(f"{outcome_name} 均值 {series.mean():.6f}，标准差 {series.std():.6f}")
    log_lines.append(
        f"{outcome_name} 分位数 "
        + "，".join(f"{label:g} {quantiles.loc[label]:.6f}" for label in quantiles.index)
    )

fitted = {}
frames = []
for outcome_name in OUTCOMES:
    y = data[outcome_name].to_numpy(dtype=float)
    for label, regressors in SPECIFICATIONS:
        fit = estimate(y, regressors)
        fitted[(outcome_name, label)] = fit
        for se_type in SE_TYPES:
            frames.append(coefficient_frame(
                outcome_name, se_type, label, regressors,
                fit["beta"], fit["standard_errors"][se_type],
            ))
        fallback_text = "无回退" if not fit["fallbacks"] else "、".join(fit["fallbacks"]) + " 改用较大的单边聚类方差"
        log_lines.append(
            f"{outcome_name} {label}：k={fit['k']}，自由度={fit['df']}，s^2={fit['s2']:.8f}，双向聚类{fallback_text}"
        )

full = pd.concat(frames, ignore_index=True)
full["星号"] = pd.Series(
    ["" if pd.isna(value) else str(value) for value in full["星号"]],
    index=full.index,
    dtype="object",
)

# %%
# 4. 同一因变量、同一规格下，两种标准误的系数必须相同
outcome_order = {name: index for index, name in enumerate(OUTCOMES)}
se_order = {name: index for index, name in enumerate(SE_TYPES)}
spec_order = {label: index for index, (label, _) in enumerate(SPECIFICATIONS)}
full["_因变量"] = full["因变量"].map(outcome_order)
full["_规格"] = full["规格"].map(spec_order)
full["_标准误"] = full["标准误类型"].map(se_order)
full = full.sort_values(["_因变量", "_规格", "_标准误"], kind="mergesort").drop(
    columns=["_因变量", "_规格", "_标准误"]
).reset_index(drop=True)

clustered = full.loc[full["标准误类型"].eq("双向聚类"), ["因变量", "规格", "变量", "系数"]]
classical = full.loc[full["标准误类型"].eq("经典OLS"), ["因变量", "规格", "变量", "系数"]]
compared = clustered.merge(classical, on=["因变量", "规格", "变量"], suffixes=("_聚类", "_OLS"))
if len(compared) != len(clustered) or len(compared) != len(classical):
    raise AssertionError("两种标准误的系数行没有对齐")
coef_gap = float((compared["系数_聚类"] - compared["系数_OLS"]).abs().max())
if coef_gap >= COEF_TOLERANCE:
    raise AssertionError(f"两种标准误的系数最大绝对差是 {coef_gap}")

expected_same_rows = len(OUTCOMES) * len(SPECIFICATIONS) * len(SE_TYPES)
expected_full_rows = len(OUTCOMES) * len(SE_TYPES) * (1 + len(FULL_REGRESSORS))
same = full.loc[full["变量"].eq("SameAF")].copy()
same = same.rename(columns={"系数": "SameAF系数"}).drop(columns=["变量"]).reset_index(drop=True)
if len(same) != expected_same_rows:
    raise AssertionError(f"SameAF 表有 {len(same)} 行，应为 {expected_same_rows}")
if len(full) != expected_full_rows:
    raise AssertionError(f"完整系数表有 {len(full)} 行，应为 {expected_full_rows}")

same_gap = (
    same.loc[same["标准误类型"].eq("双向聚类"), ["因变量", "规格", "标准误"]]
    .merge(
        same.loc[same["标准误类型"].eq("经典OLS"), ["因变量", "规格", "标准误"]],
        on=["因变量", "规格"],
        suffixes=("_聚类", "_OLS"),
    )
)
se_gap = float((same_gap["标准误_聚类"] - same_gap["标准误_OLS"]).abs().min())
if se_gap == 0:
    raise AssertionError("有规格的两种 SameAF 标准误完全相同")

log_lines.append(f"两种标准误的系数最大绝对差 {coef_gap:.3e}")
log_lines.append(f"SameAF 两种标准误的最小绝对差 {se_gap:.3e}")
for row in same.itertuples(index=False):
    log_lines.append(
        f"{row.因变量} {row.规格} {row.标准误类型} SameAF 系数 {row.SameAF系数:.6f}，"
        f"标准误 {row.标准误:.6f}，t {row.t值:.3f}，p {row.p值:.4f} {row.星号}"
    )
log_lines.append("核对通过")

index = pd.DataFrame([
    {
        "因变量": outcome_name,
        "说明": OUTCOME_NOTES[outcome_name],
        "点估计": "双向聚类与经典OLS共用",
    }
    for outcome_name in OUTCOMES
])

# %%
# 5. 写出 SameAF、全部系数、版本索引和运行记录
TABLE_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
same.to_csv(TABLE_DIR / "count_abs_z_sameaf.csv", index=False, encoding="utf-8-sig")
full.to_csv(TABLE_DIR / "count_abs_z_coefficients.csv", index=False, encoding="utf-8-sig")
index.to_csv(TABLE_DIR / "count_abs_z_version_index.csv", index=False, encoding="utf-8-sig")
LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
