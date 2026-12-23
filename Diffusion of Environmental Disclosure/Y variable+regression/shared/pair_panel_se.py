"""配对–年度面板回归的固定效应吸收和四套标准误。

点估计沿用现有行业、年度去均值后的 OLS。标准误包括：
经典 OLS、现有双向聚类、面板修正双向聚类、dyadic 聚类。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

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
for _name in CONTROLS:
    FULL_REGRESSORS.extend([f"{_name}_min", f"{_name}_abs"])
FULL_REGRESSORS.extend(CHANNELS)
SPECIFICATIONS = [("只有自变量", ["SameAF"]), ("全部控制变量", FULL_REGRESSORS)]
SE_TYPES = ["经典OLS", "现有双向聚类", "面板修正双向聚类", "dyadic"]
PAIR_KEY = ["时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j"]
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
SE_NOTE = (
    "样本为 1,467,029 个配对–年度，吸收行业和年度固定效应。"
    "四套标准误共用同一组系数。"
    "现有双向聚类按证券代码_i、证券代码_j 计算，交集项是 S_row。"
    "面板修正双向聚类仍按这两列聚类，交集项改为同一公司对跨年加总后的 S_pair。"
    "dyadic 标准误把同一公司代码视为同一节点，允许共享一家公司的配对相关，"
    "并把同一无序对的各年收成一组。"
    "主推断用 dyadic。"
)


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
    return pd.Series(
        ["" if pd.isna(value) else str(value) for value in series],
        index=series.index,
        dtype="object",
    )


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


def sample_facts(data):
    firms = pd.unique(np.concatenate([data["证券代码_i"].to_numpy(), data["证券代码_j"].to_numpy()]))
    firm_years = set(zip(data["证券代码_i"], data["时间"])) | set(zip(data["证券代码_j"], data["时间"]))
    return {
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


def assert_expected_facts(facts):
    for name, value in EXPECTED.items():
        if facts[name] != value:
            raise AssertionError(f"{name} 是 {facts[name]}，应为 {value}")


def pair_panel_diagnostics(data):
    pair_years = data.groupby(["证券代码_i", "证券代码_j"], sort=False).size()
    year_counts = pair_years.value_counts().sort_index()
    firms_i = set(data["证券代码_i"])
    firms_j = set(data["证券代码_j"])
    repeated_pairs = int((pair_years > 1).sum())
    repeated_rows = int(pair_years[pair_years > 1].sum())
    rows = [
        ("配对–年度行数", int(len(data))),
        ("无序公司对数", int(pair_years.shape[0])),
        ("只出现 1 年的公司对", int(year_counts.get(1, 0))),
        ("出现 2 年的公司对", int(year_counts.get(2, 0))),
        ("出现 3 年的公司对", int(year_counts.get(3, 0))),
        ("出现 4 年的公司对", int(year_counts.get(4, 0))),
        ("跨年重复的公司对", repeated_pairs),
        ("来自跨年重复对的行占比", float(repeated_rows / len(data))),
        ("公司数", int(len(firms_i | firms_j))),
        ("同时作为 i 和 j 出现的公司数", int(len(firms_i & firms_j))),
    ]
    unexpected = [year for year in year_counts.index if int(year) not in {1, 2, 3, 4}]
    if unexpected:
        raise AssertionError(f"出现了计划外的公司对年数：{unexpected}")
    return pd.DataFrame(rows, columns=["项目", "数值"])


def prepare_fe_codes(data):
    industry_codes = np.asarray(pd.factorize(data["ExpertiseIndustryCode"], sort=False)[0])
    year_codes = np.asarray(pd.factorize(data["时间"], sort=False)[0])
    n_industry = int(industry_codes.max()) + 1
    n_year = int(year_codes.max()) + 1
    n_absorbed = n_industry + n_year - 1
    if n_absorbed != 50:
        raise AssertionError(f"被吸收的固定效应个数是 {n_absorbed}，应为 50")
    codes_i = np.asarray(pd.factorize(data["证券代码_i"], sort=False)[0])
    codes_j = np.asarray(pd.factorize(data["证券代码_j"], sort=False)[0])
    pair_key = data["证券代码_i"].astype(str) + "_" + data["证券代码_j"].astype(str)
    pair_codes = np.asarray(pd.factorize(pair_key, sort=False)[0])
    node_codes, nodes = pd.factorize(
        pd.concat([data["证券代码_i"], data["证券代码_j"]], ignore_index=True)
    )
    node_i = np.asarray(node_codes[: len(data)])
    node_j = np.asarray(node_codes[len(data) :])
    return {
        "industry_codes": industry_codes,
        "year_codes": year_codes,
        "n_industry": n_industry,
        "n_year": n_year,
        "n_absorbed": n_absorbed,
        "codes_i": codes_i,
        "codes_j": codes_j,
        "pair_codes": pair_codes,
        "node_i": node_i,
        "node_j": node_j,
        "n_nodes": int(len(nodes)),
        "n_pairs": int(pair_codes.max()) + 1,
    }


def absorb_industry_year(values, codes):
    values = np.asarray(values, dtype=float)
    industry_codes = codes["industry_codes"]
    year_codes = codes["year_codes"]
    n_industry = codes["n_industry"]
    n_year = codes["n_year"]
    n_absorbed = codes["n_absorbed"]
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


def _cluster_meat(scores, codes, n_groups):
    summed = np.zeros((n_groups, scores.shape[1]), dtype=float)
    np.add.at(summed, codes, scores)
    return (summed.T @ summed) * (n_groups / (n_groups - 1)), summed


def _safe_se(variance, variance_i, variance_j, regressors):
    fallbacks = []
    se_diagonal = np.diag(variance).copy()
    for index, name in enumerate(regressors):
        if not np.isfinite(se_diagonal[index]) or se_diagonal[index] <= 0:
            se_diagonal[index] = max(float(variance_i[index, index]), float(variance_j[index, index]))
            fallbacks.append(name)
            if not np.isfinite(se_diagonal[index]) or se_diagonal[index] <= 0:
                raise RuntimeError(f"{name} 的聚类方差不是有限正数")
    return np.sqrt(se_diagonal), fallbacks


def twoway_standard_error(design, residual, regressors, codes, intersection):
    scores = design * residual[:, None]
    n_groups_i = int(codes["codes_i"].max()) + 1
    meat_i, _ = _cluster_meat(scores, codes["codes_i"], n_groups_i)
    n_groups_j = int(codes["codes_j"].max()) + 1
    meat_j, _ = _cluster_meat(scores, codes["codes_j"], n_groups_j)
    if intersection == "row":
        n_rows = int(scores.shape[0])
        meat_cross = (scores.T @ scores) * (n_rows / (n_rows - 1))
    elif intersection == "pair":
        meat_cross, _ = _cluster_meat(scores, codes["pair_codes"], codes["n_pairs"])
    else:
        raise ValueError(f"未知的交集口径：{intersection}")
    xtx_inv = np.linalg.inv(design.T @ design)
    variance = xtx_inv @ (meat_i + meat_j - meat_cross) @ xtx_inv
    variance_i = xtx_inv @ meat_i @ xtx_inv
    variance_j = xtx_inv @ meat_j @ xtx_inv
    standard_error, fallbacks = _safe_se(variance, variance_i, variance_j, regressors)
    return standard_error, fallbacks


def dyadic_standard_error(design, residual, codes):
    scores = design * residual[:, None]
    node_sum = np.zeros((codes["n_nodes"], scores.shape[1]), dtype=float)
    np.add.at(node_sum, codes["node_i"], scores)
    np.add.at(node_sum, codes["node_j"], scores)
    pair_sum = np.zeros((codes["n_pairs"], scores.shape[1]), dtype=float)
    np.add.at(pair_sum, codes["pair_codes"], scores)
    meat = node_sum.T @ node_sum - pair_sum.T @ pair_sum
    xtx_inv = np.linalg.inv(design.T @ design)
    variance = xtx_inv @ meat @ xtx_inv
    diagonal = np.diag(variance).copy()
    if np.any(~np.isfinite(diagonal)):
        raise RuntimeError("dyadic 方差对角元不是有限数")
    if np.any(diagonal < 0):
        diagonal = np.clip(diagonal, 0, None)
    if np.any(diagonal <= 0):
        raise RuntimeError("dyadic 方差对角元不是有限正数")
    return np.sqrt(diagonal)


def estimate(y, regressors, data, codes):
    design_input = data.loc[:, regressors].to_numpy(dtype=float)
    demeaned = absorb_industry_year(np.column_stack([np.asarray(y, dtype=float), design_input]), codes)
    outcome = demeaned[:, 0]
    design = demeaned[:, 1:]
    xtx = design.T @ design
    beta = np.linalg.solve(xtx, design.T @ outcome)
    residual = outcome - design @ beta
    n_rows = int(outcome.shape[0])
    k = int(design.shape[1])
    df = n_rows - k - codes["n_absorbed"]
    if df <= 0:
        raise RuntimeError(f"自由度是 {df}")
    ssr = float(residual @ residual)
    s2 = ssr / df
    xtx_inv_diagonal = np.diag(np.linalg.inv(xtx))
    if np.any(~np.isfinite(xtx_inv_diagonal)) or np.any(xtx_inv_diagonal <= 0):
        raise RuntimeError("经典 OLS 的 (X'X) 逆对角元不是有限正数")
    current_se, current_fallback = twoway_standard_error(
        design, residual, regressors, codes, "row"
    )
    panel_se, panel_fallback = twoway_standard_error(
        design, residual, regressors, codes, "pair"
    )
    dyadic_se = dyadic_standard_error(design, residual, codes)
    return {
        "beta": beta,
        "df": df,
        "s2": s2,
        "k": k,
        "design": design,
        "residual": residual,
        "outcome": outcome,
        "standard_errors": {
            "经典OLS": np.sqrt(s2 * xtx_inv_diagonal),
            "现有双向聚类": current_se,
            "面板修正双向聚类": panel_se,
            "dyadic": dyadic_se,
        },
        "fallbacks": {
            "现有双向聚类": current_fallback,
            "面板修正双向聚类": panel_fallback,
        },
    }


def coefficient_frame(outcome_name, se_type, label, regressors, beta, standard_error, facts):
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


def sameaf_wide_table(full):
    same = full.loc[full["变量"].eq("SameAF")].copy()
    rows = []
    for (outcome, spec), group in same.groupby(["因变量", "规格"], sort=False):
        row = {
            "因变量": outcome,
            "规格": spec,
            "SameAF系数": float(group["系数"].iloc[0]),
        }
        coefs = group["系数"].to_numpy(dtype=float)
        if float(np.max(np.abs(coefs - coefs[0]))) >= COEF_TOLERANCE:
            raise AssertionError(f"{outcome} {spec} 的四套标准误系数不一致")
        for se_type in SE_TYPES:
            piece = group.loc[group["标准误类型"].eq(se_type)]
            if len(piece) != 1:
                raise AssertionError(f"{outcome} {spec} 缺少 {se_type}")
            row[f"标准误_{se_type}"] = float(piece["标准误"].iloc[0])
            row[f"t_{se_type}"] = float(piece["t值"].iloc[0])
            row[f"p_{se_type}"] = float(piece["p值"].iloc[0])
            row[f"星号_{se_type}"] = piece["星号"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def write_notes(path):
    Path(path).write_text(SE_NOTE + "\n", encoding="utf-8")
