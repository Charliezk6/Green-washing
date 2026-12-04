"""估计 GI 绝对差的两条主回归。

两条都使用同一套配对，都加入行业固定效应和年度固定效应。
标准误对证券代码_i 和证券代码_j 做双向聚类。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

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


def significance(p_value: float) -> str:
    return "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.10 else ""


def twoway_demean(values: np.ndarray, industry: np.ndarray, year: np.ndarray) -> np.ndarray:
    """去掉可加的行业效应和年度效应。年度的第一组作为基准。"""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    industry_codes, _ = pd.factorize(industry, sort=False)
    year_codes, _ = pd.factorize(year, sort=False)
    n_industry = int(industry_codes.max()) + 1
    n_year = int(year_codes.max()) + 1
    cell = industry_codes * n_year + year_codes
    n_cells = n_industry * n_year
    counts = np.bincount(cell, minlength=n_cells).astype(float).reshape(n_industry, n_year)
    sums = np.zeros((n_cells, values.shape[1]), dtype=float)
    np.add.at(sums, cell, values)
    sums = sums.reshape(n_industry, n_year, values.shape[1])

    width = n_industry + n_year - 1
    cross = np.zeros((width, width), dtype=float)
    product = np.zeros((width, values.shape[1]), dtype=float)
    diagonal = np.arange(n_industry)
    cross[diagonal, diagonal] = counts.sum(axis=1)
    product[:n_industry] = sums.sum(axis=1)
    for year_index in range(1, n_year):
        column = n_industry + year_index - 1
        cross[:n_industry, column] = counts[:, year_index]
        cross[column, :n_industry] = counts[:, year_index]
        cross[column, column] = counts[:, year_index].sum()
        product[column] = sums[:, year_index, :].sum(axis=0)
    coefficients = np.linalg.solve(cross, product)
    industry_effect = coefficients[:n_industry]
    year_effect = np.zeros((n_year, values.shape[1]), dtype=float)
    year_effect[1:] = coefficients[n_industry:]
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


def cluster_meat(scores: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, int]:
    n_groups = int(codes.max()) + 1
    summed = np.zeros((n_groups, scores.shape[1]), dtype=float)
    np.add.at(summed, codes, scores)
    count = int(summed.shape[0])
    return (summed.T @ summed) * (count / (count - 1)), count


def fit_ols(data: pd.DataFrame, regressors: list[str]) -> tuple[pd.DataFrame, list[str], int]:
    industry = data["ExpertiseIndustryCode"].to_numpy()
    year = data["时间"].to_numpy()
    stacked = np.column_stack([data["AbsGI"].to_numpy(dtype=float), data[regressors].to_numpy(dtype=float)])
    demeaned = twoway_demean(stacked, industry, year)
    outcome = demeaned[:, 0]
    design = demeaned[:, 1:]
    cross = design.T @ design
    coefficient = np.linalg.solve(cross, design.T @ outcome)
    residual = outcome - design @ coefficient
    scores = design * residual[:, None]
    meat_i, count_i = cluster_meat(scores, pd.factorize(data["证券代码_i"], sort=False)[0])
    meat_j, count_j = cluster_meat(scores, pd.factorize(data["证券代码_j"], sort=False)[0])
    row_count = int(scores.shape[0])
    meat_row = (scores.T @ scores) * (row_count / (row_count - 1))
    inverse = np.linalg.inv(cross)
    variance = inverse @ (meat_i + meat_j - meat_row) @ inverse
    variance_i = inverse @ meat_i @ inverse
    variance_j = inverse @ meat_j @ inverse
    fallbacks = []
    diagonal = np.diag(variance).copy()
    for index, name in enumerate(regressors):
        if not np.isfinite(diagonal[index]) or diagonal[index] <= 0:
            diagonal[index] = max(float(variance_i[index, index]), float(variance_j[index, index]))
            fallbacks.append(name)
            if not np.isfinite(diagonal[index]) or diagonal[index] <= 0:
                raise RuntimeError(f"{name} 的聚类方差不是有限正数")
    standard_error = np.sqrt(diagonal)
    t_value = coefficient / standard_error
    p_value = 2 * norm.sf(np.abs(t_value))
    result = pd.DataFrame({
        "变量": regressors,
        "系数": coefficient,
        "双向聚类标准误": standard_error,
        "t值": t_value,
        "p值": p_value,
        "星号": [significance(float(value)) for value in p_value],
    })
    return result, fallbacks


def sample_facts(data: pd.DataFrame) -> dict[str, int]:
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


def main() -> None:
    checks = json.loads(CHECK_PATH.read_text(encoding="utf-8"))
    if not checks.get("passed"):
        raise RuntimeError("数据核对没有通过，不运行回归")
    data = pd.read_parquet(SAMPLE_PATH)
    facts = sample_facts(data)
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
    for label, regressors in specifications:
        estimates, fallbacks = fit_ols(data, regressors)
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

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(same_rows).to_csv(TABLE_DIR / "gi_abs_sameaf_results.csv", index=False, encoding="utf-8-sig")
    pd.concat(full_rows, ignore_index=True).to_csv(TABLE_DIR / "gi_abs_full_coefficients.csv", index=False, encoding="utf-8-sig")
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))


if __name__ == "__main__":
    main()
