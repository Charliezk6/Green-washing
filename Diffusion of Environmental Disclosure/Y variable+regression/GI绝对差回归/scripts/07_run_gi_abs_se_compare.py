"""在现有 GI 点估计上重算四套标准误，并与 StatsPAI 核对 dyadic 结果。

样本、因变量、解释变量和行业、年度固定效应都与 02、05 相同。
现有 V0–V3 表不覆盖。新结果写入 *_se_compare 表。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statspai as sp

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared"
sys.path.insert(0, str(SHARED))

from pair_panel_se import (  # noqa: E402
    COEF_TOLERANCE,
    FULL_REGRESSORS,
    SE_TYPES,
    SPECIFICATIONS,
    assert_expected_facts,
    blank_stars,
    coefficient_frame,
    estimate,
    normalize_pairs,
    prepare_fe_codes,
    sameaf_wide_table,
    sample_facts,
    write_notes,
)

SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
CHECK_PATH = ROOT / "outputs" / "logs" / "gi_abs_data_checks.json"
OLD_SAME_PATH = ROOT / "outputs" / "tables" / "regression" / "gi_abs_sameaf.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "regression"
LOG_PATH = ROOT / "outputs" / "logs" / "gi_abs_se_compare.txt"
NOTE_PATH = TABLE_DIR / "gi_abs_se_compare_notes.txt"
SE_TOLERANCE = 1e-8

checks = json.loads(CHECK_PATH.read_text(encoding="utf-8"))
if not checks.get("passed"):
    raise RuntimeError("数据核对没有通过，不运行回归")

columns = ["AbsGI", "ExpertiseIndustryCode", "时间", "证券代码_i", "证券代码_j", *FULL_REGRESSORS]
data = normalize_pairs(pd.read_parquet(SAMPLE_PATH, columns=columns))
facts = sample_facts(data)
assert_expected_facts(facts)
codes = prepare_fe_codes(data)

scale = (
    data.groupby("ExpertiseIndustryCode", sort=True)["AbsGI"]
    .agg(配对数="size", AbsGI均值="mean", AbsGI标准差="std")
    .reset_index()
)
center = data["ExpertiseIndustryCode"].map(scale.set_index("ExpertiseIndustryCode")["AbsGI均值"])
spread = data["ExpertiseIndustryCode"].map(scale.set_index("ExpertiseIndustryCode")["AbsGI标准差"])
outcomes = {
    "AbsGI": data["AbsGI"].to_numpy(dtype=float),
    "AbsGI_z": ((data["AbsGI"] - center) / spread).to_numpy(dtype=float),
}

frames = []
log_lines = [
    f"样本量 {facts['样本量']}，同所配对 {facts['同所配对数']}，行业 {facts['行业数']}，年度 {facts['年度数']}",
    f"被吸收的行业与年度效应个数 {codes['n_absorbed']}",
    f"无序公司对 {codes['n_pairs']}，节点公司 {codes['n_nodes']}",
]
fitted = {}
for outcome_name, y in outcomes.items():
    for label, regressors in SPECIFICATIONS:
        fit = estimate(y, regressors, data, codes)
        fitted[(outcome_name, label)] = fit
        for se_type in SE_TYPES:
            frames.append(coefficient_frame(
                outcome_name, se_type, label, regressors,
                fit["beta"], fit["standard_errors"][se_type], facts,
            ))
        current_fb = fit["fallbacks"]["现有双向聚类"]
        panel_fb = fit["fallbacks"]["面板修正双向聚类"]
        log_lines.append(
            f"{outcome_name} {label}：k={fit['k']}，自由度={fit['df']}，"
            f"现有双向聚类回退 {('无' if not current_fb else '、'.join(current_fb))}，"
            f"面板修正回退 {('无' if not panel_fb else '、'.join(panel_fb))}"
        )

full = pd.concat(frames, ignore_index=True)
full["星号"] = blank_stars(full["星号"])
same_long = full.loc[full["变量"].eq("SameAF")].copy()
same_long = same_long.rename(columns={"系数": "SameAF系数"}).drop(columns=["变量"]).reset_index(drop=True)
same_wide = sameaf_wide_table(full)

old = pd.read_csv(OLD_SAME_PATH, encoding="utf-8-sig")
old_map = {
    ("AbsGI", "双向聚类"): "现有双向聚类",
    ("AbsGI", "经典OLS"): "经典OLS",
    ("AbsGI_z", "双向聚类"): "现有双向聚类",
    ("AbsGI_z", "经典OLS"): "经典OLS",
}
for _, row in old.iterrows():
    se_type = old_map[(row["因变量"], row["标准误类型"])]
    matched = same_long.loc[
        same_long["因变量"].eq(row["因变量"])
        & same_long["规格"].eq(row["规格"])
        & same_long["标准误类型"].eq(se_type)
    ]
    if len(matched) != 1:
        raise AssertionError(f"旧表 {row['因变量']} {row['规格']} {row['标准误类型']} 没有对齐")
    coef_gap = abs(float(matched["SameAF系数"].iloc[0]) - float(row["SameAF系数"]))
    se_gap = abs(float(matched["标准误"].iloc[0]) - float(row["标准误"]))
    if coef_gap >= COEF_TOLERANCE or se_gap >= SE_TOLERANCE:
        raise AssertionError(
            f"{row['因变量']} {row['规格']} {se_type} 与旧表不一致："
            f"系数差 {coef_gap}，标准误差 {se_gap}"
        )

# StatsPAI 核对：去均值后的 AbsGI 对 SameAF，不另加截距。
fit = fitted[("AbsGI", "只有自变量")]
check_frame = pd.DataFrame({
    "y": fit["outcome"],
    "SameAF": fit["design"][:, 0],
    "证券代码_i": data["证券代码_i"].to_numpy(),
    "证券代码_j": data["证券代码_j"].to_numpy(),
})
sp_result = sp.dyadic_regression(
    check_frame, y="y", covariates=["SameAF"],
    i="证券代码_i", j="证券代码_j", intercept=False,
)
sp_row = sp_result.coefficients.loc[sp_result.coefficients["variable"].eq("SameAF")].iloc[0]
coef_gap = abs(float(sp_row["coef"]) - float(fit["beta"][0]))
se_gap = abs(float(sp_row["se_dyadic"]) - float(fit["standard_errors"]["dyadic"][0]))
if coef_gap >= 1e-8 or se_gap >= 1e-8:
    raise AssertionError(f"StatsPAI dyadic 核对失败：系数差 {coef_gap}，标准误差 {se_gap}")
log_lines.append(
    f"StatsPAI 核对 AbsGI 只有自变量：系数差 {coef_gap:.3e}，dyadic 标准误差 {se_gap:.3e}"
)

# 全部控制变量再用同一套残差核对一次 dyadic 标准误。
fit_full = fitted[("AbsGI", "全部控制变量")]
check_full = pd.DataFrame(fit_full["design"], columns=FULL_REGRESSORS)
check_full.insert(0, "y", fit_full["outcome"])
check_full["证券代码_i"] = data["证券代码_i"].to_numpy()
check_full["证券代码_j"] = data["证券代码_j"].to_numpy()
sp_full = sp.dyadic_regression(
    check_full, y="y", covariates=FULL_REGRESSORS,
    i="证券代码_i", j="证券代码_j", intercept=False,
)
sp_full_row = sp_full.coefficients.loc[sp_full.coefficients["variable"].eq("SameAF")].iloc[0]
coef_gap_full = abs(float(sp_full_row["coef"]) - float(fit_full["beta"][0]))
se_gap_full = abs(float(sp_full_row["se_dyadic"]) - float(fit_full["standard_errors"]["dyadic"][0]))
if coef_gap_full >= 1e-8 or se_gap_full >= 1e-8:
    raise AssertionError(
        f"StatsPAI 全部控制变量核对失败：系数差 {coef_gap_full}，标准误差 {se_gap_full}"
    )
log_lines.append(
    f"StatsPAI 核对 AbsGI 全部控制变量：系数差 {coef_gap_full:.3e}，dyadic 标准误差 {se_gap_full:.3e}"
)

# 面板修正双向聚类与 StatsPAI multiway 的有限样本修正不同，只记录差异，不要求相等。
meat_gap = []
for label, regressors in SPECIFICATIONS:
    fit_now = fitted[("AbsGI", label)]
    vcov = sp.multiway_cluster_vcov(
        fit_now["design"], fit_now["residual"],
        [data["证券代码_i"].to_numpy(), data["证券代码_j"].to_numpy()],
        df_adjust=False,
    )
    sp_se = float(np.sqrt(max(vcov[0, 0], 0.0)))
    our_se = float(fit_now["standard_errors"]["面板修正双向聚类"][0])
    meat_gap.append(abs(sp_se - our_se))
    log_lines.append(
        f"AbsGI {label} 面板修正双向聚类 SameAF 标准误 {our_se:.6f}，"
        f"StatsPAI multiway 无修正 {sp_se:.6f}"
    )

for row in same_wide.itertuples(index=False):
    log_lines.append(
        f"{row.因变量} {row.规格} SameAF 系数 {row.SameAF系数:.6f}，"
        f"经典OLS {row.标准误_经典OLS:.6f}，"
        f"现有双向聚类 {row.标准误_现有双向聚类:.6f}，"
        f"面板修正双向聚类 {row.标准误_面板修正双向聚类:.6f}，"
        f"dyadic {row.标准误_dyadic:.6f}，"
        f"p_dyadic {row.p_dyadic:.4f} {row.星号_dyadic}"
    )
log_lines.append("核对通过")

TABLE_DIR.mkdir(parents=True, exist_ok=True)
same_wide.to_csv(TABLE_DIR / "gi_abs_sameaf_se_compare.csv", index=False, encoding="utf-8-sig")
same_long.to_csv(TABLE_DIR / "gi_abs_sameaf_se_compare_long.csv", index=False, encoding="utf-8-sig")
full.to_csv(TABLE_DIR / "gi_abs_coefficients_se_compare.csv", index=False, encoding="utf-8-sig")
write_notes(NOTE_PATH)
LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
