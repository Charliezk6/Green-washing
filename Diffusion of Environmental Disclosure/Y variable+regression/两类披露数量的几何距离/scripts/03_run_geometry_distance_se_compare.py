"""在现有几何距离点估计上重算四套标准误。

样本、因变量、解释变量和行业、年度固定效应都与 02 相同。
现有回归表不覆盖。新结果写入 *_se_compare 表。
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared"
sys.path.insert(0, str(SHARED))

from pair_panel_se import (  # noqa: E402
    COEF_TOLERANCE,
    FULL_REGRESSORS,
    PAIR_KEY,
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

GI_SAMPLE_PATH = ROOT.parents[0] / "GI绝对差回归" / "data" / "gi_abs_regression_sample.parquet"
OUTCOME_PATH = ROOT / "data" / "geometry_distance_pairs.parquet"
OLD_SAME_PATH = ROOT / "outputs" / "tables" / "regression" / "geometry_distance_sameaf.csv"
TABLE_DIR = ROOT / "outputs" / "tables" / "regression"
LOG_PATH = ROOT / "outputs" / "logs" / "geometry_distance_se_compare.txt"
NOTE_PATH = TABLE_DIR / "geometry_distance_se_compare_notes.txt"
OUTCOMES = ["DistZ", "DistZ_log"]
SE_TOLERANCE = 1e-8

control_columns = [name for name in FULL_REGRESSORS if name != "SameAF"]
gi = normalize_pairs(pd.read_parquet(
    GI_SAMPLE_PATH, columns=PAIR_KEY + ["SameAF", *control_columns],
))
outcomes = normalize_pairs(pd.read_parquet(OUTCOME_PATH, columns=PAIR_KEY + OUTCOMES))
if gi.duplicated(PAIR_KEY).any() or outcomes.duplicated(PAIR_KEY).any():
    raise AssertionError("配对键不唯一")
data = gi.merge(outcomes, on=PAIR_KEY, how="left", validate="one_to_one")
if data[OUTCOMES + FULL_REGRESSORS].isna().any().any():
    raise AssertionError("因变量或解释变量存在缺失")
facts = sample_facts(data)
assert_expected_facts(facts)
codes = prepare_fe_codes(data)

frames = []
log_lines = [
    f"样本量 {facts['样本量']}，同所配对 {facts['同所配对数']}，行业 {facts['行业数']}，年度 {facts['年度数']}",
    f"被吸收的行业与年度效应个数 {codes['n_absorbed']}",
]
for outcome_name in OUTCOMES:
    y = data[outcome_name].to_numpy(dtype=float)
    for label, regressors in SPECIFICATIONS:
        fit = estimate(y, regressors, data, codes)
        for se_type in SE_TYPES:
            frames.append(coefficient_frame(
                outcome_name, se_type, label, regressors,
                fit["beta"], fit["standard_errors"][se_type], facts,
            ))
        log_lines.append(
            f"{outcome_name} {label}：k={fit['k']}，自由度={fit['df']}，s^2={fit['s2']:.8f}"
        )

full = pd.concat(frames, ignore_index=True)
full["星号"] = blank_stars(full["星号"])
same_long = full.loc[full["变量"].eq("SameAF")].copy()
same_long = same_long.rename(columns={"系数": "SameAF系数"}).drop(columns=["变量"]).reset_index(drop=True)
same_wide = sameaf_wide_table(full)

old = pd.read_csv(OLD_SAME_PATH, encoding="utf-8-sig")
old_map = {"双向聚类": "现有双向聚类", "经典OLS": "经典OLS"}
for _, row in old.iterrows():
    se_type = old_map[row["标准误类型"]]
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
same_wide.to_csv(TABLE_DIR / "geometry_distance_sameaf_se_compare.csv", index=False, encoding="utf-8-sig")
same_long.to_csv(TABLE_DIR / "geometry_distance_sameaf_se_compare_long.csv", index=False, encoding="utf-8-sig")
full.to_csv(TABLE_DIR / "geometry_distance_coefficients_se_compare.csv", index=False, encoding="utf-8-sig")
write_notes(NOTE_PATH)
LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print("\n".join(log_lines))
