"""写出最终配对样本的面板诊断表。

三套回归共用这一套配对。这张表记录无序公司对数、每对出现年数、
跨年重复行占比，以及同时作为 i 和 j 出现的公司数。
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared"
sys.path.insert(0, str(SHARED))

from pair_panel_se import (  # noqa: E402
    EXPECTED,
    assert_expected_facts,
    normalize_pairs,
    pair_panel_diagnostics,
    sample_facts,
)

SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
TABLE_PATH = ROOT / "outputs" / "tables" / "sample" / "pair_panel_diagnostics.csv"
LOG_PATH = ROOT / "outputs" / "logs" / "pair_panel_diagnostics.txt"

data = normalize_pairs(pd.read_parquet(SAMPLE_PATH, columns=[
    "时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j", "SameAF",
]))
facts = sample_facts(data)
assert_expected_facts(facts)
if not data["证券代码_i"].lt(data["证券代码_j"]).all():
    raise AssertionError("存在证券代码不是 i < j 的配对")

diagnostics = pair_panel_diagnostics(data)
diagnostics["数值"] = [
    str(int(value)) if name != "来自跨年重复对的行占比" else f"{float(value):.16f}"
    for name, value in zip(diagnostics["项目"], diagnostics["数值"])
]
expected = {
    "配对–年度行数": 1467029,
    "无序公司对数": 526801,
    "只出现 1 年的公司对": 96610,
    "出现 2 年的公司对": 105757,
    "出现 3 年的公司对": 138831,
    "出现 4 年的公司对": 185603,
    "跨年重复的公司对": 430191,
    "公司数": 4604,
    "同时作为 i 和 j 出现的公司数": 4506,
}
lookup = diagnostics.set_index("项目")["数值"]
for name, value in expected.items():
    if int(float(lookup.loc[name])) != value:
        raise AssertionError(f"{name} 是 {lookup.loc[name]}，应为 {value}")
share = float(lookup.loc["来自跨年重复对的行占比"])
if abs(share - 0.9341458144317529) > 1e-12:
    raise AssertionError(f"跨年重复行占比是 {share}")

TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
diagnostics.to_csv(TABLE_PATH, index=False, encoding="utf-8-sig")
lines = [f"{row.项目} {row.数值}" for row in diagnostics.itertuples(index=False)]
LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"样本量核对 {EXPECTED['样本量']}")
