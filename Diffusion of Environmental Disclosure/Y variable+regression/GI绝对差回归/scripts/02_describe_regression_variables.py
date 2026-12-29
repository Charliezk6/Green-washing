"""对进入 GI 绝对差主回归的变量做描述性统计。

统计口径是回归样本里的 1,467,029 对。变量顺序与第二条回归一致：
因变量 AbsGI，自变量 SameAF，14 个控制变量的最小值和绝对差，8 个扩散通道。
"""

from pathlib import Path

import pandas as pd

# %%
# 0. 路径和进入回归的变量
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
TABLE_PATH = ROOT / "outputs" / "tables" / "sample" / "gi_abs_descriptive_statistics.csv"
EXPECTED_PAIRS = 1_467_029

CONTROLS = [
    "Size", "Lev", "ROA", "CFO", "Growth", "FirmAge",
    "SOE", "Dual", "BoardSize", "IndependentDirectorRatio",
    "Big4", "LnAuditFee", "AuditorTenure", "IsChangeFirm",
]
CHANNELS = [
    "SameProvince", "SameCity", "SameOfficeZip4", "SameGroup",
    "SameBlockholder", "BoardInterlock", "BothInquired", "SupplyChainLink",
]
BINARY_CONTROLS = {"SOE", "Dual", "Big4", "IsChangeFirm"}
LABELS = {
    "AbsGI": "GI绝对差",
    "SameAF": "同所",
    "Size": "公司规模",
    "Lev": "资产负债率",
    "ROA": "总资产收益率",
    "CFO": "经营现金流",
    "Growth": "营业收入增长率",
    "FirmAge": "上市年限",
    "SOE": "产权性质",
    "Dual": "两职合一",
    "BoardSize": "董事会规模",
    "IndependentDirectorRatio": "独立董事比例",
    "Big4": "国际四大",
    "LnAuditFee": "审计收费",
    "AuditorTenure": "审计任期",
    "IsChangeFirm": "事务所变更",
    "SameProvince": "注册地同省",
    "SameCity": "注册地同城",
    "SameOfficeZip4": "办公地邮编前四位相同",
    "SameGroup": "同一企业集团",
    "SameBlockholder": "共同大股东",
    "BoardInterlock": "共享董事或高管",
    "BothInquired": "双方近年均被年报问询",
    "SupplyChainLink": "上市前五大客户或供应商",
}

# %%
# 1. 按回归公式排列变量：列名、角色、是否 0/1
variables = [("AbsGI", "因变量", False), ("SameAF", "自变量", True)]
for name in CONTROLS:
    binary = name in BINARY_CONTROLS
    variables.append((f"{name}_min", "控制变量", binary))
    variables.append((f"{name}_abs", "控制变量", binary))
for name in CHANNELS:
    variables.append((name, "扩散通道", True))

# %%
# 2. 读回归样本，并核对配对数
columns = [column for column, _, _ in variables]
sample = pd.read_parquet(SAMPLE_PATH, columns=columns)
if len(sample) != EXPECTED_PAIRS:
    raise AssertionError(f"回归样本有 {len(sample)} 对，应为 {EXPECTED_PAIRS}")

# %%
# 3. 逐列计算均值、分位数；0/1 变量另计取 1 的配对数
rows = []
for column, role, binary in variables:
    values = sample[column]
    if values.isna().any():
        raise ValueError(f"{column} 在回归样本中有缺失")
    if column.endswith("_min"):
        label = f"{LABELS[column[:-4]]}最小值"
    elif column.endswith("_abs"):
        label = f"{LABELS[column[:-4]]}绝对差"
    else:
        label = LABELS[column]
    rows.append({
        "变量": column,
        "变量名称": label,
        "角色": role,
        "观测数": int(values.shape[0]),
        "均值": float(values.mean()),
        "标准差": float(values.std(ddof=1)),
        "最小值": float(values.min()),
        "P25": float(values.quantile(0.25)),
        "中位数": float(values.median()),
        "P75": float(values.quantile(0.75)),
        "最大值": float(values.max()),
        "取1的配对数": int(values.eq(1).sum()) if binary else pd.NA,
        "取1的占比": float(values.mean()) if binary else pd.NA,
    })

# %%
# 4. 写出描述性统计
table = pd.DataFrame(rows)
TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLE_PATH, index=False, encoding="utf-8-sig")
print(f"variables={len(table)} pairs={len(sample)} output={TABLE_PATH}")
