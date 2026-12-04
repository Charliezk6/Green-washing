"""构造 GI 绝对差主回归样本。

两条回归共用这一套配对。控制变量先在公司–年度上做 1%/99% 缩尾，
再在配对上取两侧的最小值和绝对差。

脚本自上而下执行。任一步硬性核对失败就中断，不写出回归样本。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# %%
# 0. 路径和变量清单
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
PANEL_PATH = PROJECT / "Regression" / "data" / "input" / "combined_greenwashing_auditor_expertise_panel.csv"
REVENUE_PATH = PROJECT / "Regression" / "data" / "input" / "full_market_financial_revenue_2020_2024.csv"
PAIR_PATH = PROJECT / "Diffusion of Environmental Disclosure" / "X variable" / "data" / "pairs" / "company_pair_x_variables.parquet"
CHANNEL_PATH = PROJECT / "Diffusion of Environmental Disclosure" / "X variable" / "correlation" / "company_pair_channels.parquet"
WINSOR_REFERENCE = PROJECT / "Regression" / "outputs" / "baseline" / "连续控制变量缩尾边界.csv"

# 配对层面最终保留的控制变量。连续变量同时做最小值和绝对差。
CONTROLS = [
    "Size", "Lev", "ROA", "CFO", "Growth", "FirmAge",
    "SOE", "Dual", "BoardSize", "IndependentDirectorRatio",
    "Big4", "LnAuditFee", "AuditorTenure", "IsChangeFirm",
]
# 这些变量两侧同时缺失才允许留下来；其余控制变量在后面分步剔除。
COMPLETE_ON_GI = [
    "Size", "Lev", "ROA", "CFO", "FirmAge", "SOE",
    "BoardSize", "IndependentDirectorRatio", "IsChangeFirm",
]
WINSORIZED = [
    "Size", "Lev", "ROA", "CFO", "Growth", "FirmAge",
    "BoardSize", "IndependentDirectorRatio", "LnAuditFee", "AuditorTenure",
]
CHANNELS = [
    "SameProvince", "SameCity", "SameOfficeZip4", "SameGroup",
    "SameBlockholder", "BoardInterlock", "BothInquired", "SupplyChainLink",
]
PAIR_KEY = ["时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j"]
FIRM_KEY = ["证券代码", "时间"]

# %%
# 1. 读入公司–年度面板，并生成控制变量
# Size、BoardSize、LnAuditFee 取自然对数；Lev、ROA、CFO 用总资产标准化。
# FirmAge < 0（数据里的 -1）记为缺失。Growth 用全市场营业收入，且要求上一年存在、相邻、且上一年收入为正。
panel_columns = [
    "证券代码", "时间", "ExpertiseIndustryCode", "TotalAssets", "TotalLiabilities", "NetProfit",
    "OperatingNetCashFlow", "FirmAge", "SOE", "Dual", "DirectorNumber", "IndependentDirectorRatio",
    "Big4", "TotalAuditFee", "AuditorTenure", "IsChangeFirm", "X_实质性披露", "Y_象征性披露",
    "绿色披露总量", "GI",
]
panel = pd.read_csv(
    PANEL_PATH,
    dtype={"证券代码": str, "ExpertiseIndustryCode": str},
    encoding="utf-8-sig",
    usecols=panel_columns,
    low_memory=False,
)
panel["证券代码"] = (
    panel["证券代码"].fillna("").astype(str).str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)
panel["时间"] = pd.to_numeric(panel["时间"], errors="raise").astype(int)
panel["ExpertiseIndustryCode"] = panel["ExpertiseIndustryCode"].astype(str).str.strip()
numeric_columns = [column for column in panel_columns if column not in {"证券代码", "时间", "ExpertiseIndustryCode"}]
for column in numeric_columns:
    panel[column] = pd.to_numeric(panel[column], errors="coerce")

panel["Size"] = np.log(panel["TotalAssets"].where(panel["TotalAssets"] > 0))
panel["Lev"] = panel["TotalLiabilities"] / panel["TotalAssets"]
panel["ROA"] = panel["NetProfit"] / panel["TotalAssets"]
panel["CFO"] = panel["OperatingNetCashFlow"] / panel["TotalAssets"]
panel["FirmAge"] = panel["FirmAge"].where(panel["FirmAge"] >= 0)
panel["BoardSize"] = np.log(panel["DirectorNumber"].where(panel["DirectorNumber"] > 0))
panel["LnAuditFee"] = np.log(panel["TotalAuditFee"].where(panel["TotalAuditFee"] > 0))
panel = panel.replace([np.inf, -np.inf], np.nan)

revenue = pd.read_csv(
    REVENUE_PATH,
    dtype={"Symbol": str},
    encoding="utf-8-sig",
    usecols=["Symbol", "时间", "OperatingRevenue_FullMarket"],
)
revenue["证券代码"] = (
    revenue["Symbol"].fillna("").astype(str).str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)
revenue["时间"] = pd.to_numeric(revenue["时间"], errors="raise").astype(int)
revenue["OperatingRevenue_FullMarket"] = pd.to_numeric(revenue["OperatingRevenue_FullMarket"], errors="coerce")
revenue = revenue.sort_values(FIRM_KEY).drop_duplicates(FIRM_KEY, keep="first")
revenue["LagRevenue"] = revenue.groupby("证券代码")["OperatingRevenue_FullMarket"].shift(1)
previous_year = revenue.groupby("证券代码")["时间"].shift(1)
revenue.loc[revenue["时间"].sub(previous_year).ne(1), "LagRevenue"] = np.nan
revenue["Growth"] = revenue["OperatingRevenue_FullMarket"] / revenue["LagRevenue"] - 1
revenue.loc[revenue["LagRevenue"].le(0), "Growth"] = np.nan
revenue = revenue.replace([np.inf, -np.inf], np.nan)
panel = panel.merge(revenue[FIRM_KEY + ["Growth"]], on=FIRM_KEY, how="left", validate="one_to_one")

# %%
# 2. 核对面板
# GI 只在绿色披露总量大于 0 时有定义，并且等于实质性披露占绿色披露总量的比重。
if len(panel) != 18077:
    raise AssertionError(f"面板行数是 {len(panel)}，应为 18077")
if panel.duplicated(FIRM_KEY).any():
    raise AssertionError("证券代码 × 时间 不唯一")
if set(panel["时间"]) != {2021, 2022, 2023, 2024}:
    raise AssertionError(f"年度是 {sorted(panel['时间'].unique())}")

disclosure = panel[["X_实质性披露", "Y_象征性披露", "绿色披露总量"]]
if disclosure.isna().any().any():
    raise AssertionError("披露计数存在缺失")
disclosure_gap = (panel["绿色披露总量"] - panel["X_实质性披露"] - panel["Y_象征性披露"]).abs()
if float(disclosure_gap.max()) != 0:
    raise AssertionError("绿色披露总量不等于两项之和")

zero_disclosure = panel["绿色披露总量"].eq(0)
if int(zero_disclosure.sum()) != 1594:
    raise AssertionError(f"总量为 0 的行数是 {int(zero_disclosure.sum())}")
gi_missing_matches_zero = panel.loc[zero_disclosure, "GI"].isna().all() and panel.loc[~zero_disclosure, "GI"].notna().all()
if not gi_missing_matches_zero:
    raise AssertionError("GI 缺失与总量为 0 不一致")

substantive_share = panel.loc[~zero_disclosure, "X_实质性披露"] / panel.loc[~zero_disclosure, "绿色披露总量"]
gi_error = (panel.loc[~zero_disclosure, "GI"] - substantive_share).abs()
if float(gi_error.max()) >= 1e-8:
    raise AssertionError(f"GI 与实质性占比的最大误差是 {float(gi_error.max())}")
if not panel.loc[~zero_disclosure, "GI"].between(0, 1).all():
    raise AssertionError("GI 超出 [0, 1]")

# %%
# 3. 读入同年度、同行业的无序公司对，并核对配对键
# 证券代码较小的一侧记为 i。同一对不应当再以对调后的顺序出现。
pairs = pd.read_parquet(PAIR_PATH, columns=PAIR_KEY + ["CleanInstitutionID_i", "CleanInstitutionID_j", "SameAF"])
pairs["时间"] = pd.to_numeric(pairs["时间"], errors="raise").astype(int)
pairs["ExpertiseIndustryCode"] = pairs["ExpertiseIndustryCode"].astype(str).str.strip()
for column in ("证券代码_i", "证券代码_j"):
    pairs[column] = (
        pairs[column].fillna("").astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )
for column in ("CleanInstitutionID_i", "CleanInstitutionID_j"):
    pairs[column] = pairs[column].map(lambda value: "" if pd.isna(value) else str(value).strip())
pairs["SameAF"] = pd.to_numeric(pairs["SameAF"], errors="raise").astype(int)

if len(pairs) != 2051610:
    raise AssertionError(f"配对数是 {len(pairs)}，应为 2051610")
if pairs.duplicated(PAIR_KEY).any():
    raise AssertionError("配对键不唯一")
if not pairs["证券代码_i"].lt(pairs["证券代码_j"]).all():
    raise AssertionError("存在证券代码不是 i < j 的配对")
swapped = pairs[PAIR_KEY].rename(columns={"证券代码_i": "证券代码_j", "证券代码_j": "证券代码_i"})
swapped_hit = pairs[PAIR_KEY].merge(swapped, on=PAIR_KEY, how="inner")
if len(swapped_hit) != 0:
    raise AssertionError(f"对调证券代码后仍能匹配 {len(swapped_hit)} 行")

# %%
# 4. 在控制变量完整、且绿色披露总量大于 0 的公司–年度上缩尾
# 缩尾边界和调整观测数要与主回归面板已经保存的边界一致。
gi_positive = panel["绿色披露总量"].gt(0)
common_mask = gi_positive & panel[CONTROLS].notna().all(axis=1)
if int(common_mask.sum()) != 15381:
    raise AssertionError(f"控制变量完整的公司–年度是 {int(common_mask.sum())}，应为 15381")
if panel.loc[common_mask, "证券代码"].nunique() != 4604:
    raise AssertionError("完整公司数不是 4604")
if panel.loc[common_mask, "ExpertiseIndustryCode"].nunique() != 47:
    raise AssertionError("完整样本行业数不是 47")

common = panel.loc[common_mask].copy()
bound_rows = []
for variable in WINSORIZED:
    lower, upper = common[variable].quantile([0.01, 0.99])
    original = common[variable]
    common[variable] = original.clip(lower=lower, upper=upper)
    bound_rows.append({
        "变量": variable,
        "下分位数": 0.01,
        "上分位数": 0.99,
        "缩尾下限": float(lower),
        "缩尾上限": float(upper),
        "下尾调整观测数": int(original.lt(lower).sum()),
        "上尾调整观测数": int(original.gt(upper).sum()),
    })
bounds = pd.DataFrame(bound_rows)

reference = pd.read_csv(WINSOR_REFERENCE, encoding="utf-8-sig").set_index("变量").loc[WINSORIZED]
for row in bounds.itertuples(index=False):
    expected_bound = reference.loc[row.变量]
    if not np.isclose(row.缩尾下限, expected_bound["缩尾下限"], rtol=0, atol=1e-8):
        raise AssertionError(f"{row.变量} 缩尾下限不一致")
    if not np.isclose(row.缩尾上限, expected_bound["缩尾上限"], rtol=0, atol=1e-8):
        raise AssertionError(f"{row.变量} 缩尾上限不一致")
    if int(row.下尾调整观测数) != int(expected_bound["下尾调整观测数"]):
        raise AssertionError(f"{row.变量} 下尾调整数不一致")
    if int(row.上尾调整观测数) != int(expected_bound["上尾调整观测数"]):
        raise AssertionError(f"{row.变量} 上尾调整数不一致")

# %%
# 5. 把公司–年度变量挂到配对的两侧
# 这里先用未缩尾的面板判断缺失。缩尾只改变极端值，不改变谁缺失；缩尾后的取值在筛选完成后再合并进来。
merged = pairs
for suffix in ("i", "j"):
    keep = FIRM_KEY + ["绿色披露总量", "GI", *CONTROLS]
    side = panel[keep].rename(columns={column: f"{column}_{suffix}" for column in keep if column != "时间"})
    merged = merged.merge(side, on=["时间", f"证券代码_{suffix}"], how="left", validate="many_to_one")

if int(merged["绿色披露总量_i"].isna().sum()) != 0 or int(merged["绿色披露总量_j"].isna().sum()) != 0:
    raise AssertionError("配对没有匹配到面板")

same_af = merged["SameAF"].eq(1)
gi_i = merged["GI_i"].notna()
gi_j = merged["GI_j"].notna()
only_i_missing = (~gi_i) & gi_j
only_j_missing = gi_i & (~gi_j)
both_gi_missing = (~gi_i) & (~gi_j)
if int(only_i_missing.sum()) != 79818:
    raise AssertionError(f"仅 GI_i 缺失 {int(only_i_missing.sum())}")
if int(only_j_missing.sum()) != 281008:
    raise AssertionError(f"仅 GI_j 缺失 {int(only_j_missing.sum())}")
if int(both_gi_missing.sum()) != 23474:
    raise AssertionError(f"双方 GI 缺失 {int(both_gi_missing.sum())}")

# 两侧都有值才算这一步通过。
both_gi = gi_i & gi_j
both_core = pd.Series(True, index=merged.index)
for column in COMPLETE_ON_GI:
    both_core &= merged[f"{column}_i"].notna() & merged[f"{column}_j"].notna()
both_big4 = merged["Big4_i"].notna() & merged["Big4_j"].notna()
both_tenure = merged["AuditorTenure_i"].notna() & merged["AuditorTenure_j"].notna()
both_audit_fee = merged["LnAuditFee_i"].notna() & merged["LnAuditFee_j"].notna()
both_dual = merged["Dual_i"].notna() & merged["Dual_j"].notna()
both_growth = merged["Growth_i"].notna() & merged["Growth_j"].notna()

# 每一步都核对剩余配对、本步删除数、其中的同所配对数。
# extra 为 None 的第一步不另外加条件。
steps = [
    ("原始无序对", None, "", 2051610, 0, 153692),
    ("任一方GI缺失", both_gi, "仅i缺失 79818；仅j缺失 281008；双方缺失 23474", 1667310, 384300, 123890),
    (
        "合并Size、Lev、ROA、CFO、FirmAge、SOE、BoardSize、IndependentDirectorRatio、IsChangeFirm",
        both_core,
        "FirmAge=-1 记为缺失；该 2024 年 C39 公司–年度同时缺 Big4，删除 544 对",
        1666766, 544, 123871,
    ),
    ("两侧Big4都非缺失", both_big4, "缺失的公司–年度已在上一步删除", 1666766, 0, 123871),
    ("两侧AuditorTenure都非缺失", both_tenure, "", 1666342, 424, 123866),
    ("两侧LnAuditFee都非缺失", both_audit_fee, "", 1662443, 3899, 123503),
    ("两侧Dual都非缺失", both_dual, "", 1606187, 56256, 120202),
    ("两侧Growth都非缺失", both_growth, "", 1467029, 139158, 109012),
]

mask = pd.Series(True, index=merged.index)
flow_rows = []
for name, extra, note, expected_remain, expected_drop, expected_same in steps:
    if extra is not None:
        mask = mask & extra
    previous_remain = flow_rows[-1]["剩余配对数"] if flow_rows else len(merged)
    this_dropped = 0 if extra is None else int(previous_remain - int(mask.sum()))
    actual_remain = int(mask.sum())
    actual_same = int((mask & same_af).sum())
    if actual_remain != expected_remain:
        raise AssertionError(f"{name} 剩余 {actual_remain}，应为 {expected_remain}")
    if this_dropped != expected_drop:
        raise AssertionError(f"{name} 删除 {this_dropped}，应为 {expected_drop}")
    if actual_same != expected_same:
        raise AssertionError(f"{name} 同所 {actual_same}，应为 {expected_same}")
    flow_rows.append({
        "步骤": name,
        "剩余配对数": actual_remain,
        "本步删除数": this_dropped,
        "同所配对数": actual_same,
        "备注": note,
    })

# %%
# 6. 合并缩尾后的控制变量，构造最小值、绝对差和 AbsGI
# 象征性披露份额是 1 - GI，所以两侧象征性份额之差的绝对值与 AbsGI 相同。
sample = merged.loc[
    mask,
    PAIR_KEY + [
        "CleanInstitutionID_i", "CleanInstitutionID_j", "SameAF",
        "GI_i", "GI_j", "绿色披露总量_i", "绿色披露总量_j",
    ],
].copy()

winsor_firm = common[FIRM_KEY + CONTROLS]
for suffix in ("i", "j"):
    renamed = winsor_firm.rename(
        columns={"证券代码": f"证券代码_{suffix}", **{column: f"{column}_{suffix}" for column in CONTROLS}}
    )
    sample = sample.merge(renamed, on=["时间", f"证券代码_{suffix}"], how="left", validate="many_to_one")
if not sample["Size_i"].notna().all():
    raise AssertionError("缩尾后的控制变量没有完整合并")

for column in CONTROLS:
    sample[f"{column}_min"] = np.minimum(sample[f"{column}_i"], sample[f"{column}_j"])
    sample[f"{column}_abs"] = (sample[f"{column}_i"] - sample[f"{column}_j"]).abs()
    sample = sample.drop(columns=[f"{column}_i", f"{column}_j"])

sample["AbsGI"] = (sample["GI_i"] - sample["GI_j"]).abs()
symbolic_gap = ((1 - sample["GI_i"]) - (1 - sample["GI_j"])).abs()
if float((sample["AbsGI"] - symbolic_gap).abs().max()) >= 1e-8:
    raise AssertionError("AbsGI 与象征性份额绝对差不一致")
if not sample["GI_i"].between(0, 1).all() or not sample["GI_j"].between(0, 1).all():
    raise AssertionError("回归样本的 GI 超出 [0, 1]")
if not sample["AbsGI"].between(0, 1).all():
    raise AssertionError("AbsGI 超出 [0, 1]")
if not sample["绿色披露总量_i"].gt(0).all() or not sample["绿色披露总量_j"].gt(0).all():
    raise AssertionError("回归样本存在总量为 0 的公司")

# %%
# 7. 合并 8 个扩散通道，并核对最终样本的覆盖范围
channels = pd.read_parquet(CHANNEL_PATH, columns=PAIR_KEY + CHANNELS)
channels["时间"] = pd.to_numeric(channels["时间"], errors="raise").astype(int)
channels["ExpertiseIndustryCode"] = channels["ExpertiseIndustryCode"].astype(str).str.strip()
for column in ("证券代码_i", "证券代码_j"):
    channels[column] = (
        channels[column].fillna("").astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )
for column in CHANNELS:
    channels[column] = pd.to_numeric(channels[column], errors="raise")

rows_before_channels = len(sample)
sample = sample.merge(channels, on=PAIR_KEY, how="left", validate="one_to_one")
if len(sample) != rows_before_channels or len(sample) != 1467029:
    raise AssertionError("通道合并改变了样本量")
for column in CHANNELS:
    if not sample[column].isin([0, 1]).all():
        raise AssertionError(f"{column} 不是 0/1 或存在缺失")
flow_rows.append({
    "步骤": "合并8个通道",
    "剩余配对数": len(sample),
    "本步删除数": 0,
    "同所配对数": int(sample["SameAF"].sum()),
    "备注": "",
})

used_firm_years = set(zip(sample["证券代码_i"], sample["时间"])) | set(zip(sample["证券代码_j"], sample["时间"]))
common_firm_years = set(zip(common["证券代码"], common["时间"]))
unused_firm_years = common_firm_years - used_firm_years
if len(used_firm_years) != 15380:
    raise AssertionError(f"进入配对的公司–年度是 {len(used_firm_years)}")
if len(unused_firm_years) != 1:
    raise AssertionError(f"未进入配对的公司–年度是 {len(unused_firm_years)}")
unused_code, unused_year = next(iter(unused_firm_years))
unused_industry = common.loc[
    common["证券代码"].eq(unused_code) & common["时间"].eq(unused_year),
    "ExpertiseIndustryCode",
].iloc[0]
if int(unused_year) != 2021 or unused_industry != "C43":
    raise AssertionError(f"未进入配对的是 {unused_year} {unused_industry}")
if sample.groupby(["时间", "ExpertiseIndustryCode"]).ngroups != 187:
    raise AssertionError("行业–年度格子数不是 187")
if sample["证券代码_i"].nunique() != 4554:
    raise AssertionError("证券代码_i 的个数不是 4554")
if sample["证券代码_j"].nunique() != 4556:
    raise AssertionError("证券代码_j 的个数不是 4556")
if int(sample["SameAF"].sum()) != 109012:
    raise AssertionError("最终同所配对数不是 109012")

ordered = PAIR_KEY + [
    "CleanInstitutionID_i", "CleanInstitutionID_j", "SameAF",
    "GI_i", "GI_j", "AbsGI", "绿色披露总量_i", "绿色披露总量_j",
]
for column in CONTROLS:
    ordered.extend([f"{column}_min", f"{column}_abs"])
ordered.extend(CHANNELS)
sample = sample[ordered].reset_index(drop=True)

flow = pd.DataFrame(flow_rows)
info = {
    "passed": True,
    "n_pairs": int(len(sample)),
    "n_same_af": int(sample["SameAF"].sum()),
    "unused_firm_year": {
        "证券代码": unused_code,
        "时间": int(unused_year),
        "ExpertiseIndustryCode": unused_industry,
    },
}

# %%
# 8. 写出回归样本、样本流水、缩尾边界和核对结果
data_dir = ROOT / "data"
table_dir = ROOT / "outputs" / "tables"
log_dir = ROOT / "outputs" / "logs"
for directory in (data_dir, table_dir, log_dir):
    directory.mkdir(parents=True, exist_ok=True)

sample.to_parquet(data_dir / "gi_abs_regression_sample.parquet", index=False)
flow.to_csv(table_dir / "gi_abs_sample_flow.csv", index=False, encoding="utf-8-sig")
bounds.to_csv(table_dir / "gi_abs_winsor_bounds.csv", index=False, encoding="utf-8-sig")
(log_dir / "gi_abs_data_checks.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"pairs={info['n_pairs']} same_af={info['n_same_af']} unused={info['unused_firm_year']}")
