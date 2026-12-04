"""构造 GI 绝对差主回归样本。

两条回归共用这一套配对。控制变量在公司–年度上缩尾后，再变成最小值和绝对差。
硬性核对失败时抛错，不写回归样本。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
PANEL_PATH = PROJECT / "Regression" / "data" / "input" / "combined_greenwashing_auditor_expertise_panel.csv"
REVENUE_PATH = PROJECT / "Regression" / "data" / "input" / "full_market_financial_revenue_2020_2024.csv"
PAIR_PATH = PROJECT / "Diffusion of Environmental Disclosure" / "X variable" / "data" / "pairs" / "company_pair_x_variables.parquet"
CHANNEL_PATH = PROJECT / "Diffusion of Environmental Disclosure" / "X variable" / "correlation" / "company_pair_channels.parquet"
WINSOR_REFERENCE = PROJECT / "Regression" / "outputs" / "baseline" / "连续控制变量缩尾边界.csv"

CONTROLS = [
    "Size", "Lev", "ROA", "CFO", "Growth", "FirmAge",
    "SOE", "Dual", "BoardSize", "IndependentDirectorRatio",
    "Big4", "LnAuditFee", "AuditorTenure", "IsChangeFirm",
]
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def as_code(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip()
    text = text.str.replace(r"\.0$", "", regex=True)
    return text.str.zfill(6)


def as_year(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="raise").astype(int)


def load_firm_years() -> pd.DataFrame:
    columns = [
        "证券代码", "时间", "ExpertiseIndustryCode", "TotalAssets", "TotalLiabilities", "NetProfit",
        "OperatingNetCashFlow", "FirmAge", "SOE", "Dual", "DirectorNumber", "IndependentDirectorRatio",
        "Big4", "TotalAuditFee", "AuditorTenure", "IsChangeFirm", "X_实质性披露", "Y_象征性披露",
        "绿色披露总量", "GI",
    ]
    panel = pd.read_csv(PANEL_PATH, dtype={"证券代码": str, "ExpertiseIndustryCode": str}, encoding="utf-8-sig", usecols=columns, low_memory=False)
    panel["证券代码"] = as_code(panel["证券代码"])
    panel["时间"] = as_year(panel["时间"])
    panel["ExpertiseIndustryCode"] = panel["ExpertiseIndustryCode"].astype(str).str.strip()
    numeric = [column for column in columns if column not in {"证券代码", "时间", "ExpertiseIndustryCode"}]
    for column in numeric:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel["Size"] = np.log(panel["TotalAssets"].where(panel["TotalAssets"] > 0))
    panel["Lev"] = panel["TotalLiabilities"] / panel["TotalAssets"]
    panel["ROA"] = panel["NetProfit"] / panel["TotalAssets"]
    panel["CFO"] = panel["OperatingNetCashFlow"] / panel["TotalAssets"]
    panel["FirmAge"] = panel["FirmAge"].where(panel["FirmAge"] >= 0)
    panel["BoardSize"] = np.log(panel["DirectorNumber"].where(panel["DirectorNumber"] > 0))
    panel["LnAuditFee"] = np.log(panel["TotalAuditFee"].where(panel["TotalAuditFee"] > 0))
    panel = panel.replace([np.inf, -np.inf], np.nan)

    revenue = pd.read_csv(REVENUE_PATH, dtype={"Symbol": str}, encoding="utf-8-sig", usecols=["Symbol", "时间", "OperatingRevenue_FullMarket"])
    revenue["证券代码"] = as_code(revenue["Symbol"])
    revenue["时间"] = as_year(revenue["时间"])
    revenue["OperatingRevenue_FullMarket"] = pd.to_numeric(revenue["OperatingRevenue_FullMarket"], errors="coerce")
    revenue = revenue.sort_values(FIRM_KEY).drop_duplicates(FIRM_KEY, keep="first")
    revenue["LagRevenue"] = revenue.groupby("证券代码")["OperatingRevenue_FullMarket"].shift(1)
    previous = revenue.groupby("证券代码")["时间"].shift(1)
    revenue.loc[revenue["时间"].sub(previous).ne(1), "LagRevenue"] = np.nan
    revenue["Growth"] = revenue["OperatingRevenue_FullMarket"] / revenue["LagRevenue"] - 1
    revenue.loc[revenue["LagRevenue"].le(0), "Growth"] = np.nan
    revenue = revenue.replace([np.inf, -np.inf], np.nan)
    panel = panel.merge(revenue[FIRM_KEY + ["Growth"]], on=FIRM_KEY, how="left", validate="one_to_one")
    return panel


def check_panel(panel: pd.DataFrame) -> None:
    require(len(panel) == 18077, f"面板行数是 {len(panel)}，应为 18077")
    require(not panel.duplicated(FIRM_KEY).any(), "证券代码 × 时间 不唯一")
    require(set(panel["时间"]) == {2021, 2022, 2023, 2024}, f"年度是 {sorted(panel['时间'].unique())}")
    pieces = panel[["X_实质性披露", "Y_象征性披露", "绿色披露总量"]]
    require(not pieces.isna().any().any(), "披露计数存在缺失")
    gap = (panel["绿色披露总量"] - panel["X_实质性披露"] - panel["Y_象征性披露"]).abs()
    require(float(gap.max()) == 0, "绿色披露总量不等于两项之和")
    zero = panel["绿色披露总量"].eq(0)
    require(int(zero.sum()) == 1594, f"总量为 0 的行数是 {int(zero.sum())}")
    require(panel.loc[zero, "GI"].isna().all() and panel.loc[~zero, "GI"].notna().all(), "GI 缺失与总量为 0 不一致")
    ratio = panel.loc[~zero, "X_实质性披露"] / panel.loc[~zero, "绿色披露总量"]
    error = (panel.loc[~zero, "GI"] - ratio).abs()
    require(float(error.max()) < 1e-8, f"GI 与实质性占比的最大误差是 {float(error.max())}")
    require(panel.loc[~zero, "GI"].between(0, 1).all(), "GI 超出 [0, 1]")


def winsorize(common: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = common.copy()
    rows = []
    for variable in WINSORIZED:
        lower, upper = result[variable].quantile([0.01, 0.99])
        original = result[variable]
        result[variable] = original.clip(lower=lower, upper=upper)
        rows.append({
            "变量": variable,
            "下分位数": 0.01,
            "上分位数": 0.99,
            "缩尾下限": float(lower),
            "缩尾上限": float(upper),
            "下尾调整观测数": int(original.lt(lower).sum()),
            "上尾调整观测数": int(original.gt(upper).sum()),
        })
    bounds = pd.DataFrame(rows)
    reference = pd.read_csv(WINSOR_REFERENCE, encoding="utf-8-sig")
    reference = reference.set_index("变量").loc[WINSORIZED]
    for row in bounds.itertuples(index=False):
        expected = reference.loc[row.变量]
        require(np.isclose(row.缩尾下限, expected["缩尾下限"], rtol=0, atol=1e-8), f"{row.变量} 缩尾下限不一致")
        require(np.isclose(row.缩尾上限, expected["缩尾上限"], rtol=0, atol=1e-8), f"{row.变量} 缩尾上限不一致")
        require(int(row.下尾调整观测数) == int(expected["下尾调整观测数"]), f"{row.变量} 下尾调整数不一致")
        require(int(row.上尾调整观测数) == int(expected["上尾调整观测数"]), f"{row.变量} 上尾调整数不一致")
    return result, bounds


def load_pairs() -> pd.DataFrame:
    columns = PAIR_KEY + ["CleanInstitutionID_i", "CleanInstitutionID_j", "SameAF"]
    pairs = pd.read_parquet(PAIR_PATH, columns=columns)
    pairs["时间"] = as_year(pairs["时间"])
    pairs["ExpertiseIndustryCode"] = pairs["ExpertiseIndustryCode"].astype(str).str.strip()
    pairs["证券代码_i"] = as_code(pairs["证券代码_i"])
    pairs["证券代码_j"] = as_code(pairs["证券代码_j"])
    pairs["CleanInstitutionID_i"] = pairs["CleanInstitutionID_i"].map(lambda value: "" if pd.isna(value) else str(value).strip())
    pairs["CleanInstitutionID_j"] = pairs["CleanInstitutionID_j"].map(lambda value: "" if pd.isna(value) else str(value).strip())
    pairs["SameAF"] = pd.to_numeric(pairs["SameAF"], errors="raise").astype(int)
    return pairs


def check_pairs(pairs: pd.DataFrame) -> None:
    require(len(pairs) == 2051610, f"配对数是 {len(pairs)}，应为 2051610")
    require(not pairs.duplicated(PAIR_KEY).any(), "配对键不唯一")
    require(pairs["证券代码_i"].lt(pairs["证券代码_j"]).all(), "存在证券代码不是 i < j 的配对")
    swapped = pairs[PAIR_KEY].rename(columns={"证券代码_i": "证券代码_j", "证券代码_j": "证券代码_i"})
    hit = pairs[PAIR_KEY].merge(swapped, on=PAIR_KEY, how="inner")
    require(len(hit) == 0, f"对调证券代码后仍能匹配 {len(hit)} 行")


def side_frame(firm: pd.DataFrame, suffix: str) -> pd.DataFrame:
    keep = FIRM_KEY + ["绿色披露总量", "GI", *CONTROLS]
    renamed = firm[keep].rename(columns={column: f"{column}_{suffix}" for column in keep if column != "时间"})
    return renamed


def both_present(data: pd.DataFrame, columns: list[str]) -> pd.Series:
    present = pd.Series(True, index=data.index)
    for column in columns:
        present &= data[f"{column}_i"].notna() & data[f"{column}_j"].notna()
    return present


def build_sample(panel: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    gi_ok = panel["绿色披露总量"].gt(0)
    common_mask = gi_ok & panel[CONTROLS].notna().all(axis=1)
    require(int(common_mask.sum()) == 15381, f"控制变量完整的公司–年度是 {int(common_mask.sum())}")
    require(panel.loc[common_mask, "证券代码"].nunique() == 4604, "完整公司数不是 4604")
    require(panel.loc[common_mask, "ExpertiseIndustryCode"].nunique() == 47, "完整样本行业数不是 47")
    common, bounds = winsorize(panel.loc[common_mask].copy())

    merged = pairs.merge(side_frame(panel, "i"), on=["时间", "证券代码_i"], how="left", validate="many_to_one")
    merged = merged.merge(side_frame(panel, "j"), on=["时间", "证券代码_j"], how="left", validate="many_to_one")
    require(int(merged["绿色披露总量_i"].isna().sum()) == 0 and int(merged["绿色披露总量_j"].isna().sum()) == 0, "配对没有匹配到面板")
    same_af = merged["SameAF"].eq(1)
    gi_i = merged["GI_i"].notna()
    gi_j = merged["GI_j"].notna()
    only_i = (~gi_i) & gi_j
    only_j = gi_i & (~gi_j)
    both_missing = (~gi_i) & (~gi_j)
    require(int(only_i.sum()) == 79818, f"仅 GI_i 缺失 {int(only_i.sum())}")
    require(int(only_j.sum()) == 281008, f"仅 GI_j 缺失 {int(only_j.sum())}")
    require(int(both_missing.sum()) == 23474, f"双方 GI 缺失 {int(both_missing.sum())}")

    descriptions = [
        ("原始无序对", pd.Series(True, index=merged.index), ""),
        ("任一方GI缺失", gi_i & gi_j, "仅i缺失 79818；仅j缺失 281008；双方缺失 23474"),
        ("合并Size、Lev、ROA、CFO、FirmAge、SOE、BoardSize、IndependentDirectorRatio、IsChangeFirm", both_present(merged, COMPLETE_ON_GI), "FirmAge=-1 记为缺失；该 2024 年 C39 公司–年度同时缺 Big4，删除 544 对"),
        ("两侧Big4都非缺失", both_present(merged, ["Big4"]), "缺失的公司–年度已在上一步删除"),
        ("两侧AuditorTenure都非缺失", both_present(merged, ["AuditorTenure"]), ""),
        ("两侧LnAuditFee都非缺失", both_present(merged, ["LnAuditFee"]), ""),
        ("两侧Dual都非缺失", both_present(merged, ["Dual"]), ""),
        ("两侧Growth都非缺失", both_present(merged, ["Growth"]), ""),
    ]
    expected = [
        (2051610, 0, 153692),
        (1667310, 384300, 123890),
        (1666766, 544, 123871),
        (1666766, 0, 123871),
        (1666342, 424, 123866),
        (1662443, 3899, 123503),
        (1606187, 56256, 120202),
        (1467029, 139158, 109012),
    ]
    rows = []
    mask = pd.Series(True, index=merged.index)
    for (name, extra, note), (remain, dropped, same_count) in zip(descriptions, expected):
        if name != "原始无序对":
            mask = mask & extra
        previous = rows[-1]["剩余配对数"] if rows else len(merged)
        this_dropped = 0 if name == "原始无序对" else int(previous - mask.sum())
        actual_same = int((mask & same_af).sum())
        require(int(mask.sum()) == remain, f"{name} 剩余 {int(mask.sum())}，应为 {remain}")
        require(this_dropped == dropped, f"{name} 删除 {this_dropped}，应为 {dropped}")
        require(actual_same == same_count, f"{name} 同所 {actual_same}，应为 {same_count}")
        rows.append({"步骤": name, "剩余配对数": int(mask.sum()), "本步删除数": this_dropped, "同所配对数": actual_same, "备注": note})

    sample = merged.loc[mask, PAIR_KEY + ["CleanInstitutionID_i", "CleanInstitutionID_j", "SameAF", "GI_i", "GI_j", "绿色披露总量_i", "绿色披露总量_j"]].copy()
    winsor_firm = common[FIRM_KEY + CONTROLS]
    for suffix in ("i", "j"):
        renamed = winsor_firm.rename(columns={"证券代码": f"证券代码_{suffix}", **{column: f"{column}_{suffix}" for column in CONTROLS}})
        sample = sample.merge(renamed, on=["时间", f"证券代码_{suffix}"], how="left", validate="many_to_one")
    require(sample[CONTROLS[0] + "_i"].notna().all(), "缩尾后的控制变量没有完整合并")

    for column in CONTROLS:
        sample[f"{column}_min"] = np.minimum(sample[f"{column}_i"], sample[f"{column}_j"])
        sample[f"{column}_abs"] = (sample[f"{column}_i"] - sample[f"{column}_j"]).abs()
        sample = sample.drop(columns=[f"{column}_i", f"{column}_j"])

    sample["AbsGI"] = (sample["GI_i"] - sample["GI_j"]).abs()
    symbolic = ((1 - sample["GI_i"]) - (1 - sample["GI_j"])).abs()
    require(float((sample["AbsGI"] - symbolic).abs().max()) < 1e-8, "AbsGI 与象征性份额绝对差不一致")
    require(sample["GI_i"].between(0, 1).all() and sample["GI_j"].between(0, 1).all(), "回归样本的 GI 超出 [0, 1]")
    require(sample["AbsGI"].between(0, 1).all(), "AbsGI 超出 [0, 1]")
    require(sample["绿色披露总量_i"].gt(0).all() and sample["绿色披露总量_j"].gt(0).all(), "回归样本存在总量为 0 的公司")

    channels = pd.read_parquet(CHANNEL_PATH, columns=PAIR_KEY + CHANNELS)
    channels["时间"] = as_year(channels["时间"])
    channels["ExpertiseIndustryCode"] = channels["ExpertiseIndustryCode"].astype(str).str.strip()
    channels["证券代码_i"] = as_code(channels["证券代码_i"])
    channels["证券代码_j"] = as_code(channels["证券代码_j"])
    for column in CHANNELS:
        channels[column] = pd.to_numeric(channels[column], errors="raise")
    before = len(sample)
    sample = sample.merge(channels, on=PAIR_KEY, how="left", validate="one_to_one")
    require(len(sample) == before == 1467029, "通道合并改变了样本量")
    for column in CHANNELS:
        require(sample[column].isin([0, 1]).all(), f"{column} 不是 0/1 或存在缺失")
    rows.append({"步骤": "合并8个通道", "剩余配对数": len(sample), "本步删除数": 0, "同所配对数": int(sample["SameAF"].sum()), "备注": ""})

    used = set(zip(sample["证券代码_i"], sample["时间"])) | set(zip(sample["证券代码_j"], sample["时间"]))
    common_keys = set(zip(common["证券代码"], common["时间"]))
    unused = common_keys - used
    require(len(used) == 15380, f"进入配对的公司–年度是 {len(used)}")
    require(len(unused) == 1, f"未进入配对的公司–年度是 {len(unused)}")
    unused_code, unused_year = next(iter(unused))
    unused_industry = common.loc[common["证券代码"].eq(unused_code) & common["时间"].eq(unused_year), "ExpertiseIndustryCode"].iloc[0]
    require(int(unused_year) == 2021 and unused_industry == "C43", f"未进入配对的是 {unused_year} {unused_industry}")
    require(sample.groupby(["时间", "ExpertiseIndustryCode"]).ngroups == 187, "行业–年度格子数不是 187")
    require(sample["证券代码_i"].nunique() == 4554, "证券代码_i 的个数不是 4554")
    require(sample["证券代码_j"].nunique() == 4556, "证券代码_j 的个数不是 4556")
    require(int(sample["SameAF"].sum()) == 109012, "最终同所配对数不是 109012")

    ordered = PAIR_KEY + [
        "CleanInstitutionID_i", "CleanInstitutionID_j", "SameAF",
        "GI_i", "GI_j", "AbsGI", "绿色披露总量_i", "绿色披露总量_j",
    ]
    for column in CONTROLS:
        ordered.extend([f"{column}_min", f"{column}_abs"])
    ordered.extend(CHANNELS)
    sample = sample[ordered].reset_index(drop=True)
    info = {
        "passed": True,
        "n_pairs": int(len(sample)),
        "n_same_af": int(sample["SameAF"].sum()),
        "unused_firm_year": {"证券代码": unused_code, "时间": int(unused_year), "ExpertiseIndustryCode": unused_industry},
    }
    return sample, pd.DataFrame(rows), bounds, info


def main() -> None:
    panel = load_firm_years()
    check_panel(panel)
    pairs = load_pairs()
    check_pairs(pairs)
    sample, flow, bounds, info = build_sample(panel, pairs)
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


if __name__ == "__main__":
    main()
