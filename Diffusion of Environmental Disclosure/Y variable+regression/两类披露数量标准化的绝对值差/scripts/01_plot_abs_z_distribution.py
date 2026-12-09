"""画出实质性、象征性披露条数的标准化绝对差分布。

配对沿用 GI 绝对差的最终样本。公司–年度先按 ExpertiseIndustryCode
把 2021–2024 年合在一起做 z-score，每家公司每年只计一次，再取配对绝对差。
同一行业内行业均值会消掉，所以 |Z_i - Z_j| 等于两侧条数之差的绝对值
除以该行业公司–年度标准差。原始条数和 log(1+条数) 各做一次。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# 0. 路径和预期样本量
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
SAMPLE_PATH = (
    ROOT.parents[0] / "GI绝对差回归" / "data" / "gi_abs_regression_sample.parquet"
)
PANEL_PATH = PROJECT / "Regression" / "data" / "input" / "combined_greenwashing_auditor_expertise_panel.csv"
PAIR_PATH = ROOT / "data" / "count_abs_z_pairs.parquet"
SCALE_PATH = ROOT / "outputs" / "tables" / "count_z_industry_scale.csv"
RAW_FIGURE_PATH = ROOT / "outputs" / "figures" / "count_abs_z_distribution.png"
LOG_FIGURE_PATH = ROOT / "outputs" / "figures" / "count_log_abs_z_distribution.png"

PAIR_KEY = ["时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j"]
FIRM_KEY = ["证券代码", "时间"]
COUNT_COLUMNS = ["X_实质性披露", "Y_象征性披露"]
OUTCOMES = ["AbsZ_X", "AbsZ_Y", "AbsZ_logX", "AbsZ_logY"]
N_PAIRS = 1_467_029
N_FIRM_YEARS = 15_380
N_INDUSTRIES = 47
GAP_TOLERANCE = 1e-8

# %%
# 1. 读入最终配对的键，以及公司–年度披露条数
pairs = pd.read_parquet(SAMPLE_PATH, columns=PAIR_KEY)
pairs["时间"] = pd.to_numeric(pairs["时间"], errors="raise").astype(int)
pairs["ExpertiseIndustryCode"] = pairs["ExpertiseIndustryCode"].astype(str).str.strip()
for column in ("证券代码_i", "证券代码_j"):
    pairs[column] = (
        pairs[column].fillna("").astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

if len(pairs) != N_PAIRS:
    raise AssertionError(f"配对数是 {len(pairs)}，应为 {N_PAIRS}")
if pairs.duplicated(PAIR_KEY).any():
    raise AssertionError("配对键不唯一")
if not pairs["证券代码_i"].lt(pairs["证券代码_j"]).all():
    raise AssertionError("存在证券代码不是 i < j 的配对")
if set(pairs["时间"]) != {2021, 2022, 2023, 2024}:
    raise AssertionError(f"年度是 {sorted(pairs['时间'].unique())}")

panel = pd.read_csv(
    PANEL_PATH,
    dtype={"证券代码": str, "ExpertiseIndustryCode": str},
    encoding="utf-8-sig",
    usecols=FIRM_KEY + ["ExpertiseIndustryCode", *COUNT_COLUMNS],
    low_memory=False,
)
panel["证券代码"] = (
    panel["证券代码"].fillna("").astype(str).str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(6)
)
panel["时间"] = pd.to_numeric(panel["时间"], errors="raise").astype(int)
panel["ExpertiseIndustryCode"] = panel["ExpertiseIndustryCode"].astype(str).str.strip()
for column in COUNT_COLUMNS:
    panel[column] = pd.to_numeric(panel[column], errors="coerce")
if panel.duplicated(FIRM_KEY).any():
    raise AssertionError("面板的证券代码 × 时间不唯一")
if panel[COUNT_COLUMNS].isna().any().any():
    raise AssertionError("披露条数存在缺失")

# %%
# 2. 进入配对的公司–年度只保留一次，并挂上披露条数
sides = []
for suffix in ("i", "j"):
    side = pairs[["时间", "ExpertiseIndustryCode", f"证券代码_{suffix}"]].rename(
        columns={f"证券代码_{suffix}": "证券代码"}
    )
    sides.append(side)
firm_from_pairs = pd.concat(sides, ignore_index=True)
industry_count = firm_from_pairs.groupby(FIRM_KEY)["ExpertiseIndustryCode"].nunique()
if int(industry_count.max()) != 1:
    raise AssertionError("同一公司–年度出现在两个行业")
firm = firm_from_pairs.drop_duplicates(FIRM_KEY)
if len(firm) != N_FIRM_YEARS:
    raise AssertionError(f"公司–年度是 {len(firm)}，应为 {N_FIRM_YEARS}")

firm = firm.merge(
    panel.rename(columns={"ExpertiseIndustryCode": "面板行业"}),
    on=FIRM_KEY,
    how="left",
    validate="one_to_one",
)
if firm[COUNT_COLUMNS].isna().any().any():
    raise AssertionError("配对中的公司–年度没有匹配到披露条数")
if not firm["ExpertiseIndustryCode"].eq(firm["面板行业"]).all():
    raise AssertionError("配对行业与面板行业不一致")
firm = firm.drop(columns="面板行业")
if firm["ExpertiseIndustryCode"].nunique() != N_INDUSTRIES:
    raise AssertionError(f"行业数是 {firm['ExpertiseIndustryCode'].nunique()}，应为 {N_INDUSTRIES}")

firm["logX"] = np.log1p(firm["X_实质性披露"])
firm["logY"] = np.log1p(firm["Y_象征性披露"])

# %%
# 3. 行业内 z-score。样本标准差与 GI 分布图相同，按公司–年度而不是按配对计算
MEASURES = {
    "X": "X_实质性披露",
    "Y": "Y_象征性披露",
    "logX": "logX",
    "logY": "logY",
}
scale = firm.groupby("ExpertiseIndustryCode", sort=True).agg(
    公司年度数=("X_实质性披露", "size"),
    X均值=("X_实质性披露", "mean"),
    X标准差=("X_实质性披露", "std"),
    Y均值=("Y_象征性披露", "mean"),
    Y标准差=("Y_象征性披露", "std"),
    logX均值=("logX", "mean"),
    logX标准差=("logX", "std"),
    logY均值=("logY", "mean"),
    logY标准差=("logY", "std"),
).reset_index()
if len(scale) != N_INDUSTRIES:
    raise AssertionError(f"行业缩放表有 {len(scale)} 行，应为 {N_INDUSTRIES}")
spread_columns = ["X标准差", "Y标准差", "logX标准差", "logY标准差"]
bad_scale = scale[spread_columns].isna().any(axis=1) | scale[spread_columns].eq(0).any(axis=1)
bad_scale = bad_scale | scale["公司年度数"].lt(2)
if bad_scale.any():
    bad_codes = "、".join(scale.loc[bad_scale, "ExpertiseIndustryCode"].astype(str))
    raise AssertionError(f"这些行业无法做 z-score：{bad_codes}")

scale_index = scale.set_index("ExpertiseIndustryCode")
for label, source in MEASURES.items():
    center = firm["ExpertiseIndustryCode"].map(scale_index[f"{label}均值"])
    spread = firm["ExpertiseIndustryCode"].map(scale_index[f"{label}标准差"])
    firm[f"{label}_z"] = (firm[source] - center) / spread

# %%
# 4. 配对绝对差，并核对它等于条数差的绝对值除以行业标准差
z_columns = [f"{label}_z" for label in MEASURES]
firm_z = firm[FIRM_KEY + COUNT_COLUMNS + ["logX", "logY", *z_columns]]
sample = pairs
for suffix in ("i", "j"):
    renamed = firm_z.rename(
        columns={
            "证券代码": f"证券代码_{suffix}",
            **{column: f"{column}_{suffix}" for column in firm_z.columns if column not in FIRM_KEY},
        }
    )
    sample = sample.merge(renamed, on=["时间", f"证券代码_{suffix}"], how="left", validate="many_to_one")
if len(sample) != N_PAIRS:
    raise AssertionError("合并公司–年度 z-score 后配对数改变")

sample["AbsZ_X"] = (sample["X_z_i"] - sample["X_z_j"]).abs()
sample["AbsZ_Y"] = (sample["Y_z_i"] - sample["Y_z_j"]).abs()
sample["AbsZ_logX"] = (sample["logX_z_i"] - sample["logX_z_j"]).abs()
sample["AbsZ_logY"] = (sample["logY_z_i"] - sample["logY_z_j"]).abs()

check_pairs = [
    ("AbsZ_X", "X_实质性披露", "X标准差"),
    ("AbsZ_Y", "Y_象征性披露", "Y标准差"),
    ("AbsZ_logX", "logX", "logX标准差"),
    ("AbsZ_logY", "logY", "logY标准差"),
]
for outcome, source, spread_name in check_pairs:
    spread = sample["ExpertiseIndustryCode"].map(scale_index[spread_name])
    from_counts = (sample[f"{source}_i"] - sample[f"{source}_j"]).abs() / spread
    gap = (sample[outcome] - from_counts).abs()
    if float(gap.max()) >= GAP_TOLERANCE:
        raise AssertionError(f"{outcome} 与条数差/行业标准差的最大误差是 {float(gap.max())}")

# log(1+条数) 严格递增，两侧条数相等时，原始绝对差和对数绝对差同时为 0。
for raw_name, log_name in (("AbsZ_X", "AbsZ_logX"), ("AbsZ_Y", "AbsZ_logY")):
    if not sample[raw_name].eq(0).equals(sample[log_name].eq(0)):
        raise AssertionError(f"{raw_name} 与 {log_name} 的零值位置不一致")

# %%
# 5. 写出配对因变量和每个行业的缩放参数
for directory in (PAIR_PATH.parent, SCALE_PATH.parent, RAW_FIGURE_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)
sample[PAIR_KEY + OUTCOMES].to_parquet(PAIR_PATH, index=False)
scale.to_csv(SCALE_PATH, index=False, encoding="utf-8-sig")

# %%
# 6. 两张双栏直方图。超出横轴右端的观测不画进柱子，权重仍按全部配对计算
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def draw(axis, values, color, title, xlabel, bins, tail_limit):
    numbers = values.to_numpy(dtype=float)
    axis.hist(
        numbers,
        bins=bins,
        weights=np.full(len(numbers), 1 / len(numbers)),
        color=color,
        edgecolor="white",
        linewidth=0.4,
    )
    mean = float(values.mean())
    median = float(values.median())
    axis.axvline(mean, color="#1f1f1f", linewidth=1.05, label=f"均值 {mean:.3f}")
    axis.axvline(
        median,
        color="#1f1f1f",
        linewidth=1.05,
        linestyle="--",
        label=f"中位数 {median:.3f}",
    )
    zero_share = float(np.mean(numbers == 0))
    tail_share = float(np.mean(numbers > tail_limit))
    axis.set_xlim(bins[0], bins[-1])
    axis.set_xlabel(xlabel)
    axis.set_title(
        f"{title}\n"
        f"n = {len(values):,}；等于 0 占 {zero_share:.1%}；标准差 {float(values.std()):.3f}\n"
        f"超过 {tail_limit:g} 占 {tail_share:.2%}",
        fontsize=11,
    )
    axis.legend(frameon=False, loc="upper right")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _position: f"{value:.0%}"))
    return mean, median, zero_share, tail_share


def draw_pair(path, left, right, bins, tail_limit, bin_width, left_title, right_title, left_label, right_label):
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 5.2), sharex=True, sharey=True)
    left_stats = draw(axes[0], left, "#3d6b8c", left_title, left_label, bins, tail_limit)
    right_stats = draw(axes[1], right, "#c47b4a", right_title, right_label, bins, tail_limit)
    axes[0].set_ylabel(f"观测占比（箱宽 {bin_width:.2f}）")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return left_stats, right_stats


raw_bins = np.linspace(0, 6, 31)
log_bins = np.linspace(0, 4, 41)
raw_stats = draw_pair(
    RAW_FIGURE_PATH,
    sample["AbsZ_X"],
    sample["AbsZ_Y"],
    raw_bins,
    6,
    0.20,
    "实质性披露数量的标准化绝对差",
    "象征性披露数量的标准化绝对差",
    "|Z(X_i) − Z(X_j)|",
    "|Z(Y_i) − Z(Y_j)|",
)
log_stats = draw_pair(
    LOG_FIGURE_PATH,
    sample["AbsZ_logX"],
    sample["AbsZ_logY"],
    log_bins,
    4,
    0.10,
    "实质性披露 log(1+数量) 的标准化绝对差",
    "象征性披露 log(1+数量) 的标准化绝对差",
    "|Z(log(1+X_i)) − Z(log(1+X_j))|",
    "|Z(log(1+Y_i)) − Z(log(1+Y_j))|",
)

print(
    f"pairs={len(sample)} firm_years={len(firm)} industries={len(scale)} "
    f"AbsZ_X_mean={raw_stats[0][0]:.4f} AbsZ_X_median={raw_stats[0][1]:.4f} "
    f"AbsZ_X_zero={raw_stats[0][2]:.4%} AbsZ_X_tail={raw_stats[0][3]:.4%} "
    f"AbsZ_Y_mean={raw_stats[1][0]:.4f} AbsZ_Y_median={raw_stats[1][1]:.4f} "
    f"AbsZ_Y_zero={raw_stats[1][2]:.4%} AbsZ_Y_tail={raw_stats[1][3]:.4%}"
)
print(
    f"AbsZ_logX_mean={log_stats[0][0]:.4f} AbsZ_logX_median={log_stats[0][1]:.4f} "
    f"AbsZ_logX_zero={log_stats[0][2]:.4%} AbsZ_logX_tail={log_stats[0][3]:.4%} "
    f"AbsZ_logY_mean={log_stats[1][0]:.4f} AbsZ_logY_median={log_stats[1][1]:.4f} "
    f"AbsZ_logY_zero={log_stats[1][2]:.4%} AbsZ_logY_tail={log_stats[1][3]:.4%} "
    f"raw_figure={RAW_FIGURE_PATH} log_figure={LOG_FIGURE_PATH}"
)
