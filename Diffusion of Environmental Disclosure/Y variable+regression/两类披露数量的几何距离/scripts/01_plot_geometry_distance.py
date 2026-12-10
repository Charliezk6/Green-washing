"""画出两类披露数量标准化绝对差的几何距离分布。

配对和行业内 z-score 沿用“两类披露数量标准化的绝对值差”。
几何距离是这两条绝对差的斜边：

    DistZ = sqrt(AbsZ_X^2 + AbsZ_Y^2)
    DistZ_log = sqrt(AbsZ_logX^2 + AbsZ_logY^2)

原始条数和 log(1+条数) 各画一张单栏直方图。横轴右端取不小于
99% 分位数的最小 0.5 倍数，使右尾不超过 1%；箱宽在 0.01 的
倍数里选取，使柱子落在 30 到 40 根。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# 0. 路径和预期样本量
ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = (
    ROOT.parents[0]
    / "两类披露数量标准化的绝对值差"
    / "data"
    / "count_abs_z_pairs.parquet"
)
PAIR_PATH = ROOT / "data" / "geometry_distance_pairs.parquet"
RAW_FIGURE_PATH = ROOT / "outputs" / "figures" / "geometry_distance_distribution.png"
LOG_FIGURE_PATH = ROOT / "outputs" / "figures" / "geometry_log_distance_distribution.png"

PAIR_KEY = ["时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j"]
SOURCE_OUTCOMES = ["AbsZ_X", "AbsZ_Y", "AbsZ_logX", "AbsZ_logY"]
OUTCOMES = ["DistZ", "DistZ_log"]
N_PAIRS = 1_467_029
GAP_TOLERANCE = 1e-8
MAX_TAIL = 0.01

# %%
# 1. 读入已经算好的标准化绝对差
pairs = pd.read_parquet(SOURCE_PATH, columns=PAIR_KEY + SOURCE_OUTCOMES)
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
if pairs[SOURCE_OUTCOMES].isna().any().any():
    raise AssertionError("标准化绝对差存在缺失")
if pairs[SOURCE_OUTCOMES].lt(0).any().any():
    raise AssertionError("标准化绝对差出现负数")

# %%
# 2. 几何距离，并核对它就是两条绝对差的斜边
def euclidean(left, right):
    return np.sqrt(np.square(left) + np.square(right))


pairs["DistZ"] = euclidean(pairs["AbsZ_X"], pairs["AbsZ_Y"])
pairs["DistZ_log"] = euclidean(pairs["AbsZ_logX"], pairs["AbsZ_logY"])


def check_distance(distance, left, right, name):
    reference = np.hypot(left.to_numpy(dtype=float), right.to_numpy(dtype=float))
    gap = np.abs(distance.to_numpy(dtype=float) - reference)
    if float(gap.max()) >= GAP_TOLERANCE:
        raise AssertionError(f"{name} 与斜边的最大误差是 {float(gap.max())}")
    values = distance.to_numpy(dtype=float)
    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    if np.any(values + GAP_TOLERANCE < left_values) or np.any(values + GAP_TOLERANCE < right_values):
        raise AssertionError(f"{name} 小于其中一条绝对差")
    if np.any(values > left_values + right_values + GAP_TOLERANCE):
        raise AssertionError(f"{name} 大于两条绝对差之和")
    both_zero = left.eq(0) & right.eq(0)
    if not distance.eq(0).equals(both_zero):
        raise AssertionError(f"{name} 的零值与两条绝对差同时为零的位置不一致")


check_distance(pairs["DistZ"], pairs["AbsZ_X"], pairs["AbsZ_Y"], "DistZ")
check_distance(pairs["DistZ_log"], pairs["AbsZ_logX"], pairs["AbsZ_logY"], "DistZ_log")
if not pairs["DistZ"].eq(0).equals(pairs["DistZ_log"].eq(0)):
    raise AssertionError("DistZ 与 DistZ_log 的零值位置不一致")

# %%
# 3. 写出配对几何距离
for directory in (PAIR_PATH.parent, RAW_FIGURE_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)
pairs[PAIR_KEY + OUTCOMES].to_parquet(PAIR_PATH, index=False)

# %%
# 4. 按分位数定横轴。右端是 0.5 的倍数，右尾不超过 1%
def axis_limit(values):
    quantile = float(np.quantile(values.to_numpy(dtype=float), 1 - MAX_TAIL))
    limit = float(np.ceil((quantile - 1e-12) * 2) / 2)
    if limit <= 0:
        limit = 0.5
    while float(np.mean(values.to_numpy(dtype=float) > limit)) > MAX_TAIL:
        limit += 0.5
    return limit


def bin_edges(limit):
    candidates = []
    for n_bins in range(30, 41):
        width = limit / n_bins
        hundredths = width * 100
        if abs(hundredths - round(hundredths)) > 1e-8:
            continue
        on_five = round(hundredths) % 5 == 0
        candidates.append((0 if on_five else 1, abs(n_bins - 35), n_bins, width))
    if not candidates:
        raise AssertionError(f"横轴右端 {limit:g} 无法分成 30 到 40 根箱宽为 0.01 倍数的柱子")
    _, _, n_bins, width = sorted(candidates)[0]
    return np.linspace(0, limit, n_bins + 1), width


# %%
# 5. 两张单栏直方图。超出横轴右端的观测不画进柱子，权重仍按全部配对计算
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def draw(path, values, color, title, xlabel):
    numbers = values.to_numpy(dtype=float)
    limit = axis_limit(values)
    bins, width = bin_edges(limit)
    figure, axis = plt.subplots(figsize=(6.8, 5.4))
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
    tail_share = float(np.mean(numbers > limit))
    axis.set_xlim(bins[0], bins[-1])
    axis.set_xlabel(xlabel)
    axis.set_ylabel(f"观测占比（箱宽 {width:.2f}）")
    axis.set_title(
        f"{title}\n"
        f"n = {len(values):,}；等于 0 占 {zero_share:.1%}；标准差 {float(values.std()):.3f}\n"
        f"超过 {limit:g} 占 {tail_share:.2%}",
        fontsize=11,
    )
    axis.legend(frameon=False, loc="upper right")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _position: f"{value:.0%}"))
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    quantiles = np.quantile(numbers, [0.5, 0.9, 0.95, 0.99, 0.995])
    return {
        "mean": mean,
        "median": median,
        "std": float(values.std()),
        "zero_share": zero_share,
        "tail_share": tail_share,
        "limit": limit,
        "width": width,
        "n_bins": len(bins) - 1,
        "p90": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "p99": float(quantiles[3]),
        "p995": float(quantiles[4]),
        "max": float(numbers.max()),
    }


raw_stats = draw(
    RAW_FIGURE_PATH,
    pairs["DistZ"],
    "#3d6b8c",
    "实质性与象征性披露数量的几何距离",
    r"$\sqrt{(Z(X_i)-Z(X_j))^2 + (Z(Y_i)-Z(Y_j))^2}$",
)
log_stats = draw(
    LOG_FIGURE_PATH,
    pairs["DistZ_log"],
    "#c47b4a",
    "log(1+数量) 的几何距离",
    r"$\sqrt{(Z(\log(1+X_i))-Z(\log(1+X_j)))^2 + (Z(\log(1+Y_i))-Z(\log(1+Y_j)))^2}$",
)


def format_stats(name, stats):
    return (
        f"{name}_mean={stats['mean']:.4f} {name}_median={stats['median']:.4f} "
        f"{name}_std={stats['std']:.4f} {name}_zero={stats['zero_share']:.4%} "
        f"{name}_tail={stats['tail_share']:.4%} {name}_limit={stats['limit']:.2f} "
        f"{name}_width={stats['width']:.2f} {name}_bins={stats['n_bins']} "
        f"{name}_p90={stats['p90']:.4f} {name}_p95={stats['p95']:.4f} "
        f"{name}_p99={stats['p99']:.4f} {name}_p995={stats['p995']:.4f} "
        f"{name}_max={stats['max']:.4f}"
    )


print(f"pairs={len(pairs)} zero_pairs={int(pairs['DistZ'].eq(0).sum())}")
print(format_stats("DistZ", raw_stats))
print(format_stats("DistZ_log", log_stats))
print(f"raw_figure={RAW_FIGURE_PATH}")
print(f"log_figure={LOG_FIGURE_PATH}")
