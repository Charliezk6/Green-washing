"""画出回归样本上 GI 与 |GI(i,t) - GI(j,t)| 的分布。

GI 是公司–年度的实质性披露占比。这里取进入最终配对的公司–年度，
每家公司每年只计一次。绝对差是配对层面的 AbsGI。

第二张图把这两个变量分别做行业内 z-score。行业是 ExpertiseIndustryCode，
2021–2024 年合在同一行业里计算均值和样本标准差。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# 0. 路径
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
FIGURE_PATH = ROOT / "outputs" / "figures" / "gi_and_absdiff_distribution.png"
ZSCORE_FIGURE_PATH = ROOT / "outputs" / "figures" / "gi_and_absdiff_zscore_distribution.png"

# %%
# 1. 公司–年度 GI，以及配对绝对差
sample = pd.read_parquet(
    SAMPLE_PATH,
    columns=["时间", "ExpertiseIndustryCode", "证券代码_i", "证券代码_j", "GI_i", "GI_j", "AbsGI"],
)
gi_i = sample[["证券代码_i", "时间", "ExpertiseIndustryCode", "GI_i"]].rename(
    columns={"证券代码_i": "证券代码", "GI_i": "GI"}
)
gi_j = sample[["证券代码_j", "时间", "ExpertiseIndustryCode", "GI_j"]].rename(
    columns={"证券代码_j": "证券代码", "GI_j": "GI"}
)
gi = (
    pd.concat([gi_i, gi_j], ignore_index=True)
    .drop_duplicates(["证券代码", "时间"])
)
abs_gi = sample["AbsGI"]

# %%
# 2. 同一组箱宽的直方图，纵轴是该箱内观测占比
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
bins = np.linspace(0, 1, 51)
figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.6), sharex=True, sharey=True)


def draw(axis, values, color, title, xlabel):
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
    axis.set_xlim(0, 1)
    axis.set_xlabel(xlabel)
    axis.set_title(
        f"{title}\nn = {len(values):,}；等于 0 占 {zero_share:.1%}；标准差 {float(values.std()):.3f}",
        fontsize=11,
    )
    axis.legend(frameon=False, loc="upper right")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _position: f"{value:.0%}"))


draw(axes[0], gi["GI"], "#3d6b8c", "公司–年度 GI", "GI")
draw(
    axes[1],
    abs_gi,
    "#c47b4a",
    "配对绝对差 |GI(i,t) − GI(j,t)|",
    "|GI(i,t) − GI(j,t)|",
)
axes[0].set_ylabel("观测占比（箱宽 0.02）")
figure.tight_layout()

# %%
# 3. 保存图片
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(FIGURE_PATH, dpi=160)
plt.close(figure)
print(
    f"firm_years={len(gi)} pairs={len(abs_gi)} "
    f"GI_mean={float(gi['GI'].mean()):.4f} "
    f"AbsGI_mean={float(abs_gi.mean()):.4f} "
    f"output={FIGURE_PATH}"
)

# %%
# 4. 行业内 z-score：减去该行业均值，再除以该行业样本标准差
def within_industry_z(values, industry):
    frame = pd.DataFrame({"value": values.to_numpy(dtype=float), "industry": industry.to_numpy()})
    summary = frame.groupby("industry")["value"].agg(mean="mean", std="std")
    if summary["std"].isna().any() or summary["std"].eq(0).any():
        raise AssertionError("有行业的标准差为 0，无法做 z-score")
    center = frame["industry"].map(summary["mean"])
    scale = frame["industry"].map(summary["std"])
    return (frame["value"] - center) / scale


gi_z = within_industry_z(gi["GI"], gi["ExpertiseIndustryCode"])
abs_z = within_industry_z(sample["AbsGI"], sample["ExpertiseIndustryCode"])

# %%
# 5. z-score 分布。两图共用箱宽，便于比较偏态
z_bins = np.linspace(-2.0, 4.6, 34)
z_figure, z_axes = plt.subplots(1, 2, figsize=(9.8, 4.6), sharex=True, sharey=True)


def draw_z(axis, values, color, title, xlabel):
    numbers = values.to_numpy(dtype=float)
    axis.hist(
        numbers,
        bins=z_bins,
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
    axis.set_xlim(z_bins[0], z_bins[-1])
    axis.set_xlabel(xlabel)
    axis.set_title(
        f"{title}\nn = {len(values):,}；标准差 {float(values.std()):.3f}",
        fontsize=11,
    )
    axis.legend(frameon=False, loc="upper right")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _position: f"{value:.0%}"))


draw_z(z_axes[0], gi_z, "#3d6b8c", "公司–年度 GI 的行业内 z-score", "GI 的行业内 z-score")
draw_z(
    z_axes[1],
    abs_z,
    "#c47b4a",
    "绝对差的行业内 z-score",
    "|GI(i,t) − GI(j,t)| 的行业内 z-score",
)
z_axes[0].set_ylabel("观测占比（箱宽 0.20）")
z_figure.tight_layout()
z_figure.savefig(ZSCORE_FIGURE_PATH, dpi=160)
plt.close(z_figure)
print(
    f"GI_z_median={float(gi_z.median()):.4f} "
    f"Abs_z_median={float(abs_z.median()):.4f} "
    f"output={ZSCORE_FIGURE_PATH}"
)
