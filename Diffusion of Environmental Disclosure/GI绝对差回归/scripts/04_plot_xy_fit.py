"""画出回归样本上 AbsGI 对 SameAF 的散点。

SameAF 只有 0 和 1。散点在两组里各随机抽 10,000 对，并在横轴上轻微错开。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# 0. 路径
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "gi_abs_regression_sample.parquet"
FIGURE_PATH = ROOT / "outputs" / "figures" / "gi_abs_sameaf_fit.png"

# %%
# 1. 读入因变量和自变量
sample = pd.read_parquet(SAMPLE_PATH, columns=["AbsGI", "SameAF"])

# %%
# 2. 各组抽取散点，并在 0 和 1 附近错开，避免点完全叠在一起
drawn = []
for same_value in (0, 1):
    group = sample.loc[sample["SameAF"].eq(same_value), ["AbsGI", "SameAF"]]
    drawn.append(group.sample(n=10000, random_state=20241205))
scatter = pd.concat(drawn, ignore_index=True)
jitter = np.random.default_rng(20241205).uniform(-0.15, 0.15, size=len(scatter))

# %%
# 3. 画散点
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
figure, axis = plt.subplots(figsize=(6.4, 4.6))
axis.scatter(
    scatter["SameAF"].to_numpy(dtype=float) + jitter,
    scatter["AbsGI"],
    s=8,
    alpha=0.18,
    color="#8fa6bf",
    linewidths=0,
    label="散点（各组 10,000 对）",
)
axis.set_xticks([0, 1])
axis.set_xticklabels(["不同所", "同所"])
axis.set_xlim(-0.35, 1.35)
axis.set_ylim(-0.02, 0.88)
axis.set_xlabel("SameAF")
axis.set_ylabel("AbsGI")
axis.set_title("GI绝对差对同所的散点")
axis.legend(frameon=False, loc="upper left")
figure.tight_layout()

# %%
# 4. 保存图片
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(FIGURE_PATH, dpi=160)
plt.close(figure)
print(f"points={len(scatter)} output={FIGURE_PATH}")
