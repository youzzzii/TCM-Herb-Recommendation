"""将分次实验结果转换为论文表 1—4。仅汇总所选目录，不混入其他运行的结果。"""

from pathlib import Path
import pandas as pd
import sys

folder = Path(sys.argv[1])
splits = ["early", "middle", "tail", "group"]


def save(i, frame):
    frame.rename(
        columns=dict(
            zip(splits + ["avg"], ["前段", "中段", "尾段", "处方分组", "均值"])
        )
    ).to_csv(folder / f"table{i}.csv", encoding="utf-8-sig", float_format="%.5f")


def read(name):
    return pd.read_csv(folder / (name + ".csv"))


scores = read("scores").set_index("Unnamed: 0")
r = read("restricted").set_index("Unnamed: 0")
rows = {}
for name, key in zip(
    ["单症状·等权", "单症状·降权", "单症状·匹配", "仅条件频率·匹配", "仅回归·匹配"],
    [
        "freq_0_0_0",
        "freq_1_0_0",
        "freq_1_0_0.15",
        "conditional_1_0_0.15",
        "ridge_1_0_0.15",
    ],
):
    rows[name] = scores.loc[key]
if (folder.name == "reference" or "--tower" in sys.argv) and all(
    (folder / (s + ".csv")).exists() for s in splits
):
    t = pd.Series({s: read(s).set_index("group").loc["all", "f1"] for s in splits})
    t["avg"] = t.mean()
    rows["课程双塔"] = t
else:
    print("未重训双塔，本次表 1 不含该行。")
rows["EASE 适配版"] = scores.loc["EASE100000"]
rows["仅症状重构"] = r.loc[100]
for name, key in zip(
    ["移除组合计数", "取消重复降权", "取消流行度校正", "完整融合模型"],
    ["backoff_1_0_0.15", "hybrid_0_0_0.15", "hybrid_1_0_0", "hybrid_1_0_0.15"],
):
    rows[name] = scores.loc[key]
save(1, pd.DataFrame(rows).T.rename_axis("方法"))
d = read("detail")
counts = d.pivot_table(
    index="stratum", columns="split", values="count", aggfunc="first"
)[splits]
means = d.pivot_table(index="stratum", columns="model", values="f1")[
    ["freq_0_0_0", "backoff_1_0_0.15", "hybrid_1_0_0.15"]
]
means.columns = ["等权频率", "移除组合计数", "融合模型"]
df = counts.join(means).loc[["single", "multi_new", "multi_seen"]]
df.index = ["单症状", "多症状，未见", "多症状，已见"]
save(2, df.rename_axis("症状集合"))
s = read("sensitivity").set_index(["parameter", "value"])
for g in ["-0.15", "0", "0.15"]:
    s.loc[("gamma", float(g)), :] = scores.loc["hybrid_1_0_" + g, s.columns].values
save(3, s.sort_index()[splits + ["avg"]])
z = read("alpha").pivot(index=["group", "k"], columns="split", values="F1")[splits]
z["avg"] = z.mean(axis=1)
save(4, z.loc["all"].rename_axis("组合权重"))
save("_fig5", z.loc[["low", "high"]])
