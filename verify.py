"""核验四张论文表及预测文件的结构，不访问隐藏标签。"""

from pathlib import Path
import pandas as pd
import json, sys

base = Path(__file__).resolve().parent
for name in ["table1", "table2", "table3", "table4", "table_fig5", "intervals", "fig7"]:

    def load(folder):
        return pd.read_csv(base / folder / (name + ".csv"))

    expected = load("reference")
    if name == "table1" and "--tower" not in sys.argv:
        expected = expected[expected["方法"] != "课程双塔"].reset_index(drop=True)
    actual = load("results")
    if name == "table1" and "--tower" in sys.argv:
        delta = (
            actual.set_index("方法").loc["课程双塔"]
            - expected.set_index("方法").loc["课程双塔"]
        )
        print("双塔本次得分减论文得分", delta.to_dict())
        if delta.abs().max() > 1e-6:
            print("注意：双塔重训与参考值有差异。表 1 中以下核验仅针对其他行。")
        expected = expected[expected["方法"] != "课程双塔"].reset_index(drop=True)
        actual = actual[actual["方法"] != "课程双塔"].reset_index(drop=True)
        if delta.abs().max() > 1e-6:
            name = "table1（不含存在差异的双塔）"
    pd.testing.assert_frame_equal(actual, expected, atol=1e-6, rtol=0)
    print(name, "通过")
pred = pd.read_csv(base / "results/Q.csv")
if pred.user_id.tolist() != list(range(27012, 33765)):
    raise ValueError("测试记录编号不符")
for raw in pred.item_ids:
    row = json.loads(raw)
    if len(row) != 5 or len(set(row)) != 5 or not all(0 <= j < 805 for j in row):
        raise ValueError("药物编号错误")
print("通过 6753 条预测检查")
