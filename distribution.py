"""图 7 按记录数计算，TV 距离按全部症状出现次数归一化。"""

from dataset import X, Y, n, s, out, pd

a, b = X[:n], X[n:]
p = a.sum(0) / a.sum()
q = b.sum(0) / b.sum()
rates = pd.DataFrame(
    {
        "症状": s,
        "训练占比": a.mean(0),
        "测试占比": b.mean(0),
        "差值": b.mean(0) - a.mean(0),
    }
)
rates.nlargest(5, "差值").to_csv(out / "fig7.csv", index=False, encoding="utf-8-sig")
print("总变差距离", abs(p - q).sum() / 2, "训练未见药物数", (Y.sum(0) == 0).sum())
