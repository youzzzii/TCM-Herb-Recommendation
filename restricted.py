from dataset import *

scores = {}
for name, (tr, va) in splits.items():
    a = X[tr].astype(float)
    g = a.T @ a
    z = a.T @ Y[tr]
    scores[name] = {}
    for k in (10, 100, 1000, 3000, 10000, 30000, 100000, 300000, 1000000):
        b = solve(g + k * np.eye(390), z, assume_a="pos")
        top = np.argsort(-(X[va] @ b), axis=1, kind="stable")[:, :5]
        scores[name][k] = np.mean(
            2 * np.take_along_axis(Y[va], top, axis=1).sum(1) / (5 + Y[va].sum(1))
        )
df = pd.DataFrame(scores)
df["avg"] = df.mean(axis=1)
df.to_csv(out / "restricted.csv")
print(df)
