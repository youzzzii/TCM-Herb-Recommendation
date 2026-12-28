from dataset import *


def generate(tr, va):
    a = X[tr]
    y = Y[tr]
    v, iv = np.unique(idx[va], return_inverse=True)
    b = S[v]
    length = b.sum(1)[:, None]
    g = csr_matrix(
        (np.ones(len(tr), "f"), (idx[tr], np.arange(len(tr)))),
        shape=(len(key), len(tr)),
    )
    _, group, count = np.unique(
        np.column_stack((idx[tr], labels[tr])),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    for dedup in [1]:
        d = count[group].astype("f") ** -dedup
        c = (g @ d)[v, None]
        freq = (a.T @ d)[:, None]
        for power in [0]:
            z = y * (d * (11 / (5 + y.sum(1))) ** power)[:, None]
            pop = z.sum(0) / d.sum()
            m = (a.T @ z + 2 * pop) / (freq + 2)
            e = (g @ z)[v]
            margin = b @ m / length
            gram = a.T @ (a * d[:, None])
            avg = (a.T @ d) / d.sum()
            reg = solve(
                gram - d.sum() * np.outer(avg, avg) + 12 * np.eye(390, dtype="f"),
                a.T @ (z - d[:, None] * pop),
                assume_a="pos",
            )
            ridge = pop + (b - avg) @ reg
            emp = np.where(c > 0, e / np.maximum(1, c), margin)
            for k in [0, 0.25, 0.5, 0.75, 1, "auto"]:
                f = (
                    (e + 12 * margin) / (c + 12)
                    if k == "auto"
                    else k * emp + (1 - k) * margin
                )
                scores = (0.45 * ridge + 0.55 * f) / (pop + 0.004) ** 0.15
                top = np.argsort(-scores, axis=1, kind="stable")[:, :5][iv]
                r = (
                    2
                    * np.take_along_axis(Y[va], top, axis=1).sum(1)
                    / (5 + Y[va].sum(1))
                )
                yield k, r, c[iv, 0]


rows = []
for split, (tr, va) in splits.items():
    for k, r, c in generate(tr, va):
        if k == 0:
            orig = r
        assert np.array_equal(orig[c == 0], r[c == 0])
        for group, mask in [
            ("all", c >= 0),
            ("low", (c > 0) & (c <= 12)),
            ("high", c > 12),
            ("zero", c == 0),
        ]:
            rows.append((split, group, k, mask.sum(), r[mask].mean()))
tab = pd.DataFrame(rows, columns=["split", "group", "k", "N", "F1"])
tab.to_csv(out / "alpha.csv", index=False)
df = tab.pivot(index=["group", "k"], columns="split", values="F1")[list(splits)]
df["avg"] = df.mean(axis=1)
print(df)
print(tab[tab.k == 0])
