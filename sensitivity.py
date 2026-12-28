from dataset import *

rows = []
for split, (tr, va) in splits.items():
    a = X[tr]
    y = Y[tr]
    v, iv = np.unique(idx[va], return_inverse=True)
    b = S[v]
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
    d = count[group].astype("f") ** -1
    c = (g @ d)[v, None]
    freq = (a.T @ d)[:, None]
    z = y * d[:, None]
    pop = z.sum(0) / d.sum()
    margin = b @ ((a.T @ z + 2 * pop) / (freq + 2)) / b.sum(1)[:, None]
    e = (g @ z)[v]
    gram = a.T @ (a * d[:, None])
    avg = (a.T @ d) / d.sum()

    def ridge(l):
        reg = solve(
            gram - d.sum() * np.outer(avg, avg) + l * np.eye(390, dtype="f"),
            a.T @ (z - d[:, None] * pop),
            assume_a="pos",
        )
        return pop + (b - avg) @ reg

    R = {l: ridge(l) for l in [4, 12, 36]}
    base = [12, 12, 0.45, 0.004]
    for i, grid in enumerate(
        [[4, 12, 36], [4, 12, 36], [0.25, 0.45, 0.65], [0.001, 0.004, 0.016]]
    ):
        for value in grid:
            p = base.copy()
            p[i] = value
            l, k, w, eps = p
            mat = (w * R[l] + (1 - w) * (e + k * margin) / (c + k)) / (
                pop + eps
            ) ** 0.15
            top = np.argsort(-mat, axis=1, kind="stable")[:, :5][iv]
            truth = Y[va]
            rows.append(
                [
                    split,
                    ["lambda", "k", "w", "epsilon"][i],
                    value,
                    np.mean(
                        2
                        * np.take_along_axis(truth, top, axis=1).sum(1)
                        / (5 + truth.sum(1))
                    ),
                ]
            )
table = pd.DataFrame(rows, columns=["split", "parameter", "value", "F1"]).pivot(
    index=["parameter", "value"], columns="split", values="F1"
)
table["avg"] = table.mean(axis=1)
table.to_csv(out / "sensitivity.csv")
print(table)
