from dataset import *


def generate(tr, va):
    """按配对计数降权，在拟合集估计回归与条件频率。iv 将不同症状集映射回逐条记录。"""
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
    for dedup in [0, 1]:
        d = count[group].astype("f") ** -dedup
        c = (g @ d)[v, None]
        freq = (a.T @ d)[:, None]
        for power in [0, 1]:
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
            # Downweight ubiquitous herbs in favor of symptom-specific ones.
            for name, q in [
                ("conditional", (e + 12 * margin) / (c + 12)),
                ("clip", 0.45 * ridge.clip(0, 1) + 0.55 * (e + 12 * margin) / (c + 12)),
                ("backoff", 0.45 * ridge + 0.55 * margin),
                ("freq", margin),
                ("exact", (e + 2 * margin) / (c + 2)),
                ("smooth", (e + 18 * margin) / (c + 18)),
                ("ridge", ridge),
                ("hybrid", 0.45 * ridge + 0.55 * (e + 12 * margin) / (c + 12)),
            ]:
                for penalty in [0, 0.15, -0.15]:
                    yield (
                        f"{name}_{dedup}_{power}_{penalty}",
                        q / (pop + 0.004) ** penalty,
                        iv,
                    )


details = []
ci = []


def evaluate(split, tr, va):
    """EASE 联合重构、消融及固定预测下的配对自助区间。"""
    pair = {}
    # EASE on combined symptom and herb indicators. Herb input is masked at inference.
    A = np.column_stack([X[tr], Y[tr]]).astype(float)
    B = X[va]
    gram = A.T @ A

    def score(mat):
        top = np.argsort(-mat, axis=1, kind="stable")[:, :5]
        truth = Y[va]
        return np.mean(
            2 * np.take_along_axis(truth, top, axis=1).sum(1) / (5 + truth.sum(1))
        )

    values = {}
    for lam in (10, 100, 1000, 3000, 10000, 30000, 100000, 300000, 1000000):
        P = solve(gram + lam * np.eye(len(gram)), np.eye(len(gram)), assume_a="pos")
        values["EASE" + str(lam)] = score(B @ (-P[:390, 390:] / P.diagonal()[390:]))
    keep = [
        "conditional_1_0_0.15",
        "conditional_1_0_0",
        "freq_1_0_0",
        "freq_1_0_0.15",
        "clip_1_0_0.15",
        "hybrid_1_1_0.15",
        "backoff_1_0_0.15",
        "freq_0_0_0",
        "ridge_1_0_0.15",
        "hybrid_0_0_0.15",
        "hybrid_1_0_0",
        "hybrid_1_0_0.15",
        "hybrid_1_0_-0.15",
    ]
    for name, q, iv in generate(tr, va):
        if name in keep:
            values[name] = score(q[iv])
        if name in ("backoff_1_0_0.15", "hybrid_1_0_0.15", "freq_0_0_0"):
            seen = np.isin(idx[va], idx[tr])
            one = X[va].sum(1) == 1
            top = np.argsort(-q, axis=1, kind="stable")[:, :5][iv]
            r = 2 * np.take_along_axis(Y[va], top, axis=1).sum(1) / (5 + Y[va].sum(1))
            pair[name] = r
            for label, mask in [
                ("single", one),
                ("multi_seen", ~one & seen),
                ("multi_new", ~one & ~seen),
            ]:
                details.append([split, name, label, mask.sum(), r[mask].mean()])
    delta = pair["hybrid_1_0_0.15"] - pair["freq_0_0_0"]
    rng = np.random.default_rng(2026)
    boot = np.concatenate(
        [rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)]
    )
    ci.append([split, len(delta), delta.mean(), *np.quantile(boot, [0.025, 0.975])])
    return values


df = pd.DataFrame({k: evaluate(k, *v) for k, v in splits.items()})
df["avg"] = df.mean(axis=1)
print(df.round(6))
df.to_csv(out / "scores.csv")
q, iv = next(
    (q, i)
    for name, q, i in generate(ids, np.arange(n, len(X)))
    if name == "hybrid_1_0_0.15"
)
top = np.argsort(-q, axis=1, kind="stable")[:, :5][iv]
with (out / "Q.csv").open("w", encoding="utf-8-sig", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(["user_id", "item_ids"])
    for uid, row in zip(t.user_id, top):
        w.writerow([uid, json.dumps(row.tolist(), separators=(",", ":"))])
print(hashlib.sha256((out / "Q.csv").read_bytes()).hexdigest())
detail = pd.DataFrame(details, columns=["split", "model", "stratum", "count", "f1"])
detail.to_csv(out / "detail.csv", index=False)
print(detail.groupby(["model", "stratum"]).f1.mean())

pd.DataFrame(ci, columns=["split", "n", "gain", "lower", "upper"]).to_csv(
    out / "intervals.csv", index=False
)


def dist(z):
    return z.sum(0) / z.sum()


print("TV", abs(dist(X[:n]) - dist(X[n:])).sum() / 2)
