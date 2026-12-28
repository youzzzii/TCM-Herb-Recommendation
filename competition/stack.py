from run import *
from sklearn.ensemble import HistGradientBoostingRegressor


def make(tr, va, F):
    base, mix, mar, bay, ctx, obs, pop = F
    b = X[va]
    a = X[tr]
    y = Y[tr]
    cand = np.argsort(-(mix + 0.03) * np.exp(ctx.clip(-1, 2)), axis=1, kind="stable")[
        :, :36
    ]
    i = np.arange(len(b))[:, None]

    def get(z):
        return z[i, cand]

    cols = [get(z) for z in F[:-1]] + [pop[cand]]
    cols += [
        np.broadcast_to(z[:, None], cand.shape)
        for z in [
            b.sum(1),
            np.bincount(idx[tr], minlength=len(key))[idx[va]],
            (b @ a.sum(0)) / b.sum(1),
            base.max(1),
        ]
    ]
    for w in [3, 7, 17, 41, 91, 181]:
        for z in [obs, mix]:
            cols.append(get(smooth(z, w)))
        cols.append(np.broadcast_to((smooth(b, w) * b).sum(1)[:, None], cand.shape))
        if w in [17, 41, 91]:
            z = smooth(obs, w)
            cols.append(get(z) - z.max(1)[:, None])
            cols.append(np.broadcast_to(z.max(1)[:, None], cand.shape))
    # local association between herb pairs as features
    joint = y.T @ y
    assoc = (joint + 10 * y.mean(0)) / (y.sum(0)[:, None] + 10)
    for w in [1, 15, 61]:
        m = smooth(mix, w) if w > 1 else mix
        q = m / (m.sum(1)[:, None] + 1e-6)
        cols.append(get(q @ assoc))
        cols.append(get(q @ assoc.T))
    for w in [11, 51]:
        r = smooth(y, w)
        cols.extend([r.max(0)[cand], (r > 0.6).mean(0)[cand]])
    return np.stack(cols, axis=-1).reshape(cand.size, -1).astype("f"), cand


def model(A, B):
    return HistGradientBoostingRegressor(
        max_iter=105,
        learning_rate=0.075,
        max_leaf_nodes=15,
        min_samples_leaf=120,
        l2_regularization=2,
        early_stopping=False,
        random_state=2026,
    ).fit(np.vstack(A), np.concatenate(B))


def predict(M, D, c):
    z = np.zeros((len(c), 805), "f")
    np.put_along_axis(z, c, M.predict(D).reshape(c.shape), axis=1)
    return z


if __name__ == "__main__":
    A = []
    B = []
    rows = []
    for j in [8100, 12600, 17100, 21600, n]:
        va = np.arange(j, j + 4500 if j < 21600 else n) if j < n else order
        tr = np.arange(j)
        F = features(tr, va) if j < n else list(np.load("testF.npz").values())
        D, c = make(tr, va, F)
        print("features", j, D.shape, flush=True)
        if j >= 17100:
            z = predict(model(A, B), D, c)
            if j < n:
                np.save(f"valid{j}.npy", z)
            if j == n:
                np.save("stack.npy", z)
                break
            for name, l in [
                ("A", F[0]),
                ("mix_ctx1", F[1] * np.exp(F[4].clip(-1, 1.5))),
                ("stack", z),
                ("blend", 0.7 * z + 0.3 * F[1] * np.exp(F[4].clip(-1, 1.5))),
                (
                    "shuffle_control",
                    F[1]
                    * np.exp(np.random.default_rng(1).permutation(F[4]).clip(-1, 1.5)),
                ),
            ]:
                r = score(l, va)
                rows.append(
                    [
                        j,
                        name,
                        r.mean(),
                        *np.array([v.mean() for v in np.array_split(r, 10)]),
                    ]
                )
                print(name, r.mean(), flush=True)
            pd.DataFrame(
                rows, columns=["start", "model", "f1"] + list(range(10))
            ).to_csv(out / "forward.csv", index=False)
        A.append(D)
        B.append(
            (
                np.take_along_axis(Y[va], c, axis=1) * 11 / (5 + Y[va].sum(1)[:, None])
            ).ravel()
        )
