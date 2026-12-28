from fifth import *
from scipy.ndimage import uniform_filter1d
import random


def prep(tr, va):
    q, iv = next((q, i) for name, q, i in generate(tr, va) if name == "hybrid_1_0_0.15")
    q = q[iv]
    r = np.argsort(-q, axis=1, kind="stable")[:, :18]
    a = X[tr]
    b = X[va]
    y = Y[tr]
    mu = y.mean(0)
    lift = np.log(
        ((a.T @ y + 15 * mu) / (a.sum(0)[:, None] + 15) + 0.002) / (mu + 0.002)
    )
    obs = b @ lift / b.sum(1)[:, None] - a.mean(0) @ lift / a.sum(1).mean()

    def neighbors(w):
        return (uniform_filter1d(obs, w, axis=0, mode="reflect") * w - obs) / (w - 1)

    context = sum(neighbors(w) for w in [5, 15, 41]) / 3
    return (
        r,
        np.take_along_axis(q, r, axis=1),
        np.take_along_axis(context, r, axis=1).clip(-1, 1.5),
    )


def choose(F, alpha, limit, keep):
    r, q, c = F
    z = q * np.exp(alpha * c)
    z[q < q[:, 4:5] * (1 - limit)] = -1
    z[:, :keep] = 100 - np.arange(keep)
    return np.take_along_axis(r, np.argsort(-z, axis=1, kind="stable")[:, :5], 1)


def run():
    rows = []
    for j in [8100, 12600, 17100, 21600, n]:
        if j == n:
            p = np.arange(len(t))
            random.Random(2022).shuffle(p)
            va = n + np.argsort(p)
        else:
            va = np.arange(j, j + 4500 if j < 21600 else n)
        F = prep(np.arange(j), va)
        orig = F[0][:, :5]
        if j == n:
            np.savez("cache.npz", *F, p=p)
        for keep in [4, 3]:
            for alpha in [0.25, 0.5, 0.75, 1, 1.5]:
                for limit in [0.1, 0.2, 0.3, 0.5]:
                    pred = choose(F, alpha, limit, keep)
                    diff = np.any(np.sort(pred, 1) != np.sort(orig, 1), 1)
                    if j < n:

                        def val(r):
                            return (
                                2
                                * np.take_along_axis(Y[va], r, 1).sum(1)
                                / (5 + Y[va].sum(1))
                            )

                        base = val(orig)
                        score = val(pred)
                        delta = score - base
                        rows.append(
                            [
                                j,
                                keep,
                                alpha,
                                limit,
                                len(va),
                                diff.sum(),
                                base.mean(),
                                score.mean(),
                                delta.mean(),
                            ]
                        )
                    else:
                        rows.append(
                            [
                                j,
                                keep,
                                alpha,
                                limit,
                                len(va),
                                diff.sum(),
                                None,
                                None,
                                None,
                            ]
                        )
        pd.DataFrame(
            rows,
            columns=[
                "start",
                "keep",
                "alpha",
                "limit",
                "n",
                "changed",
                "Q",
                "F1",
                "gain",
            ],
        ).to_csv(out / "grid.csv", index=False)
        print(j, flush=True)


if __name__ == "__main__":
    run()
