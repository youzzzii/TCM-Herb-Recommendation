from rerank import *


def options(z, v):
    i = np.arange(len(v))
    old = z[i[:, None], v]
    w = z.copy()
    w[i[:, None], v] = -1
    add = w.argmax(1)
    drop = old.argmin(1)
    gain = w[i, add] - old.min(1)
    return gain, add, drop


def replace(v, z, k):
    gain, add, drop = options(z, v)
    ix = np.argsort(-gain, kind="stable")[:k]
    pred = v.copy()
    pred[ix, drop[ix]] = add[ix]
    return pred, ix


def load():
    p = np.arange(len(t))
    random.Random(2022).shuffle(p)
    z = np.load("stack.npy")[p]
    v = np.array(
        [json.loads(i) for i in pd.read_csv("results/submission_V.csv").item_ids]
    )
    return z, v


if __name__ == "__main__":
    for j, end in [(17100, 21600), (21600, n)]:
        va = np.arange(j, end)
        F = prep(np.arange(j), va)
        v = choose(F, 0.5, 0.3, 4)
        z = np.load(f"valid{j}.npy")
        for k in [20, 40, 60, 80, 100]:
            pred, ix = replace(v, z, k)

            def f(a):
                return (
                    2 * np.take_along_axis(Y[va], a, 1).sum(1) / (5 + Y[va].sum(1))
                ).mean()

            print(j, k, f(pred) - f(v), flush=True)
