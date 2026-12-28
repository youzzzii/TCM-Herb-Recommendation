import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
from data3 import *
from scipy.linalg import solve
from scipy.ndimage import uniform_filter1d as avg
from scipy.sparse import csr_matrix
from time import time
import csv, hashlib

sys.path.insert(0, str(root))
from metrics import f1_at_5

out = Path("results")
out.mkdir(exist_ok=True)
assert np.array_equal(u.user_id, np.arange(len(x))) and np.array_equal(
    t.user_id, n + np.arange(len(t))
)
assert (
    list(t.symptom_ids) == list(u.symptom_ids[n:])
    and len(y) == Y.sum() == 175943
    and y.duplicated().sum() == 0
)
assert np.array_equal(read("items").item_id, np.arange(805))
assert np.array_equal(read("symptoms").symptom_id, np.arange(390))
assert all(len(set(i)) == len(i) for i in x)
key, idx = np.unique([" ".join(map(str, sorted(i))) for i in x], return_inverse=True)
S = np.array([X[i] for i in np.unique(idx, return_index=True)[1]])


def kernel(tr, va):
    T, g = np.unique(idx[tr], return_inverse=True)
    V, iv = np.unique(idx[va], return_inverse=True)
    G = csr_matrix((np.ones(len(tr), "f"), (g, np.arange(len(tr)))))
    c = np.bincount(g).astype("f")
    z = G @ (Y[tr] * (2 / (5 + Y[tr].sum(1)))[:, None])
    pop = z.sum(0) / len(tr)

    def K(a, b):
        m = a @ b.T
        return 0.3 * m + 0.7 * (m / np.sqrt(a.sum(1)[:, None] * b.sum(1))) ** 3 + 0.1

    a = S[T]
    b = S[V]
    k = K(a, a)
    k.flat[:: len(k) + 1] += 15 / c
    pred = K(b, a) @ solve(k, z / c[:, None] - pop, assume_a="pos") + pop
    margin = (a.T @ z + 2 * pop) / ((a.T @ c)[:, None] + 2)
    j = np.full(len(key), -1)
    j[T] = np.arange(len(T))
    q = j[V]
    exact = (z[q] * (q >= 0)[:, None] + 8 * (b @ margin) / b.sum(1)[:, None]) / (
        c[q, None] * (q >= 0)[:, None] + 8
    )
    return (0.65 * pred + 0.35 * exact)[iv]


def smooth(a, w):
    return avg(a, w, axis=0, mode="nearest")


def features(tr, va):
    a = X[tr]
    b = X[va]
    y = Y[tr]
    rw = 11 / (5 + y.sum(1))
    Z = y * rw[:, None]
    pop = Z.mean(0)
    # Estimate association after reducing herbs concentrated in narrow runs.
    freq = smooth(y, 31)
    burst = np.clip((freq - pop - 0.15) / 0.55, 0, 1)
    zd = Z * (1 - 0.8 * burst)
    pd = zd.mean(0)
    m = (a.T @ zd + 6 * pd) / (a.sum(0)[:, None] + 6)
    mar = b @ m / b.sum(1)[:, None]
    evidence = np.log((m + 0.002) / (pd + 0.002))
    bay = pd * np.exp(np.clip(b @ evidence / np.sqrt(b.sum(1)[:, None]), -5, 3))
    base = kernel(tr, va) * 5.5
    mix = 0.5 * base + 0.32 * mar + 0.18 * bay
    # Evidence for herbs that co-occur with a whole neighborhood.
    ev = (a.T @ y + 15 * y.mean(0)) / (a.sum(0)[:, None] + 15)
    log = np.log((ev + 0.002) / (y.mean(0) + 0.002))
    obs = b @ log / b.sum(1)[:, None]
    obs -= (a.mean(0) @ log) / a.sum(1).mean()
    ctx = sum(smooth(obs, w) for w in (5, 15, 41)) / 3
    return base, mix, mar, bay, ctx, obs, pop


def rank(z):
    return np.argsort(-z, axis=1, kind="stable")[:, :5]


def score(z, va):
    top = rank(z)
    a = Y[va]
    r = 2 * np.take_along_axis(a, top, axis=1).sum(1) / (5 + a.sum(1))
    return r


def candidates(F):
    base, mix, mar, bay, ctx, obs, pop = F
    yield "A", base
    yield "mix", mix
    yield "mar", mar
    yield "bay", bay
    for w in [3, 9, 25, 65]:
        for v in [0.15, 0.35, 0.6]:
            yield f"avg{w}_{v}", (1 - v) * mix + v * smooth(mix, w)
    for strength in [0.25, 0.5, 1, 1.5, 2]:
        for mode, z in [("A", base), ("mix", mix)]:
            yield f"{mode}_ctx{strength}", z * np.exp(strength * ctx.clip(-1, 1.5))
    for e in [-0.2, -0.1, 0.1, 0.2]:
        yield f"pop{e}", mix * (pop + 0.001) ** e


if __name__ == "__main__":
    np.savez("testF.npz", *features(np.arange(n), order))
