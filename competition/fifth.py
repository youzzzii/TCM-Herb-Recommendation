import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np, pandas as pd, json, sys
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1] if len(sys.argv) > 1 else "input")


def read(name):
    return pd.read_csv(root / "data" / f"{name}.csv")


u = read("user_features")
t = read("test")
y = read("train_interactions")
s = read("symptoms").symptom_name.values
h = read("items").herb_name.values
x = [tuple(json.loads(v)) for v in u.symptom_ids]
n = 27012
Y = np.zeros((n, 805), np.float32)
Y[y.user_id, y.item_id] = 1
X = np.zeros((len(x), 390), np.float32)
for i, j in enumerate(x):
    X[i, list(j)] = 1
from scipy.linalg import solve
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
from sklearn.model_selection import GroupShuffleSplit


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


labels = np.unique(np.packbits(Y.astype("uint8"), axis=1), axis=0, return_inverse=True)[
    1
]


def run():
    ids = np.arange(n)
    splits = {
        k: (np.setdiff1d(ids, a), a)
        for k, a in [
            ("early", ids[:5400]),
            ("middle", ids[10800:16200]),
            ("tail", ids[21600:]),
        ]
    }
    splits["group"] = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026).split(
            ids, groups=labels
        )
    )
    rows = []
    for k, (tr, va) in splits.items():
        ratio = np.clip(
            (X[n:].sum(0) + 4) / (X[tr].sum(0) * len(t) / len(tr) + 4), 0.2, 6
        )
        w = np.exp((X[va] @ np.log(ratio)) / X[va].sum(1) ** 0.5).clip(0.2, 6)
        y = Y[va]
        truth = y * (2 / (5 + y.sum(1)))[:, None]
        for name, q, iv in generate(tr, va):
            top = np.argsort(-q, axis=1, kind="stable")[:, :5][iv]
            r = np.take_along_axis(truth, top, axis=1).sum(1)
            rows.append(
                [
                    k,
                    name,
                    r.mean(),
                    np.average(r, weights=w),
                    r[X[va].sum(1) == 1].mean(),
                ]
            )
        df = pd.DataFrame(rows, columns=["split", "model", "f1", "weighted", "single"])
        df.to_csv(out / "cv.csv", index=False)
        print(
            k,
            df.groupby("model").mean(numeric_only=True).nlargest(6, "weighted"),
            flush=True,
        )


if __name__ == "__main__":
    run()
