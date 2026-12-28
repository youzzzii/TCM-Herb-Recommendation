import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np, pandas as pd, json, sys
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1] if len(sys.argv) > 1 else "Herb_Recommendation_2026")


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

out = Path(__file__).parent / "results"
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

labels = np.unique(np.packbits(Y.astype("uint8"), axis=1), axis=0, return_inverse=True)[
    1
]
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
