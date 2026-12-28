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
if __name__ == "__main__":
    for j in list(range(0, n, 1500)) + [27012, 28512, 30012, 31512, 33012]:
        z = X[j : j + 1500]
        a = Y[j : j + 1500]
        print(
            j,
            round(z.sum(1).mean(), 2),
            "".join(s[z.sum(0).argsort()[::-1][:7]]),
            round(a.sum(1).mean(), 2) if len(a) else "",
            "".join(h[a.sum(0).argsort()[::-1][:13]]) if len(a) else "",
            round(np.mean((z[:-1] * z[1:]).sum(1) > 0), 3),
        )
    for i in (
        list(range(26988, n)) + list(range(27012, 27022)) + list(range(33755, 33765))
    ):
        print(i, "".join(s[list(x[i])]), "".join(h[Y[i] > 0]) if i < n else "")
import random

p = np.arange(len(t))
random.Random(2022).shuffle(p)
order = n + np.argsort(p)
