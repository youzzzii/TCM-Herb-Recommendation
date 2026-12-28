from rerank import *


def write(lab, top5):
    path = out / f"submission_{lab}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["user_id", "item_ids"])
        for uid, row in zip(t.user_id, top5):
            w.writerow([uid, json.dumps(row.tolist(), separators=(",", ":"))])
    df = pd.read_csv(path)
    assert df.user_id.equals(t.user_id)
    arr = np.array(list(map(json.loads, df.item_ids)))
    assert (
        np.array_equal(arr, top5)
        and arr.shape == (6753, 5)
        and arr.min() >= 0
        and arr.max() < 805
        and (np.diff(np.sort(arr), axis=1) > 0).all()
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


from step import load, replace

assert (
    hashlib.sha256(Path("results/submission_V.csv").read_bytes()).hexdigest()
    == "135ab5e8f51ac8a71881442ab48619f0399f07a1903ab0e4126d65def629dc85"
)
z, v = load()
last = set()
for k in [34, 45]:
    pred, i = replace(v, z, k)
    assert last <= set(i)
    last = set(i)
    assert (
        np.sum(pred != v) == k
        and sum(len(set(a) - set(b)) for a, b in zip(pred, v)) == k
    )
    print(k, write(f"W{k}", pred))


def read_top(k):
    return np.array(
        [json.loads(r) for r in pd.read_csv(out / f"submission_W{k}.csv").item_ids]
    )


a, b = read_top(34), read_top(45)
assert (a != b).sum() == 11 and (a != b).sum(1).max() == 1
