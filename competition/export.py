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


data = np.load("cache.npz")
F = [data[f"arr_{j}"] for j in range(3)]
p = data["p"]
Q = F[0][p, :5]
assert (
    write("Q", Q) == "d6aad205047ae1cfd63064f57e7774b6ba6505b6fa1090000d0ac7a78b35d6fa"
)
V = choose(F, 0.5, 0.3, 4)[p]
assert np.array_equal(V[:, :4], Q[:, :4])
print(write("V", V), np.sum(V[:, 4] != Q[:, 4]))
