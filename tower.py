"""在共同划分上重训课程双塔。只从官方目录导入模型与特征接口。"""

import sys, subprocess

# 每次划分启动独立解释器，避免沿用上一轮训练的进程状态。
if len(sys.argv) < 3:
    for split in ("early", "middle", "tail", "group"):
        subprocess.run(
            [
                sys.executable,
                __file__,
                sys.argv[1] if len(sys.argv) > 1 else "Herb_Recommendation_2026",
                split,
            ],
            check=True,
        )
    sys.exit(0)
if sys.argv[2] not in {"early", "middle", "tail", "group"}:
    sys.exit("未知划分")

from dataset import root, splits, X, idx, np, pd, out
import random
import torch
from baseline import recommend
from data import load_data, load_name_vectors, pad_symptoms, make_labels
from model import HerbRecommender
from metrics import f1_at_5

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
features, truth, _, herbs, symptoms = load_data(root / "data")


def fit(tr, va):
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    ids = sorted(map(int, tr))
    symptoms_train = pad_symptoms(features, ids, "cpu")

    def vectors(kind, names):
        return load_name_vectors(
            root / "features" / f"{kind}_bge.npz",
            names,
            "item_ids" if kind == "herb" else "symptom_ids",
            kind + "_names",
        )

    net = HerbRecommender(vectors("symptom", symptoms), vectors("herb", herbs), 32)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    rng = np.random.default_rng(2026)
    for epoch in range(50):
        net.train()
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), 256):
            batch = order[start : start + 256]
            target = make_labels([ids[i] for i in batch], truth, len(herbs), "cpu")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(symptoms_train[torch.as_tensor(batch, device="cpu")]), target
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch % 10 == 9:
            print(epoch + 1, flush=True)
    return recommend(net, features, sorted(map(int, va)), 256, "cpu")


for name, (tr, va) in splits.items():
    if len(sys.argv) > 2 and name != sys.argv[2]:
        continue
    print(name, flush=True)
    pred = fit(tr, va)
    seen = np.isin(idx[va], idx[tr])
    one = X[va].sum(1) == 1
    rows = []
    for label, mask in [
        ("all", one | ~one),
        ("single", one),
        ("multi_seen", ~one & seen),
        ("multi_new", ~one & ~seen),
    ]:
        ids = list(map(int, va[mask]))
        rows.append(
            (
                label,
                len(ids),
                f1_at_5({i: pred[i] for i in ids}, {i: truth[i] for i in ids}),
            )
        )
    pd.DataFrame(rows, columns=["group", "size", "f1"]).to_csv(
        out / (name + ".csv"), index=False
    )
