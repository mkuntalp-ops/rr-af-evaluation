"""E10: deep-learning reference on the same windows and the same folds as the first CV repeat.

CNN + BiLSTM on the raw RR sequence of each 60 s window (Andersen et al. and Faust et al. use
similar designs on RR input). Fixed settings and a fixed number of epochs: nothing is tuned and no
test fold is looked at during training. Input scaling uses constants, not statistics of the data.

Output: data/predictions/phase2/dl__dev_w60_labelled.parquet, holding the network's scores and,
for a paired comparison, XGBoost (time+nonlinear) from repeat 0 of the same folds.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import GroupKFold
from torch import nn

from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU())
        self.lstm = nn.LSTM(32, 32, batch_first=True, bidirectional=True)
        self.head = nn.Linear(64, 1)

    def forward(self, x, mask):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        h = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)  # mean over real beats only
        return self.head(h).squeeze(1)


def tensors(rr_lists, max_len):
    n = len(rr_lists)
    x, mask = np.zeros((n, max_len, 2), "f4"), np.zeros((n, max_len), "f4")
    for i, rr in enumerate(rr_lists):
        rr = np.asarray(rr, "f4")[:max_len]
        x[i, : len(rr), 0] = (rr - 0.8) / 0.2  # fixed constants
        x[i, 1 : len(rr), 1] = np.diff(rr) / 0.1
        mask[i, : len(rr)] = 1
    return torch.from_numpy(x), torch.from_numpy(mask)


def train_predict(x, m, y, tr, te, p, device):
    torch.manual_seed(p["seed"])
    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=p["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(p["seed"])
    yt = torch.from_numpy(y.astype("f4"))
    for _ in range(p["epochs"]):
        net.train()
        for b in torch.randperm(len(tr), generator=g).split(p["batch_size"]):
            idx = tr[b.numpy()]
            opt.zero_grad()
            loss = loss_fn(net(x[idx].to(device), m[idx].to(device)), yt[idx].to(device))
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(x[i].to(device), m[i].to(device))).cpu().numpy()
                               for i in torch.from_numpy(te).split(4096)])


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
    p = cfg["dl"]
    src = ROOT / cfg["interim_dir"] / "dev_w60.parquet"
    info = run_info(ROOT, [src])
    df = pd.read_parquet(src, columns=["record", "subject", "db", "window", "y", "length_s", "main_rhythm", "rr"])
    df = df[df.main_rhythm != ""].reset_index(drop=True)  # same rows as run_models --drop-unlabelled
    ref = pd.read_parquet(ROOT / cfg["predictions_dir"] / "dev_w60_labelled.parquet")
    assert (ref.record.values == df.record.values).all() and (ref.window.values == df.window.values).all()
    x, m = tensors(df.rr, p["max_len"])
    truncated = float((df.rr.map(len) > p["max_len"]).mean())
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    y = df.y.to_numpy()
    score = np.full(len(df), np.nan, "f4")
    cv = GroupKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=cfg["cv"]["seeds"][0])
    t0 = time.time()
    for k, (tr, te) in enumerate(cv.split(df, df.y, df.record)):
        score[te] = train_predict(x, m, y, tr, te, p, device)
        print(f"fold {k}: {time.time() - t0:.0f} s", flush=True)
    out = df[["record", "subject", "db", "window", "y", "length_s"]].copy()
    out["cnn_bilstm|rr_sequence|0"] = score
    out["xgb|time+nonlinear|0"] = ref["xgb|time+nonlinear|0"].to_numpy()
    out.to_parquet(ROOT / cfg["predictions_dir"] / "dl__dev_w60_labelled.parquet")
    (ROOT / cfg["results_dir"] / "run_dl.json").write_text(json.dumps(
        {"device": device, "torch": torch.__version__, "truncated_windows": truncated, "dl": p,
         "note": "MPS kernels are not bit-for-bit deterministic", **info}, indent=1))


if __name__ == "__main__":
    main()
