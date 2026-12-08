import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

FEATS = ["ndvi", "ndmi", "z_raw", "woy_sin", "woy_cos"]

#"temp_c", "precip_mm_7d", "pet_mm_7d", "radiation_mj", "soil_moisture",


def make_windows(df, T=12, feats=FEATS):
    df = df.sort_values(["parcel_id", "date"])
    X, y, meta = [], [], []
    for _, g in df.groupby("parcel_id"):          # windows never cross parcels
        a = g[feats].to_numpy(dtype=np.float32)   # (rows, F)
        n = len(a) - T + 1
        idx = np.arange(n)[:, None] + np.arange(T)[None, :]   # (n, T) row indices
        X.append(a[idx])                          # (n, T, F)
        last = g.iloc[T - 1:]                     # last row of each window
        y.append(last["y"].to_numpy(dtype=np.float32))
        meta.append(last[["parcel_id", "date", "split", "onset_row"]])
    return np.concatenate(X), np.concatenate(y), pd.concat(meta, ignore_index=True)


def split_and_scale(X, y, meta, K=3):

    out = {}
    for name in ("train", "val", "test"):
        in_split = meta["split"] == name
        keep = in_split.copy()
        if name != "test":
            end = meta.loc[in_split, "date"].max()
            keep &= meta["date"] <= end - pd.Timedelta(weeks=K)
        k = keep.to_numpy()
        out[name] = [X[k], y[k], meta[keep].reset_index(drop=True)]
    flat = out["train"][0].reshape(-1, X.shape[2])
    mu, sd = flat.mean(0), flat.std(0) + 1e-8
    for name in out:
        out[name][0] = ((out[name][0] - mu) / sd).astype(np.float32)
    return out



def build_loaders(df, T=12, K=3, batch_size=64, seed=0):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    X, y, meta = make_windows(df, T=T)
    d = split_and_scale(X, y, meta, K=K)
    loaders = {}
    for name, (Xs, ys, _) in d.items():
        ds = TensorDataset(torch.from_numpy(Xs), torch.from_numpy(ys))
        train = name == "train"
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=train,
                                   generator=torch.Generator().manual_seed(seed) if train else None)
    p = float(d["train"][1].mean())
    pos_weight = (1 - p) / p                      # negatives / positives, for the loss
    metas = {name: d[name][2] for name in d}
    return loaders, metas, pos_weight


# ======================= MODELS =======================
class GRUClassifier(nn.Module):
    def __init__(self, n_features, hidden=32, layers=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (B, T, F)
        _, h = self.gru(x)                     # h: (layers, B, hidden)
        return self.fc(self.drop(h[-1])).squeeze(-1)    # logits, shape (B,)

class LSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=32, layers=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (B, T, F)
        _, (h, _) = self.lstm(x)               # h: (layers, B, hidden); the cell state is not used
        return self.fc(self.drop(h[-1])).squeeze(-1)

class CNN1DClassifier(nn.Module):
    def __init__(self, n_features, channels=(32, 64), kernel=3, dropout=0.3):
        super().__init__()
        c1, c2 = channels
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, c1, kernel, padding="same", dilation=1), nn.ReLU(),
            nn.Conv1d(c1, c2, kernel, padding="same", dilation=2), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c2, 1)

    def forward(self, x):                      # x: (B, T, F)
        z = self.conv(x.transpose(1, 2))       # Conv1d wants (B, F, T)
        z = z.max(dim=2).values                # global max pooling over time
        return self.fc(self.drop(z)).squeeze(-1)


def make_model(name, n_features, **kw):
    return {"gru": GRUClassifier, "lstm": LSTMClassifier,
            "cnn": CNN1DClassifier}[name](n_features, **kw)


# ======================= TRAINING / TESTING =======================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    return torch.cat([torch.sigmoid(model(xb)) for xb, _ in loader]).numpy()


def evaluate(model, loader, meta):

    p = predict(model, loader)
    y = loader.dataset.tensors[1].numpy()
    onset = meta["onset_row"].to_numpy() == 1
    res = {"base_onset": float(y[onset].mean())}
    for tag, m in (("onset", onset), ("all", np.ones_like(onset))):
        res[f"PR_AUC_{tag}"] = average_precision_score(y[m], p[m])
        res[f"ROC_AUC_{tag}"] = roc_auc_score(y[m], p[m])
    return res


def fit(model, loaders, metas, pos_weight, lr=1e-3, wd=1e-4, max_epochs=100,
        patience=10, clip=1.0, verbose=True):
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, wait = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += loss.item() * len(xb)
        val = evaluate(model, loaders["val"], metas["val"])["PR_AUC_onset"]
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"epoch {epoch:3d} | train loss {total / len(loaders['train'].dataset):.4f}"
                  f" | val PR-AUC (onset) {val:.3f}")
        if val > best:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return best