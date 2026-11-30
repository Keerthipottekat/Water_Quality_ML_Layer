"""
09_train_tft_torch.py -- Water Quality ML Pipeline (river_water_quality)
================================================================
Rebuilt from the compiled original (__pycache__/09_train_tft_torch.cpython-311.pyc;
the .py was missing). The network below matches the original layer for layer,
so the original weights in legacy/models/tft_model_torch.pt load into it.

Temporal Fusion Transformer (simplified) for 5-class water quality:
  site encoder (MLP) -> variable selection (softmax weights over the 9 inputs,
  conditioned on site) -> gated residual network -> LSTM (initial state from
  site) -> GRN -> multi-head self-attention with a gated skip -> head on
  [last step, site context]

Training: focal loss (gamma 2, label smoothing 0.05) as in the original, Adam
lr 5e-4, batch 256, ReduceLROnPlateau on val loss, early stopping on val
macro F1 (best weights restored).

CHANGE: the original balanced the classes by copying the one Excellent window
500 times. 08 no longer duplicates windows, so focal loss now carries the
same balanced class weights every other model uses.

Outputs:
  models/tft_model_torch.pt, models/tft_model_torch_arch.json
  artifacts/tft_training_log.json, artifacts/tft_variable_importance.json
  artifacts/evaluation_results_tft.json, artifacts/test_predictions/TFT.npy

Usage:
  python 09_train_tft_torch.py
"""
import json
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

N_CLASSES = 5
N_TOTAL_FEATURES = 9
RANDOM_STATE = 42
HIDDEN_DIM = 64
N_HEADS = 4
DROPOUT = 0.2
LSTM_UNITS = 64
BATCH_SIZE = 256
MAX_EPOCHS = 60          # original 150 / 20; lowered for CPU-only training
PATIENCE_ES = 10
PATIENCE_LR = 5
LR_FACTOR = 0.5
MIN_LR = 1e-6
INIT_LR = 5e-4
LABEL_SMOOTHING = 0.05
MODEL_NAME = "TFT (Temporal Fusion Transformer)"


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network block."""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.act = nn.ELU()

    def forward(self, x):
        residual = self.proj(x)
        h = self.act(self.fc1(x))
        h = self.drop(self.fc2(h))
        g = torch.sigmoid(self.gate(x))
        return self.norm(h * g + residual)


class TFTModel(nn.Module):
    """
    Inputs:  seq (B, W, 9) sensor + temporal features, site (B, 1) static covariate
    Output:  logits (B, N_CLASSES)
    """

    def __init__(self, window_len, n_features=N_TOTAL_FEATURES, n_classes=N_CLASSES, hidden=HIDDEN_DIM,
                 n_heads=N_HEADS, lstm_units=LSTM_UNITS, dropout=DROPOUT):
        super().__init__()
        self.window_len = window_len
        self.hidden = hidden
        self.site_encoder = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                          nn.ReLU(), nn.Linear(hidden, hidden))
        self.vsn_project = nn.Linear(n_features, hidden)
        self.vsn_combined = nn.Linear(hidden + hidden, n_features)
        self.vsn_out_proj = nn.Linear(n_features, hidden)
        self.grn1 = GatedResidualNetwork(hidden, hidden, hidden, dropout)
        self.lstm_init_h = nn.Linear(hidden, lstm_units)
        self.lstm_init_c = nn.Linear(hidden, lstm_units)
        self.lstm = nn.LSTM(hidden, lstm_units, batch_first=True, dropout=dropout if dropout > 0 else 0)
        self.grn2 = GatedResidualNetwork(lstm_units, hidden, hidden, dropout)
        self.mha = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.attn_gate = nn.Linear(hidden, hidden)
        self.attn_norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(hidden + hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout / 2),
                                  nn.Linear(hidden // 2, n_classes))
        self.drop = nn.Dropout(dropout)

    def _feature_weights(self, seq, site_ctx):
        B, W, _ = seq.shape
        site_tiled = site_ctx.unsqueeze(1).expand(B, W, self.hidden)
        return torch.softmax(self.vsn_combined(torch.cat([self.vsn_project(seq), site_tiled], -1)), dim=-1)

    def forward(self, seq, site):
        site_ctx = self.site_encoder(site)
        selected = self.vsn_out_proj(seq * self._feature_weights(seq, site_ctx))
        selected = self.grn1(selected)
        h0 = torch.tanh(self.lstm_init_h(site_ctx)).unsqueeze(0)
        c0 = torch.tanh(self.lstm_init_c(site_ctx)).unsqueeze(0)
        lstm_out, _ = self.lstm(selected, (h0, c0))
        lstm_out = self.grn2(lstm_out)
        attn_out, _ = self.mha(lstm_out, lstm_out, lstm_out)
        last, attn_l = lstm_out[:, -1, :], attn_out[:, -1, :]
        enriched = self.attn_norm(attn_l * torch.sigmoid(self.attn_gate(last)) + last)
        return self.head(torch.cat([enriched, site_ctx], -1))

    def get_vsn_weights(self, seq, site):
        """Variable-selection weights, for interpretability."""
        return self._feature_weights(seq, self.site_encoder(site))


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.05, n_classes=N_CLASSES, weight=None):
        super().__init__()
        self.gamma, self.ls, self.nc = gamma, label_smoothing, n_classes
        self.register_buffer("weight", weight if weight is not None else torch.ones(n_classes))

    def forward(self, logits, targets):
        with torch.no_grad():
            smooth = torch.full_like(logits, self.ls / self.nc)
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.ls + self.ls / self.nc)
        log_p = F.log_softmax(logits, -1)
        focal = -smooth * (1 - log_p.exp()) ** self.gamma * log_p
        return (focal.sum(-1) * self.weight[targets]).mean()


def loader(X, site, y, shuffle):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X.astype(np.float32)),
                                        torch.from_numpy(site.astype(np.float32)).unsqueeze(-1),
                                        torch.from_numpy(y.astype(np.int64)))
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def predict(model, X, site):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(model(torch.from_numpy(X[i:i + 2048].astype(np.float32)),
                             torch.from_numpy(site[i:i + 2048].astype(np.float32)).unsqueeze(-1)).argmax(1).numpy())
    return np.concatenate(out)


def main():
    import pandas as pd  # after torch (see 03)
    from sklearn.metrics import f1_score
    from wq_common import ROOT, SENSORS, build_windows, class_weights, evaluate, save_results, save_test_predictions

    tft_dir, art, models = ROOT / "data" / "tft", ROOT / "artifacts", ROOT / "models"
    print("\n### 09_train_tft_torch.py")
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}   torch {torch.__version__}")

    D = {s: (np.load(tft_dir / f"X_{s}_tft.npy"), np.load(tft_dir / f"X_{s}_site_tft.npy"),
             np.load(tft_dir / f"y_{s}_tft.npy").astype(int)) for s in ("train", "val", "test")}
    meta = json.loads((tft_dir / "tft_split_meta.json").read_text())
    W = meta["window_len"]
    for s, (x, _, y) in D.items():
        print(f"  {s}: {x.shape}  classes {np.bincount(y, minlength=5).tolist()}")

    cw = class_weights(D["train"][2])
    weight = torch.tensor([cw[c] for c in range(N_CLASSES)], dtype=torch.float32)
    weight = weight / weight.mean()
    model = TFTModel(window_len=W).to(device)
    print(f"  trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    crit = FocalLoss(2.0, LABEL_SMOOTHING, weight=weight).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=INIT_LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=LR_FACTOR,
                                                        patience=PATIENCE_LR, min_lr=MIN_LR)
    train_dl = loader(*D["train"], shuffle=True)
    val_dl = loader(*D["val"], shuffle=False)

    best_f1, best_state, wait, log = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tl, n = 0.0, 0
        for seq, site, tgt in train_dl:
            seq, site, tgt = seq.to(device), site.to(device), tgt.to(device)
            opt.zero_grad()
            loss = crit(model(seq, site), tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(tgt)
            n += len(tgt)
        model.eval()
        vl, vn, preds = 0.0, 0, []
        with torch.no_grad():
            for seq, site, tgt in val_dl:
                logits = model(seq.to(device), site.to(device))
                vl += crit(logits, tgt.to(device)).item() * len(tgt)
                vn += len(tgt)
                preds.append(logits.argmax(1).cpu().numpy())
        vf1 = f1_score(D["val"][2], np.concatenate(preds), average="macro", zero_division=0)
        sched.step(vl / vn)
        log.append({"epoch": epoch, "loss": round(tl / n, 5), "val_loss": round(vl / vn, 5),
                    "val_macro_f1": round(float(vf1), 4)})
        print(f"  epoch {epoch:3d}  loss {tl / n:.4f}  val_loss {vl / vn:.4f}  val_F1 {vf1:.4f}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        if vf1 > best_f1:
            best_f1, wait = vf1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE_ES:
                print(f"  early stopping at epoch {epoch}")
                break
    secs = round(time.time() - t0, 1)
    model.load_state_dict(best_state)
    model.cpu()

    torch.save(model.state_dict(), models / "tft_model_torch.pt")
    (models / "tft_model_torch_arch.json").write_text(json.dumps({
        "window_len": W, "n_features": N_TOTAL_FEATURES, "n_classes": N_CLASSES, "hidden_dim": HIDDEN_DIM,
        "n_heads": N_HEADS, "lstm_units": LSTM_UNITS, "dropout": DROPOUT}, indent=2))
    (art / "tft_training_log.json").write_text(json.dumps({
        "model": MODEL_NAME, "epochs_trained": len(log), "best_val_f1": round(best_f1, 4),
        "training_time_sec": secs, "device": str(device), "epoch_log": log}, indent=2))

    # variable importance (mean VSN weight over the validation windows)
    with torch.no_grad():
        xv, sv = D["val"][0][:4000], D["val"][1][:4000]
        vsn = model.get_vsn_weights(torch.from_numpy(xv.astype(np.float32)),
                                    torch.from_numpy(sv.astype(np.float32)).unsqueeze(-1)).mean((0, 1)).numpy()
    names = meta["sensor_features"] + meta["temporal_features"]
    imp = dict(sorted({n: round(float(v), 4) for n, v in zip(names, vsn)}.items(), key=lambda kv: -kv[1]))
    (art / "tft_variable_importance.json").write_text(json.dumps(imp, indent=2))
    print(f"  variable importance: {imp}")

    # test score + per-row predictions for the common-rows benchmark
    pred = predict(model, D["test"][0], D["test"][1])
    d = pd.read_parquet(ROOT / "data" / "dates_test.parquet")
    yt = pd.read_parquet(ROOT / "data" / "y_test.parquet")["Status_enc"].values
    Xt = pd.read_parquet(ROOT / "data" / "X_test.parquet")[SENSORS].values
    _, _, y_chk, site_names, end_idx = build_windows(Xt, yt, d.Date.values, d.Site.values, W)
    assert np.array_equal(y_chk, D["test"][2]), "data/tft is out of date -- rerun 08_build_tft_windows.py"
    save_test_predictions(art, MODEL_NAME, end_idx, pred, len(yt))
    res = evaluate(D["test"][2], pred, site_names, extra={
        "model": MODEL_NAME, "model_type": "sequence", "train_time_sec": secs, "epochs_run": len(log),
        "variable_importance": imp})
    res["val"] = evaluate(D["val"][2], predict(model, D["val"][0], D["val"][1]))
    print(f"  TEST macro F1 {res['macro_f1']:.4f}  acc {res['accuracy']:.4f}  ordinal MAE {res['ordinal_mae']:.4f}")
    save_results(art / "evaluation_results_tft.json", [res])


if __name__ == "__main__":
    main()
