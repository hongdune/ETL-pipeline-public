"""Step 4: LSTM 학습 + 평가 (PyTorch)"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pickle
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ML_DIR   = Path("data/ml")
FIG_DIR  = Path("outputs/figures")
MODEL_DIR = Path("models")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ── 데이터 로드 ────────────────────────────────────────────────────
Xtr = torch.tensor(np.load(ML_DIR / "Xtr_lstm.npy"))
ytr = torch.tensor(np.load(ML_DIR / "ytr_lstm.npy"))
Xva = torch.tensor(np.load(ML_DIR / "Xva_lstm.npy"))
yva = torch.tensor(np.load(ML_DIR / "yva_lstm.npy"))
Xte = torch.tensor(np.load(ML_DIR / "Xte_lstm.npy"))
yte_sc = torch.tensor(np.load(ML_DIR / "yte_lstm.npy"))
dt_te = np.load(ML_DIR / "dt_te_lstm.npy", allow_pickle=True).astype("datetime64[ns]")

with open(ML_DIR / "tgt_scaler.pkl", "rb") as f:
    tgt_scaler = pickle.load(f)

# ── LSTM 모델 정의 ────────────────────────────────────────────────
class WaterLevelLSTM(nn.Module):
    def __init__(self, input_size, hidden1=128, hidden2=64, output_size=3, dropout=0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden2, output_size)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        return self.fc(out)

input_size  = Xtr.shape[2]   # 15 피처
model_lstm  = WaterLevelLSTM(input_size).to(DEVICE)

# ── 학습 설정 ─────────────────────────────────────────────────────
BATCH_SIZE = 256
EPOCHS     = 50
PATIENCE   = 10
LR         = 1e-3

tr_ds = TensorDataset(Xtr, ytr)
va_ds = TensorDataset(Xva, yva)
tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=False)
va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model_lstm.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

best_val_loss  = float("inf")
patience_cnt   = 0
train_losses   = []
val_losses     = []

print("=== LSTM 학습 시작 ===")
for epoch in range(1, EPOCHS + 1):
    # Train
    model_lstm.train()
    ep_loss = 0.0
    for Xb, yb in tr_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        pred = model_lstm(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_lstm.parameters(), 1.0)
        optimizer.step()
        ep_loss += loss.item() * len(Xb)
    ep_loss /= len(tr_ds)
    train_losses.append(ep_loss)

    # Validation
    model_lstm.eval()
    val_loss = 0.0
    with torch.no_grad():
        for Xb, yb in va_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            val_loss += criterion(model_lstm(Xb), yb).item() * len(Xb)
    val_loss /= len(va_ds)
    val_losses.append(val_loss)
    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model_lstm.state_dict(), MODEL_DIR / "lstm_best.pt")
        patience_cnt = 0
    else:
        patience_cnt += 1

    if epoch % 10 == 0 or patience_cnt == 0:
        print(f"  Epoch {epoch:3d} | train={ep_loss:.6f} | val={val_loss:.6f} | best={best_val_loss:.6f}")

    if patience_cnt >= PATIENCE:
        print(f"  Early stopping at epoch {epoch}")
        break

# ── 최적 모델로 평가 ─────────────────────────────────────────────
model_lstm.load_state_dict(torch.load(MODEL_DIR / "lstm_best.pt", weights_only=True))
model_lstm.eval()

with torch.no_grad():
    pred_te_sc = model_lstm(Xte.to(DEVICE)).cpu().numpy()

# 역스케일링
yte_orig   = tgt_scaler.inverse_transform(yte_sc.numpy())    # (N, 3)
pred_orig  = tgt_scaler.inverse_transform(pred_te_sc)

print("\n=== LSTM 평가 결과 ===")
HORIZONS = [1, 3, 6]
results_lstm = {}
for i, h in enumerate(HORIZONS):
    yte_h  = yte_orig[:, i]
    pred_h = pred_orig[:, i]
    hw = yte_h > 2.6
    rmse  = np.sqrt(mean_squared_error(yte_h, pred_h))
    mae   = mean_absolute_error(yte_h, pred_h)
    r2    = r2_score(yte_h, pred_h)
    rmse_high = np.sqrt(mean_squared_error(yte_h[hw], pred_h[hw])) if hw.sum() > 0 else np.nan
    results_lstm[h] = {"rmse": rmse, "mae": mae, "r2": r2,
                       "rmse_high": rmse_high, "n_high": int(hw.sum()),
                       "pred": pred_h, "yte": yte_h, "hw": hw}
    print(f"  {h}h → RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}  "
          f"High-WL RMSE={rmse_high:.4f} (n={hw.sum()})")

# ── Fig 29: 학습 곡선 ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(train_losses, label="Train Loss")
ax.plot(val_losses,   label="Val Loss", ls="--")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss (scaled)")
ax.set_title("LSTM 학습 곡선")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig29_lstm_loss_curve.png", dpi=150)
plt.close()
print("Fig 29 저장 완료")

# ── Fig 30: Test 예측 시계열 (2023년 7월 홍수) ─────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
for ax, h in zip(axes, HORIZONS):
    r = results_lstm[h]
    mask_ev = (dt_te >= np.datetime64("2023-07-10")) & (dt_te <= np.datetime64("2023-07-20"))
    idx_ev  = np.where(mask_ev)[0]
    if len(idx_ev) == 0:
        continue
    dt_sl = pd.to_datetime(dt_te[idx_ev])
    ax.plot(dt_sl, r["yte"][idx_ev],  color="black",   lw=1.5, label="실제")
    ax.plot(dt_sl, r["pred"][idx_ev], color="#ff7f0e",  lw=1.5, ls="--", label=f"LSTM {h}h 예측")
    ax.axhline(2.6, color="orange", ls=":", lw=1.2, label="주의보 임계(2.6m)")
    ax.set_ylabel("수위 (m)")
    ax.set_title(f"{h}h  RMSE={r['rmse']:.4f}  R²={r['r2']:.4f}")
    ax.legend(loc="upper right", fontsize=8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.xticks(rotation=30)
plt.suptitle("LSTM — 2023년 7월 홍수 이벤트 예측 vs 실제", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig30_lstm_test_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 30 저장 완료")

# ── Fig 31: 산점도 ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, h in zip(axes, HORIZONS):
    r = results_lstm[h]
    ax.scatter(r["yte"], r["pred"], alpha=0.05, s=5, color="#ff7f0e")
    ax.scatter(r["yte"][r["hw"]], r["pred"][r["hw"]], alpha=0.5, s=15, color="#d62728", label="고수위")
    lim = max(r["yte"].max(), r["pred"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("실제"); ax.set_ylabel("예측")
    ax.set_title(f"{h}h  R²={r['r2']:.3f}")
    ax.legend(fontsize=8)
plt.suptitle("LSTM — 예측 vs 실제 산점도 (Test 2023)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig31_lstm_scatter.png", dpi=150)
plt.close()
print("Fig 31 저장 완료")

# ── 저장 ─────────────────────────────────────────────────────────
save_data = {k: {kk: vv for kk, vv in v.items() if kk not in ["pred","yte","hw"]}
             for k, v in results_lstm.items()}
with open(ML_DIR / "lstm_results.pkl", "wb") as f:
    pickle.dump({"summary": save_data, "pred_orig": pred_orig,
                 "yte_orig": yte_orig, "dt_te": dt_te}, f)

print("\n=== Step 4 완료 ===")
