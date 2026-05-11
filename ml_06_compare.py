"""Step 6: 3개 모델 성능 비교 및 시각화"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pickle
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import torch
import torch.nn as nn

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ML_DIR    = Path("data/ml")
FIG_DIR   = Path("outputs/figures")
MODEL_DIR = Path("models")
HORIZONS  = [1, 3, 6]

# ── 결과 로드 ─────────────────────────────────────────────────────
with open(ML_DIR / "xgb_results.pkl",   "rb") as f: xgb_data  = pickle.load(f)
with open(ML_DIR / "lstm_results.pkl",  "rb") as f: lstm_data = pickle.load(f)

dt_te_xgb  = np.load(ML_DIR / "dt_te_xgb.npy",  allow_pickle=True).astype("datetime64[ns]")
dt_te_lstm = np.load(ML_DIR / "dt_te_lstm.npy",  allow_pickle=True).astype("datetime64[ns]")

# XGBoost 예측 재생성
CORE_FEATURES = [
    "wl_mokdo","wl_lag1h","wl_lag3h","wl_lag6h","wl_diff1h",
    "wl_sujeon","wl_bido",
    "prec_roll6h","prec_roll12h","prec_roll24h","prec_roll48h",
    "temp","humidity","month","season_num",
]
Xte_xgb = np.load(ML_DIR / "Xte_xgb.npy")
xgb_preds, xgb_ytes = {}, {}
for h in HORIZONS:
    m = xgb.XGBRegressor(); m.load_model(MODEL_DIR / f"xgb_{h}h.json")
    xgb_preds[h] = m.predict(Xte_xgb)
    xgb_ytes[h]  = np.load(ML_DIR / f"yte_xgb_{h}h.npy")

# LSTM 예측 재사용
yte_orig   = lstm_data["yte_orig"]
pred_orig  = lstm_data["pred_orig"]
lstm_preds = {h: pred_orig[:, i] for i, h in enumerate(HORIZONS)}
lstm_ytes  = {h: yte_orig[:, i]  for i, h in enumerate(HORIZONS)}

# ── Fig 34: 성능 지표 비교 막대 그래프 ───────────────────────────
metrics = ["RMSE", "MAE", "R²", "High-WL RMSE"]
model_names = ["XGBoost", "LSTM"]
colors_m = {"XGBoost": "#1f77b4", "LSTM": "#ff7f0e"}

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for ax, metric in zip(axes, metrics):
    xgb_vals, lstm_vals = [], []
    for h in HORIZONS:
        xr = xgb_data["summary"][h]
        lr = lstm_data["summary"][h]
        if metric == "RMSE":
            xgb_vals.append(xr["rmse"]); lstm_vals.append(lr["rmse"])
        elif metric == "MAE":
            xgb_vals.append(xr["mae"]); lstm_vals.append(lr["mae"])
        elif metric == "R²":
            xgb_vals.append(xr["r2"]); lstm_vals.append(lr["r2"])
        else:
            xgb_vals.append(xr["rmse_high"]); lstm_vals.append(lr["rmse_high"])

    x = np.arange(len(HORIZONS))
    w = 0.35
    bars_x = ax.bar(x - w/2, xgb_vals, w, label="XGBoost", color=colors_m["XGBoost"], alpha=0.85)
    bars_l = ax.bar(x + w/2, lstm_vals, w, label="LSTM",    color=colors_m["LSTM"], alpha=0.85)
    for bar, v in zip(list(bars_x)+list(bars_l), xgb_vals+lstm_vals):
        if not np.isnan(v):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}h" for h in HORIZONS])
    ax.set_title(metric)
    ax.legend(fontsize=8)
    if metric == "R²":
        ax.set_ylim(0.8, 1.0)
    ax.axhline(0, color="gray", lw=0.5)
plt.suptitle("XGBoost vs LSTM 성능 비교 (Test 2023)", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig34_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 34 저장 완료")

# ── Fig 35: 3개 모델 시계열 비교 (2023년 7월 홍수) ────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
for ax, h in zip(axes, HORIZONS):
    yte_x = xgb_ytes[h];  pred_x = xgb_preds[h]
    yte_l = lstm_ytes[h]; pred_l = lstm_preds[h]

    mask_x = (dt_te_xgb  >= np.datetime64("2023-07-10")) & (dt_te_xgb  <= np.datetime64("2023-07-20"))
    mask_l = (dt_te_lstm >= np.datetime64("2023-07-10")) & (dt_te_lstm <= np.datetime64("2023-07-20"))

    dt_x = pd.to_datetime(dt_te_xgb[mask_x])
    dt_l = pd.to_datetime(dt_te_lstm[mask_l])

    ax.plot(dt_x, yte_x[mask_x],  color="black",   lw=2,   label="실제")
    ax.plot(dt_x, pred_x[mask_x], color="#1f77b4",  lw=1.5, ls="--", label=f"XGBoost {h}h")
    ax.plot(dt_l, pred_l[mask_l], color="#ff7f0e",  lw=1.5, ls=":",  label=f"LSTM {h}h")
    ax.axhline(2.6, color="orange", ls="-.", lw=1.2, alpha=0.8, label="주의보 임계(2.6m)")
    ax.axhline(3.96, color="red", ls="-.", lw=1, alpha=0.6, label="경보 임계(3.96m)")
    ax.set_ylabel("수위 (m)")

    xr = xgb_data["summary"][h]; lr = lstm_data["summary"][h]
    ax.set_title(f"{h}h 예측 — XGBoost RMSE={xr['rmse']:.4f} / LSTM RMSE={lr['rmse']:.4f}")
    ax.legend(loc="upper right", fontsize=8, ncol=3)

ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.xticks(rotation=30)
plt.suptitle("2023년 7월 홍수 이벤트 — XGBoost vs LSTM 예측 비교", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig35_model_timeseries_compare.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 35 저장 완료")

# ── Fig 36: 고수위 구간 확대 (2023-08-10 이벤트) ─────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
for ax, h in zip(axes, HORIZONS):
    mask_x = (dt_te_xgb  >= np.datetime64("2023-08-08")) & (dt_te_xgb  <= np.datetime64("2023-08-13"))
    mask_l = (dt_te_lstm >= np.datetime64("2023-08-08")) & (dt_te_lstm <= np.datetime64("2023-08-13"))
    dt_x  = pd.to_datetime(dt_te_xgb[mask_x])
    dt_l  = pd.to_datetime(dt_te_lstm[mask_l])
    ax.plot(dt_x, xgb_ytes[h][mask_x],  color="black",  lw=2,   label="실제")
    ax.plot(dt_x, xgb_preds[h][mask_x], color="#1f77b4", lw=1.5, ls="--", label=f"XGBoost {h}h")
    ax.plot(dt_l, lstm_preds[h][mask_l], color="#ff7f0e", lw=1.5, ls=":",  label=f"LSTM {h}h")
    ax.axhline(2.6,  color="orange", ls="-.", lw=1.2, alpha=0.8)
    ax.axhline(3.96, color="red",    ls="-.", lw=1,   alpha=0.6)
    ax.set_ylabel("수위 (m)")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    ax.set_title(f"{h}h 예측 — 2023-08 홍수 이벤트 (주의보 발령)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.xticks(rotation=30)
plt.suptitle("2023년 8월 홍수 이벤트 — 고수위 구간 상세", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig36_high_wl_event_compare.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 36 저장 완료")

# ── 성능 테이블 출력 ─────────────────────────────────────────────
print("\n=== 최종 성능 비교표 ===")
print(f"{'':12} {'1h':>40} {'3h':>40} {'6h':>40}")
print(f"{'모델':12} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'HighRMSE':>10}  "
      f"{'RMSE':>8} {'MAE':>8} {'R²':>8} {'HighRMSE':>10}  "
      f"{'RMSE':>8} {'MAE':>8} {'R²':>8} {'HighRMSE':>10}")
print("-"*130)
for name, src in [("XGBoost", xgb_data["summary"]), ("LSTM", lstm_data["summary"])]:
    row = f"{name:12}"
    for h in HORIZONS:
        r = src[h]
        row += f" {r['rmse']:8.4f} {r['mae']:8.4f} {r['r2']:8.4f} {r['rmse_high']:10.4f} "
    print(row)
print("\nARIMAX: Test 극단값(8.30m) > Train 최대(5.07m) → 수치 발산으로 평가 불가")
print("=== Step 6 완료 ===")
