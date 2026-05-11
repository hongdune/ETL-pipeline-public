"""Step 3: XGBoost 학습 + 평가"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ML_DIR = Path("data/ml")
FIG_DIR = Path("outputs/figures")
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)

CORE_FEATURES = [
    "wl_mokdo","wl_lag1h","wl_lag3h","wl_lag6h","wl_diff1h",
    "wl_sujeon","wl_bido",
    "prec_roll6h","prec_roll12h","prec_roll24h","prec_roll48h",
    "temp","humidity","month","season_num",
]

# ── 데이터 로드 ────────────────────────────────────────────────────
Xtr = np.load(ML_DIR / "Xtr_xgb.npy")
Xva = np.load(ML_DIR / "Xva_xgb.npy")
Xte = np.load(ML_DIR / "Xte_xgb.npy")
dt_te = np.load(ML_DIR / "dt_te_xgb.npy", allow_pickle=True).astype("datetime64[ns]")
high_mask = np.load(ML_DIR / "high_wl_mask_te.npy")
# 고수위 마스크는 3h 타겟 기준, Test 크기 맞춰 재생성
high_mask_te = {}

HORIZONS = [1, 3, 6]
models = {}
results = {}

# ── 학습 ─────────────────────────────────────────────────────────
print("=== XGBoost 학습 시작 ===")
best_params = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
    "verbosity": 0,
}

for h in HORIZONS:
    ytr = np.load(ML_DIR / f"ytr_xgb_{h}h.npy")
    yva = np.load(ML_DIR / f"yva_xgb_{h}h.npy")
    yte = np.load(ML_DIR / f"yte_xgb_{h}h.npy")

    model = xgb.XGBRegressor(**best_params, early_stopping_rounds=50)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    pred_te = model.predict(Xte)
    pred_va = model.predict(Xva)

    # 고수위 마스크 (각 horizon 타겟 기준)
    hw_mask = yte > 2.6
    high_mask_te[h] = hw_mask

    rmse_all  = np.sqrt(mean_squared_error(yte, pred_te))
    mae_all   = mean_absolute_error(yte, pred_te)
    r2_all    = r2_score(yte, pred_te)
    rmse_high = np.sqrt(mean_squared_error(yte[hw_mask], pred_te[hw_mask])) if hw_mask.sum() > 0 else np.nan

    results[h] = {
        "model": "XGBoost",
        "horizon": h,
        "rmse": rmse_all,
        "mae": mae_all,
        "r2": r2_all,
        "rmse_high": rmse_high,
        "n_high": int(hw_mask.sum()),
        "pred_te": pred_te,
        "yte": yte,
    }
    models[h] = model
    print(f"  {h}h → RMSE={rmse_all:.4f}  MAE={mae_all:.4f}  R²={r2_all:.4f}  "
          f"High-WL RMSE={rmse_high:.4f} (n={hw_mask.sum()})")

    # 모델 저장
    model.save_model(MODEL_DIR / f"xgb_{h}h.json")

# ── Fig 26: 피처 중요도 (3개 horizon 평균) ─────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
for ax, h in zip(axes, HORIZONS):
    imp = models[h].feature_importances_
    sorted_idx = np.argsort(imp)[::-1]
    ax.barh(range(len(CORE_FEATURES)),
            imp[sorted_idx], color="#1f77b4", alpha=0.8)
    ax.set_yticks(range(len(CORE_FEATURES)))
    ax.set_yticklabels([CORE_FEATURES[i] for i in sorted_idx], fontsize=8)
    ax.set_title(f"XGBoost 피처 중요도 — {h}h 예측")
    ax.set_xlabel("Gain")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig26_xgb_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 26 저장 완료")

# ── Fig 27: Test 구간 예측 시계열 (2023년 7월 홍수 이벤트) ─────────
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
for ax, h in zip(axes, HORIZONS):
    yte = results[h]["yte"]
    pred = results[h]["pred_te"]

    # 2023년 7월 10~20일 구간
    mask_ev = (dt_te >= np.datetime64("2023-07-10")) & (dt_te <= np.datetime64("2023-07-20"))
    idx_ev = np.where(mask_ev)[0]
    if len(idx_ev) == 0:
        continue
    dt_slice = pd.to_datetime(dt_te[idx_ev])
    ax.plot(dt_slice, yte[idx_ev], color="black", lw=1.5, label="실제")
    ax.plot(dt_slice, pred[idx_ev], color="#d62728", lw=1.5, ls="--", label=f"XGBoost {h}h 예측")
    ax.axhline(2.6, color="orange", ls=":", lw=1.2, label="주의보 임계(2.6m)")
    ax.set_ylabel("수위 (m)")
    ax.set_title(f"{h}h 예측  |  RMSE={results[h]['rmse']:.4f}  R²={results[h]['r2']:.4f}")
    ax.legend(loc="upper right", fontsize=8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.xticks(rotation=30)
plt.suptitle("XGBoost — 2023년 7월 홍수 이벤트 예측 vs 실제", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig27_xgb_test_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 27 저장 완료")

# ── Fig 28: 산점도 (예측 vs 실제, 3개 horizon) ────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, h in zip(axes, HORIZONS):
    yte = results[h]["yte"]
    pred = results[h]["pred_te"]
    ax.scatter(yte, pred, alpha=0.05, s=5, color="#1f77b4")
    hw = yte > 2.6
    ax.scatter(yte[hw], pred[hw], alpha=0.5, s=15, color="#d62728", label="고수위")
    lim = max(yte.max(), pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("실제 수위 (m)")
    ax.set_ylabel("예측 수위 (m)")
    ax.set_title(f"{h}h  R²={results[h]['r2']:.3f}")
    ax.legend(fontsize=8)
plt.suptitle("XGBoost — 예측 vs 실제 산점도 (Test 2023)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig28_xgb_scatter.png", dpi=150)
plt.close()
print("Fig 28 저장 완료")

# ── 결과 저장 ─────────────────────────────────────────────────────
summary = {h: {k: v for k, v in results[h].items() if k not in ["pred_te","yte"]}
           for h in HORIZONS}
with open(ML_DIR / "xgb_results.pkl", "wb") as f:
    pickle.dump({"summary": summary, "models": models,
                 "high_mask_te": high_mask_te,
                 "Xte": Xte, "dt_te": dt_te}, f)

print("\n=== XGBoost 결과 요약 ===")
print(f"  {'horizon':<8} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'High RMSE':>10} {'n_high':>7}")
for h in HORIZONS:
    r = results[h]
    print(f"  {h}h      {r['rmse']:8.4f} {r['mae']:8.4f} {r['r2']:8.4f} {r['rmse_high']:10.4f} {r['n_high']:7d}")
print("\n=== Step 3 완료 ===")
