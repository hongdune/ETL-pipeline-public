"""Step 7: SHAP 분석 (XGBoost, 고수위 구간)"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import shap
import xgboost as xgb
import pickle
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ML_DIR   = Path("data/ml")
FIG_DIR  = Path("outputs/figures")
MODEL_DIR = Path("models")

CORE_FEATURES = [
    "wl_mokdo","wl_lag1h","wl_lag3h","wl_lag6h","wl_diff1h",
    "wl_sujeon","wl_bido",
    "prec_roll6h","prec_roll12h","prec_roll24h","prec_roll48h",
    "temp","humidity","month","season_num",
]
HIGH_WL_THRESH = 2.6
HORIZONS = [1, 3, 6]

# ── 데이터 로드 ────────────────────────────────────────────────────
Xte = np.load(ML_DIR / "Xte_xgb.npy")
dt_te = np.load(ML_DIR / "dt_te_xgb.npy", allow_pickle=True).astype("datetime64[ns]")
Xte_df = pd.DataFrame(Xte, columns=CORE_FEATURES)

# ── SHAP TreeExplainer (horizon별) ────────────────────────────────
print("=== SHAP 분석 시작 ===")
shap_results = {}
for h in HORIZONS:
    yte_h = np.load(ML_DIR / f"yte_xgb_{h}h.npy")
    model = xgb.XGBRegressor(); model.load_model(MODEL_DIR / f"xgb_{h}h.json")

    explainer  = shap.TreeExplainer(model)

    # 고수위 구간 마스크
    hw_mask = yte_h > HIGH_WL_THRESH
    print(f"  {h}h: 고수위 {hw_mask.sum()}건 / 전체 {len(yte_h)}건")

    if hw_mask.sum() == 0:
        print(f"  {h}h: 고수위 샘플 없음, 전체 상위 1% 사용")
        thresh = np.percentile(yte_h, 99)
        hw_mask = yte_h > thresh

    Xte_high = Xte[hw_mask]
    Xte_high_df = Xte_df[hw_mask].reset_index(drop=True)

    # SHAP 값 계산
    shap_vals = explainer.shap_values(Xte_high)
    shap_results[h] = {
        "shap_vals": shap_vals,
        "X_high": Xte_high_df,
        "hw_mask": hw_mask,
        "dt_high": dt_te[hw_mask],
    }

# ── Fig 37: SHAP Summary Plot (3h — 주요 horizon) ─────────────────
h_main = 3
sr = shap_results[h_main]
fig, ax = plt.subplots(figsize=(10, 7))
shap_df = pd.DataFrame(sr["shap_vals"], columns=CORE_FEATURES)
mean_abs = shap_df.abs().mean().sort_values(ascending=True)
colors_pos = ["#d62728" if v >= 0 else "#1f77b4"
              for v in shap_df.mean().reindex(mean_abs.index)]
ax.barh(range(len(mean_abs)), mean_abs.values, color="#ff7f0e", alpha=0.8)
ax.set_yticks(range(len(mean_abs)))
ax.set_yticklabels(mean_abs.index, fontsize=9)
ax.set_xlabel("|SHAP value| 평균")
ax.set_title(f"XGBoost {h_main}h 예측 — SHAP 피처 중요도 (고수위 구간, n={len(sr['X_high'])})")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig37_shap_summary_3h.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 37 저장 완료")

# ── Fig 38: SHAP Beeswarm (3h) ────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(sr["shap_vals"], sr["X_high"],
                  feature_names=CORE_FEATURES, show=False)
plt.title(f"XGBoost {h_main}h — SHAP Beeswarm (고수위 구간)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig38_shap_beeswarm_3h.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 38 저장 완료")

# ── Fig 39: SHAP Waterfall — 2023년 피크 단일 샘플 ──────────────────
h_wf = 1   # 1h horizon으로 단일 샘플 분석
sr_wf = shap_results[h_wf]
dt_high = pd.to_datetime(sr_wf["dt_high"])

# 가장 높은 수위 시각 (홍수 피크)
yte_1h = np.load(ML_DIR / f"yte_xgb_{h_wf}h.npy")
hw1 = yte_1h[sr_wf["hw_mask"]]
peak_idx = np.argmax(hw1)
peak_dt  = dt_high[peak_idx]

model_wf   = xgb.XGBRegressor(); model_wf.load_model(MODEL_DIR / f"xgb_{h_wf}h.json")
explainer_wf = shap.TreeExplainer(model_wf)

# 전체 Test에서 피크 시각 찾기
peak_global_idx = np.where(sr_wf["hw_mask"])[0][peak_idx]
x_peak = Xte[peak_global_idx]
shap_peak = explainer_wf.shap_values(x_peak.reshape(1, -1))[0]
exp_val   = explainer_wf.expected_value

fig, ax = plt.subplots(figsize=(10, 6))
sorted_idx = np.argsort(np.abs(shap_peak))[::-1][:10]  # 상위 10개
feat_names = [CORE_FEATURES[i] for i in sorted_idx]
shap_top   = shap_peak[sorted_idx]
colors_wf  = ["#d62728" if v > 0 else "#1f77b4" for v in shap_top]
ax.barh(range(len(feat_names)), shap_top[::-1], color=colors_wf[::-1], alpha=0.85)
ax.set_yticks(range(len(feat_names)))
ax.set_yticklabels(feat_names[::-1], fontsize=9)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("SHAP value")
pred_peak = model_wf.predict(x_peak.reshape(1,-1))[0]
ax.set_title(f"XGBoost {h_wf}h — SHAP 기여도 (피크 시각: {peak_dt.strftime('%Y-%m-%d %H:%M')})\n"
             f"예측 수위: {pred_peak:.2f}m  |  기대값: {exp_val:.2f}m")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig39_shap_waterfall_peak.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Fig 39 저장 완료  (피크 시각: {peak_dt.strftime('%Y-%m-%d %H:%M')}, 예측: {pred_peak:.2f}m)")

# ── Fig 40: SHAP Dependence — prec_roll24h ────────────────────────
h_dep = 3
sr_dep = shap_results[h_dep]
shap_arr = sr_dep["shap_vals"]
X_high_df = sr_dep["X_high"]
feat_idx  = CORE_FEATURES.index("prec_roll24h")
wl_idx    = CORE_FEATURES.index("wl_mokdo")

fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(
    X_high_df["prec_roll24h"],
    shap_arr[:, feat_idx],
    c=X_high_df["wl_mokdo"],
    cmap="RdYlBu_r", alpha=0.8, s=40, edgecolors="none"
)
plt.colorbar(sc, ax=ax, label="현재 수위 (m)")
ax.set_xlabel("24h 누적 강수량 (mm)")
ax.set_ylabel("SHAP value")
ax.set_title(f"XGBoost {h_dep}h — SHAP Dependence: prec_roll24h\n(고수위 구간, 색=현재 수위)")
ax.axhline(0, color="gray", lw=0.8)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig40_shap_dependence_prec24h.png", dpi=150)
plt.close()
print("Fig 40 저장 완료")

# ── 텍스트 요약 ──────────────────────────────────────────────────
print("\n=== SHAP 피처 중요도 (3h, 고수위 구간 평균 |SHAP|) ===")
shap_3h_df = pd.DataFrame(shap_results[3]["shap_vals"], columns=CORE_FEATURES)
mean_abs_3h = shap_3h_df.abs().mean().sort_values(ascending=False)
for feat, val in mean_abs_3h.items():
    print(f"  {feat:<22}: {val:.5f}")

print("\n=== Step 7 완료 ===")
