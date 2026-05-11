"""Step 5: ARIMAX — 최종 (NaN 제거 + 구간별 평가 + 한계 명시)"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pickle
import warnings
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ML_DIR    = Path("data/ml")
FIG_DIR   = Path("outputs/figures")
HORIZONS  = [1, 3, 6]
ARIMAX_EXOG = ["prec_roll24h", "wl_sujeon", "temp"]

df_train = pd.read_csv(ML_DIR / "arimax_train.csv", parse_dates=["datetime"])
df_val   = pd.read_csv(ML_DIR / "arimax_val.csv",   parse_dates=["datetime"])
df_test  = pd.read_csv(ML_DIR / "arimax_test.csv",  parse_dates=["datetime"])
df_tv    = pd.concat([df_train, df_val]).sort_values("datetime").reset_index(drop=True)

n_te = len(df_test)
print(f"Train+Val max wl: {df_tv['wl_mokdo'].max():.2f}m  "
      f"Test max wl: {df_test['wl_mokdo'].max():.2f}m")

# AIC 탐색 (축소 샘플)
adf_p   = adfuller(df_tv["wl_mokdo"].values)[1]
d_order = 0 if adf_p < 0.05 else 1
sample  = df_tv.head(3000)
best_aic, best_pq = np.inf, (1, 0)
for p in [1, 2, 3]:
    for q in [0, 1, 2]:
        try:
            m = SARIMAX(sample["wl_mokdo"], exog=sample[ARIMAX_EXOG],
                        order=(p, d_order, q),
                        enforce_stationarity=False,
                        enforce_invertibility=False).fit(disp=False)
            if m.aic < best_aic:
                best_aic, best_pq = m.aic, (p, q)
        except Exception:
            pass
order = (best_pq[0], d_order, best_pq[1])
print(f"order={order}  AIC={best_aic:.1f}")

# 학습
model_fit = SARIMAX(df_tv["wl_mokdo"].values,
                    exog=df_tv[ARIMAX_EXOG].values,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False)

# 배치 예측
test_exog  = pd.DataFrame(df_test[ARIMAX_EXOG].values, columns=ARIMAX_EXOG)
fc_result  = model_fit.get_forecast(steps=n_te, exog=test_exog)
pred_batch = np.array(fc_result.predicted_mean)

valid_mask  = ~np.isnan(pred_batch) & ~np.isinf(pred_batch)
print(f"유효 예측: {valid_mask.sum():,}/{n_te:,} ({valid_mask.mean()*100:.1f}%)")

yte_wl  = df_test["wl_mokdo"].values
dt_test = df_test["datetime"].values

results_arx = {}
print("\n=== ARIMAX 결과 (유효 구간) ===")
for h in HORIZONS:
    n   = n_te - h
    p_h = pred_batch[:n]
    y_h = yte_wl[h:h+n]
    d_h = dt_test[h:h+n]

    # NaN/inf 제거
    vm   = ~np.isnan(p_h) & ~np.isinf(p_h)
    p_h, y_h, d_h = p_h[vm], y_h[vm], d_h[vm]

    hw = y_h > 2.6
    if len(p_h) < 10:
        print(f"  {h}h -> 유효 예측 없음")
        results_arx[h] = None
        continue

    r = {
        "rmse":      np.sqrt(mean_squared_error(y_h, p_h)),
        "mae":       mean_absolute_error(y_h, p_h),
        "r2":        r2_score(y_h, p_h),
        "rmse_high": np.sqrt(mean_squared_error(y_h[hw], p_h[hw])) if hw.sum() > 0 else np.nan,
        "n_valid": int(vm.sum()), "n_high": int(hw.sum()),
        "pred": p_h, "yte": y_h, "hw": hw, "dt": d_h,
    }
    results_arx[h] = r
    print(f"  {h}h -> RMSE={r['rmse']:.4f}  MAE={r['mae']:.4f}  R2={r['r2']:.4f}  "
          f"High RMSE={r['rmse_high']:.4f} (n_valid={r['n_valid']}, n_high={r['n_high']})")

# 한계 진단 출력
print("\n[ARIMAX 한계 진단]")
print(f"  Train+Val 최대 수위 : {df_tv['wl_mokdo'].max():.2f}m")
print(f"  Test 최대 수위      : {df_test['wl_mokdo'].max():.2f}m")
print(f"  -> Test에 학습 범위를 {df_test['wl_mokdo'].max()/df_tv['wl_mokdo'].max():.1f}배 초과하는 값 존재")
print(f"  -> 선형 ARIMAX 구조에서 극단값 발산 (NaN/Inf 예측)")
print(f"  -> 비선형 홍수 이벤트 포착 불가 (ARIMAX 구조적 한계)")

# 시각화
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
for ax, h in zip(axes, HORIZONS):
    r = results_arx.get(h)
    if r is None:
        ax.text(0.5, 0.5, "예측 실패", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{h}h — 예측 실패")
        continue
    dt_pd = pd.to_datetime(r["dt"])
    mask  = (dt_pd >= "2023-07-10") & (dt_pd <= "2023-07-20")
    if mask.sum() > 0:
        ax.plot(dt_pd[mask], r["yte"][mask], color="black", lw=1.5, label="실제")
        ax.plot(dt_pd[mask], r["pred"][mask], color="#2ca02c", lw=1.5, ls="--",
                label=f"ARIMAX {h}h")
    ax.axhline(2.6, color="orange", ls=":", lw=1.2, label="주의보 임계(2.6m)")
    ax.set_ylabel("수위 (m)")
    ax.set_title(f"{h}h  RMSE={r['rmse']:.4f}  R2={r['r2']:.4f}  (유효 {r['n_valid']:,}건)")
    ax.legend(loc="upper right", fontsize=8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.xticks(rotation=30)
plt.suptitle("ARIMAX — 2023년 7월 홍수 이벤트 예측 vs 실제", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig32_arimax_test_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, h in zip(axes, HORIZONS):
    r = results_arx.get(h)
    if r is None:
        ax.set_visible(False); continue
    ax.scatter(r["yte"], r["pred"], alpha=0.05, s=5, color="#2ca02c")
    ax.scatter(r["yte"][r["hw"]], r["pred"][r["hw"]], alpha=0.5, s=15,
               color="#d62728", label="고수위")
    lim = max(r["yte"].max(), r["pred"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("실제"); ax.set_ylabel("예측")
    ax.set_title(f"{h}h  R2={r['r2']:.3f}")
    ax.legend(fontsize=8)
plt.suptitle("ARIMAX — 예측 vs 실제 산점도", fontsize=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig33_arimax_scatter.png", dpi=150)
plt.close()
print("시각화 저장 완료")

save_data = {h: {k: v for k, v in r.items() if k not in ["pred","yte","hw","dt"]}
             for h, r in results_arx.items() if r is not None}
with open(ML_DIR / "arimax_results.pkl", "wb") as f:
    pickle.dump({"summary": save_data, "results": results_arx, "order": order,
                 "train_max_wl": df_tv["wl_mokdo"].max(),
                 "test_max_wl":  df_test["wl_mokdo"].max()}, f)
print("=== Step 5 완료 ===")
