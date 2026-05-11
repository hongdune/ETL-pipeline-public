"""Phase 6: 예측 모델링을 위한 피처 설계 및 데이터셋 구성"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path("data")
FIG_DIR = Path("outputs/figures")

# ── 데이터 로드 ────────────────────────────────────────────────────
dfs = {}
for code in [1004645, 1004646, 1004670, 1004693]:  # 제2괴산교 제외
    df = pd.read_csv(DATA_DIR / f"station_{code}.csv", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    dfs[code] = df

warnings_df = pd.read_csv(DATA_DIR / "warnings.csv", parse_dates=["issued_at"])

# ── 피처 데이터셋 구성 ────────────────────────────────────────────
# 기준: 목도교(1004693) 타겟, 공통 기상 데이터(수전교 기준)
df_target = dfs[1004693][["datetime","wl"]].rename(columns={"wl": "wl_mokdo"})
df_prec_raw = dfs[1004645][["datetime","precipitation","temp","wind_speed","humidity"]]

# 강수 누적 피처
df_prec = df_prec_raw.copy().sort_values("datetime").reset_index(drop=True)
for h in [1, 3, 6, 12, 24, 48]:
    df_prec[f"prec_roll{h}h"] = df_prec["precipitation"].rolling(h, min_periods=1).sum()

# 강수 lag 피처 (6, 9, 12h)
for lag in [6, 9, 12]:
    df_prec[f"prec_lag{lag}h"] = df_prec["precipitation"].shift(lag)

# 상류 수위 피처
df_upstream = dfs[1004645][["datetime","wl"]].rename(columns={"wl": "wl_sujeon"})
df_upstream2 = dfs[1004646][["datetime","wl"]].rename(columns={"wl": "wl_bido"})
df_upstream3 = dfs[1004670][["datetime","wl"]].rename(columns={"wl": "wl_chusan"})

# 시간 피처 기반 데이터 (목도교 기준)
df_all = df_target.merge(df_prec, on="datetime", how="inner")
df_all = df_all.merge(df_upstream, on="datetime", how="left")
df_all = df_all.merge(df_upstream2, on="datetime", how="left")
df_all = df_all.merge(df_upstream3, on="datetime", how="left")

df_all = df_all.sort_values("datetime").reset_index(drop=True)
df_all["hour"] = df_all["datetime"].dt.hour
df_all["month"] = df_all["datetime"].dt.month
df_all["dayofweek"] = df_all["datetime"].dt.dayofweek
df_all["season_num"] = df_all["month"].map({12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3})

# 수위 변화량 (이전 시각 대비)
df_all["wl_diff1h"] = df_all["wl_mokdo"].diff(1)
df_all["wl_lag1h"] = df_all["wl_mokdo"].shift(1)
df_all["wl_lag3h"] = df_all["wl_mokdo"].shift(3)
df_all["wl_lag6h"] = df_all["wl_mokdo"].shift(6)

# 이진 타겟: 주의보 발령 여부 (±1h 내)
warning_issue_times = set(warnings_df[warnings_df["content"].str.contains("발령")]["issued_at"])
def is_near_warning(dt):
    for wt in warning_issue_times:
        if abs((dt - wt).total_seconds()) <= 3600:
            return 1
    return 0
df_all["warning_label"] = df_all["datetime"].apply(is_near_warning)

# 예측 타겟 생성 (1h, 3h, 6h 후 수위)
for h in [1, 3, 6]:
    df_all[f"wl_next{h}h"] = df_all["wl_mokdo"].shift(-h)

# ── 최종 데이터셋 정리 ─────────────────────────────────────────────
FEATURE_COLS = [
    # 강수 피처
    "precipitation",
    "prec_roll1h", "prec_roll3h", "prec_roll6h", "prec_roll12h", "prec_roll24h", "prec_roll48h",
    "prec_lag6h", "prec_lag9h", "prec_lag12h",
    # 기상 피처
    "temp", "wind_speed", "humidity",
    # 현재 수위 및 lag
    "wl_mokdo", "wl_lag1h", "wl_lag3h", "wl_lag6h", "wl_diff1h",
    # 상류 수위
    "wl_sujeon", "wl_bido", "wl_chusan",
    # 시간 피처
    "hour", "month", "season_num",
]
TARGET_COLS = ["wl_next1h", "wl_next3h", "wl_next6h", "warning_label"]

df_model = df_all[["datetime"] + FEATURE_COLS + TARGET_COLS].dropna(subset=["wl_mokdo","wl_next1h"])
df_model.to_csv(DATA_DIR / "model_dataset.csv", index=False, encoding="utf-8-sig")

print(f"모델 데이터셋 크기: {df_model.shape}")
print(f"피처 수: {len(FEATURE_COLS)}")
print(f"타겟: {TARGET_COLS}")
print(f"기간: {df_model['datetime'].min().date()} ~ {df_model['datetime'].max().date()}")
print(f"결측 비율 (wl_next1h): {df_model['wl_next1h'].isna().mean()*100:.2f}%")

# ── Fig 23: 피처 상관 히트맵 ─────────────────────────────────────
corr_features = [
    "precipitation","prec_roll6h","prec_roll12h","prec_roll24h",
    "temp","humidity","wl_mokdo","wl_lag1h","wl_lag6h",
    "wl_sujeon","wl_bido","wl_chusan","wl_next1h","wl_next3h","wl_next6h"
]
corr_data = df_model[corr_features].dropna()
corr_matrix = corr_data.corr()

fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, square=True, ax=ax, linewidths=0.5,
            annot_kws={"size": 8})
ax.set_title("주요 피처 간 상관 행렬\n(하삼각: Pearson r)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig23_feature_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 23 저장 완료")

# ── Fig 24: 각 피처와 wl_next6h 상관계수 막대 ─────────────────────
feature_target_corr = {}
for col in FEATURE_COLS:
    sub = df_model[[col, "wl_next6h"]].dropna()
    if len(sub) > 100 and sub[col].std() > 0:
        r = sub[col].corr(sub["wl_next6h"])
        feature_target_corr[col] = r

sorted_corr = sorted(feature_target_corr.items(), key=lambda x: abs(x[1]), reverse=True)
labels = [x[0] for x in sorted_corr]
values = [x[1] for x in sorted_corr]
colors = ["#d62728" if v > 0 else "#1f77b4" for v in values]

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(range(len(labels)), values, color=colors, alpha=0.8)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("Pearson r (vs 6h 후 수위)")
ax.set_title("피처별 6h 후 목도교 수위와의 상관계수\n(절댓값 기준 정렬)")
ax.axvline(0, color="black", lw=0.8)
ax.axvline(0.5, color="gray", ls="--", alpha=0.5)
ax.axvline(-0.5, color="gray", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig24_feature_importance_corr.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 24 저장 완료")

# ── Fig 25: 예측 horizon별 타겟 수위 분포 ────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
for ax, col, h in zip(axes, ["wl_next1h","wl_next3h","wl_next6h"], [1,3,6]):
    data = df_model[col].dropna()
    ax.hist(data, bins=80, color=["#1f77b4","#ff7f0e","#d62728"][h//3], alpha=0.8)
    ax.axvline(data.mean(), color="red", ls="--", lw=1.5, label=f"mean={data.mean():.3f}")
    ax.axvline(2.6, color="darkred", ls=":", lw=2, label="주의보 임계(~2.6m)")
    ax.set_xlabel("수위 (m)")
    ax.set_ylabel("빈도")
    ax.set_title(f"{h}h 후 수위 분포")
    ax.legend(fontsize=8)
plt.suptitle("예측 타겟(N시간 후 수위) 분포", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig25_target_distribution.png", dpi=150)
plt.close()
print("Fig 25 저장 완료")

# ── 상위 피처 출력 ──────────────────────────────────────────────
print("\n=== 6h 후 수위와 상관 높은 Top 10 피처 ===")
for rank, (feat, r) in enumerate(sorted_corr[:10], 1):
    print(f"  {rank:2d}. {feat:<25} r = {r:.4f}")

print("\n=== 피처 그룹별 설계 요약 ===")
groups = {
    "강수량 피처": ["precipitation","prec_roll6h","prec_roll12h","prec_roll24h","prec_lag6h"],
    "수위 lag 피처": ["wl_mokdo","wl_lag1h","wl_lag6h","wl_diff1h"],
    "상류 수위 피처": ["wl_sujeon","wl_bido","wl_chusan"],
    "기상 피처": ["temp","humidity","wind_speed"],
    "시간 피처": ["hour","month","season_num"],
}
for gname, feats in groups.items():
    print(f"\n  [{gname}]")
    for f in feats:
        if f in feature_target_corr:
            print(f"    {f:<25} r(vs 6h수위) = {feature_target_corr[f]:.4f}")

print("\n=== Phase 6 완료 ===")
