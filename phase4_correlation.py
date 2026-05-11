"""Phase 4: 강수량-수위 상관 분석"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path("data")
FIG_DIR = Path("outputs/figures")

STATIONS = [
    {"code": 1004645, "name": "수전교"},
    {"code": 1004646, "name": "비도교"},
    {"code": 1004661, "name": "제2괴산교"},
    {"code": 1004670, "name": "추산교"},
    {"code": 1004693, "name": "목도교"},
]

dfs = {}
for st in STATIONS:
    df = pd.read_csv(DATA_DIR / f"station_{st['code']}.csv", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    dfs[st["code"]] = df

# 목도교를 주 타겟으로 사용
df_md = dfs[1004693].copy()
df_prec = dfs[1004645][["datetime","precipitation"]].copy()  # 공통 기상 데이터

# ── 누적 강수량 피처 생성 ────────────────────────────────────────
df_prec = df_prec.sort_values("datetime").reset_index(drop=True)
for h in [1, 3, 6, 12, 24]:
    df_prec[f"prec_roll{h}h"] = df_prec["precipitation"].rolling(h, min_periods=1).sum()

# 목도교와 병합
df_main = df_md[["datetime","wl"]].merge(df_prec, on="datetime", how="inner")
df_main = df_main.dropna()

# ── Fig 15: 동시각 강수량 vs 수위 산점도 ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
# 전체
ax = axes[0]
ax.scatter(df_main["precipitation"], df_main["wl"], alpha=0.05, s=5, color="#1f77b4")
ax.set_xlabel("강수량 (mm/h)")
ax.set_ylabel("수위 (m)")
ax.set_title("동시각 강수량 vs 수위 (목도교, 전체)")
r, p = stats.pearsonr(df_main["precipitation"], df_main["wl"])
ax.text(0.05, 0.92, f"Pearson r = {r:.3f}", transform=ax.transAxes, fontsize=11)

# 강수 발생 시만
ax = axes[1]
df_wet = df_main[df_main["precipitation"] > 0]
ax.scatter(df_wet["precipitation"], df_wet["wl"], alpha=0.1, s=8, color="#d62728")
ax.set_xlabel("강수량 (mm/h)")
ax.set_ylabel("수위 (m)")
ax.set_title(f"동시각 강수량 vs 수위 (강수 발생 시, n={len(df_wet):,})")
r2, p2 = stats.pearsonr(df_wet["precipitation"], df_wet["wl"])
ax.text(0.05, 0.92, f"Pearson r = {r2:.3f}", transform=ax.transAxes, fontsize=11)

plt.suptitle("동시각 강수량 vs 목도교 수위", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig15_scatter_precip_wl.png", dpi=150)
plt.close()
print("Fig 15 저장 완료")

# ── Fig 16: 누적 강수량별 상관계수 비교 ─────────────────────────────
lag_hours = list(range(0, 49))
corr_vals = []
for lag in lag_hours:
    if lag == 0:
        col = "precipitation"
    else:
        col_name = f"prec_lag{lag}"
        df_main[col_name] = df_main["precipitation"].shift(lag)
        col = col_name
    sub = df_main[["wl", col]].dropna()
    r, _ = stats.pearsonr(sub[col], sub["wl"])
    corr_vals.append(r)

# 누적 강수량 상관
roll_corrs = {}
for h in [1, 3, 6, 12, 24]:
    col = f"prec_roll{h}h"
    if col in df_main.columns:
        r, _ = stats.pearsonr(df_main[col].dropna(), df_main.loc[df_main[col].notna(), "wl"])
        roll_corrs[f"{h}h 누적"] = r

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Cross-correlation
ax = axes[0]
ax.plot(lag_hours, corr_vals, marker="o", ms=4, color="#1f77b4")
ax.axhline(0, color="gray", lw=0.8)
best_lag = lag_hours[np.argmax(corr_vals)]
best_corr = max(corr_vals)
ax.axvline(best_lag, color="red", ls="--", label=f"최대 r={best_corr:.3f} (lag={best_lag}h)")
ax.set_xlabel("강수 시차 (시간)")
ax.set_ylabel("Pearson r")
ax.set_title("강수량 시차(lag)별 목도교 수위와의 상관계수")
ax.legend()
ax.set_xticks(range(0, 49, 6))

# 누적 강수량 상관
ax = axes[1]
labels = list(roll_corrs.keys())
values = list(roll_corrs.values())
bars = ax.bar(labels, values, color=["#aec7e8","#1f77b4","#ff7f0e","#d62728","#2ca02c"])
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f"{v:.3f}", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Pearson r")
ax.set_title("누적 강수량별 목도교 수위와의 상관계수")
ax.set_ylim(0, max(values)*1.15)

plt.suptitle("강수-수위 상관 분석 (목도교)", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig16_corr_lag_rolling.png", dpi=150)
plt.close()
print("Fig 16 저장 완료")
print(f"  최대 상관: lag={best_lag}h, r={best_corr:.4f}")
print(f"  누적 강수량 상관: {roll_corrs}")

# ── Fig 17: 상류-하류 수위 상관 (라그별) ──────────────────────────
# 상류: 추산교(1004670), 비도교(1004646), 수전교(1004645) → 하류: 목도교(1004693)
upstream_stations = [
    {"code": 1004670, "name": "추산교"},
    {"code": 1004646, "name": "비도교"},
    {"code": 1004645, "name": "수전교"},
]

fig, ax = plt.subplots(figsize=(12, 5))
colors_up = ["#2ca02c","#ff7f0e","#1f77b4"]
lag_hours2 = list(range(0, 25))

for st, col in zip(upstream_stations, colors_up):
    df_up = dfs[st["code"]][["datetime","wl"]].rename(columns={"wl": "wl_up"})
    merged = df_md[["datetime","wl"]].merge(df_up, on="datetime", how="inner").dropna()
    corr_list = []
    for lag in lag_hours2:
        merged[f"wl_up_lag{lag}"] = merged["wl_up"].shift(lag)
        sub = merged[["wl", f"wl_up_lag{lag}"]].dropna()
        if len(sub) < 100:
            corr_list.append(np.nan)
        else:
            r, _ = stats.pearsonr(sub[f"wl_up_lag{lag}"], sub["wl"])
            corr_list.append(r)
    ax.plot(lag_hours2, corr_list, marker="o", ms=4, color=col, label=st["name"])

ax.set_xlabel("상류 수위 시차 (시간)")
ax.set_ylabel("Pearson r (상류 수위 → 목도교 수위)")
ax.set_title("상류 관측소 수위와 목도교 수위의 시차별 상관계수")
ax.legend()
ax.set_xticks(range(0, 25, 2))
ax.axhline(0, color="gray", lw=0.8)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig17_upstream_wl_lag_corr.png", dpi=150)
plt.close()
print("Fig 17 저장 완료")

# ── Fig 18: 홍수 이벤트 특화 — 강수 vs 수위 시계열 (2023년 7월) ──
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
mask = (df_main["datetime"] >= "2023-07-10") & (df_main["datetime"] <= "2023-07-20")
df_event = df_main[mask]

ax1 = axes[0]
ax1.bar(df_event["datetime"], df_event["precipitation"], color="#1f77b4", alpha=0.7, width=0.04, label="강수량")
ax1.set_ylabel("강수량 (mm/h)")
ax1.legend(loc="upper left")
ax1.set_title("2023년 7월 홍수 이벤트 — 강수량 vs 목도교 수위")

ax2 = axes[1]
ax2.plot(df_event["datetime"], df_event["wl"], color="#d62728", lw=2, label="수위")
ax2.set_ylabel("수위 (m)")
ax2.set_xlabel("날짜")
ax2.legend(loc="upper left")

import matplotlib.dates as mdates
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig18_event_2023jul.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 18 저장 완료")

# ── Fig 19: 6h 누적 강수 vs 수위 산점도 ──────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
df_plot = df_main[["prec_roll6h","wl"]].dropna()
scatter = ax.scatter(df_plot["prec_roll6h"], df_plot["wl"],
                     alpha=0.05, s=5, c=df_plot["wl"], cmap="RdYlBu_r")
plt.colorbar(scatter, ax=ax, label="수위 (m)")
r6, _ = stats.pearsonr(df_plot["prec_roll6h"], df_plot["wl"])
ax.set_xlabel("6시간 누적 강수량 (mm)")
ax.set_ylabel("수위 (m)")
ax.set_title(f"6h 누적 강수량 vs 목도교 수위\n(Pearson r = {r6:.3f})")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig19_roll6h_vs_wl.png", dpi=150)
plt.close()
print("Fig 19 저장 완료")

# ── 상관계수 요약 출력 ────────────────────────────────────────────
print("\n=== 강수량 시차별 최고 상관계수 (목도교) ===")
sorted_lags = sorted(zip(lag_hours, corr_vals), key=lambda x: x[1], reverse=True)[:5]
for lag, r in sorted_lags:
    print(f"  lag={lag:2d}h : r={r:.4f}")

print("\n=== 누적 강수량 상관계수 (목도교) ===")
for k, v in roll_corrs.items():
    print(f"  {k}: r={v:.4f}")

print("\n=== Phase 4 완료 ===")
