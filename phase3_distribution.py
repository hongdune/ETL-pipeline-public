"""Phase 3: 수위 및 강수량 분포 분석"""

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

STATIONS = [
    {"code": 1004645, "name": "수전교"},
    {"code": 1004646, "name": "비도교"},
    {"code": 1004661, "name": "제2괴산교"},
    {"code": 1004670, "name": "추산교"},
    {"code": 1004693, "name": "목도교"},
]
COLORS = ["#1f77b4","#ff7f0e","#bcbd22","#2ca02c","#d62728"]

dfs = {}
for st in STATIONS:
    df = pd.read_csv(DATA_DIR / f"station_{st['code']}.csv", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["season"] = df["month"].map({12:"겨울",1:"겨울",2:"겨울",
                                     3:"봄",4:"봄",5:"봄",
                                     6:"여름",7:"여름",8:"여름",
                                     9:"가을",10:"가을",11:"가을"})
    dfs[st["code"]] = df

warnings_df = pd.read_csv(DATA_DIR / "warnings.csv", parse_dates=["issued_at"])

# ── Fig 7: 관측소별 수위 히스토그램 ────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes_flat = axes.flatten()
for i, st in enumerate(STATIONS):
    ax = axes_flat[i]
    data = dfs[st["code"]]["wl"].dropna()
    ax.hist(data, bins=80, color=COLORS[i], alpha=0.8, edgecolor="none")
    ax.axvline(data.mean(), color="red", ls="--", lw=1.5, label=f"평균 {data.mean():.2f}m")
    ax.axvline(data.median(), color="navy", ls=":", lw=1.5, label=f"중간값 {data.median():.2f}m")
    ax.set_title(f"{st['name']} (n={len(data):,})")
    ax.set_xlabel("수위 (m)")
    ax.set_ylabel("빈도")
    ax.legend(fontsize=8)
axes_flat[5].set_visible(False)
plt.suptitle("관측소별 수위(wl) 분포", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig07_wl_histogram.png", dpi=150)
plt.close()
print("Fig 7 저장 완료")

# ── Fig 8: 관측소별 수위 박스플롯 ──────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
plot_data = [dfs[st["code"]]["wl"].dropna().values for st in STATIONS]
bp = ax.boxplot(plot_data, patch_artist=True, notch=True,
                medianprops=dict(color="red", lw=2))
for patch, color in zip(bp["boxes"], COLORS):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_xticklabels([st["name"] for st in STATIONS])
ax.set_ylabel("수위 (m)")
ax.set_title("관측소별 수위 박스플롯")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig08_wl_boxplot.png", dpi=150)
plt.close()
print("Fig 8 저장 완료")

# ── Fig 9: 강수량 분포 (0mm 비율 + 비영 강수 분포) ──────────────────
df_ref = dfs[1004645].copy()
prec = df_ref["precipitation"].dropna()
zero_pct = (prec == 0).mean() * 100
nonzero = prec[prec > 0]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
# 전체 분포 (log scale)
axes[0].hist(nonzero, bins=100, color="#ff7f0e", alpha=0.8, edgecolor="none")
axes[0].set_yscale("log")
axes[0].set_xlabel("강수량 (mm/h)")
axes[0].set_ylabel("빈도 (log scale)")
axes[0].set_title(f"강수 발생 시 분포\n(0mm 제외, n={len(nonzero):,}, 전체의 {100-zero_pct:.1f}%)")
axes[0].axvline(nonzero.quantile(0.95), color="red", ls="--", label=f"95th: {nonzero.quantile(0.95):.1f}mm")
axes[0].axvline(nonzero.quantile(0.99), color="darkred", ls="--", label=f"99th: {nonzero.quantile(0.99):.1f}mm")
axes[0].legend()

# 0mm vs 비영 파이
axes[1].pie([zero_pct, 100-zero_pct],
            labels=[f"0mm\n({zero_pct:.1f}%)", f">0mm\n({100-zero_pct:.1f}%)"],
            colors=["#aec7e8","#ff7f0e"], autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 12})
axes[1].set_title("강수량 0mm vs 강수 발생 비율")
plt.suptitle("강수량(precipitation) 분포 분석", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig09_precip_distribution.png", dpi=150)
plt.close()
print("Fig 9 저장 완료")

# ── Fig 10: 계절별 수위 분포 (목도교) ─────────────────────────────
df_md = dfs[1004693].copy().dropna(subset=["wl"])
season_order = ["봄","여름","가을","겨울"]
season_colors = {"봄":"#2ca02c","여름":"#d62728","가을":"#ff7f0e","겨울":"#1f77b4"}
fig, ax = plt.subplots(figsize=(10, 5))
for s in season_order:
    data = df_md[df_md["season"]==s]["wl"]
    ax.hist(data, bins=60, alpha=0.6, label=s, color=season_colors[s], density=True)
ax.set_xlabel("수위 (m)")
ax.set_ylabel("밀도")
ax.set_title("목도교 — 계절별 수위 분포")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig10_wl_seasonal_dist.png", dpi=150)
plt.close()
print("Fig 10 저장 완료")

# ── Fig 11: 월별 평균 수위 (관측소별) ─────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(1, 13)
for i, st in enumerate(STATIONS):
    df = dfs[st["code"]].dropna(subset=["wl"])
    monthly_mean = df.groupby("month")["wl"].mean()
    ax.plot(x, monthly_mean.reindex(x), marker="o", label=st["name"],
            color=COLORS[i], lw=2)
ax.set_xlabel("월")
ax.set_ylabel("평균 수위 (m)")
ax.set_title("관측소별 월별 평균 수위")
ax.set_xticks(x)
ax.set_xticklabels([f"{m}월" for m in x])
ax.legend()
ax.axvspan(6.5, 8.5, alpha=0.1, color="red", label="장마·홍수 시기")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig11_wl_monthly_mean.png", dpi=150)
plt.close()
print("Fig 11 저장 완료")

# ── Fig 12: 월별 평균 강수량 ────────────────────────────────────────
df_ref = dfs[1004645].copy().dropna(subset=["precipitation"])
monthly_prec = df_ref.groupby("month")["precipitation"].mean()
fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(x, monthly_prec.reindex(x), color="#1f77b4", alpha=0.8)
ax.set_xlabel("월")
ax.set_ylabel("시간당 평균 강수량 (mm/h)")
ax.set_title("월별 시간당 평균 강수량")
ax.set_xticks(x)
ax.set_xticklabels([f"{m}월" for m in x])
ax.axvspan(6.5, 8.5, alpha=0.1, color="red")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig12_precip_monthly_mean.png", dpi=150)
plt.close()
print("Fig 12 저장 완료")

# ── Fig 13: 연도별 수위 분포 비교 (목도교) ────────────────────────
df_md = dfs[1004693].copy().dropna(subset=["wl"])
year_colors = {2020:"#d62728",2021:"#1f77b4",2022:"#2ca02c",2023:"#ff7f0e"}
fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
for ax, yr in zip(axes, [2020,2021,2022,2023]):
    data = df_md[df_md["year"]==yr]["wl"]
    ax.hist(data, bins=60, color=year_colors[yr], alpha=0.8, orientation="vertical", density=True)
    ax.set_title(f"{yr}년\n(n={len(data):,})")
    ax.set_xlabel("수위 (m)")
    if ax == axes[0]:
        ax.set_ylabel("밀도")
    ax.axvline(data.mean(), color="black", ls="--", lw=1.2)
plt.suptitle("목도교 — 연도별 수위 분포", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig13_wl_yearly_dist.png", dpi=150)
plt.close()
print("Fig 13 저장 완료")

# ── Fig 14: 연도별 강수량 분포 비교 ────────────────────────────────
df_ref = dfs[1004645].copy()
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, yr in zip(axes, [2020,2021,2022,2023]):
    data = df_ref[df_ref["year"]==yr]["precipitation"].dropna()
    nonzero = data[data > 0]
    ax.hist(nonzero, bins=60, color=year_colors[yr], alpha=0.8, density=True)
    ax.set_title(f"{yr}년\n최대 {nonzero.max():.1f}mm")
    ax.set_xlabel("강수량 (mm)")
    if ax == axes[0]:
        ax.set_ylabel("밀도")
    ax.set_yscale("log")
plt.suptitle("연도별 강수 발생 시 강수량 분포 (0mm 제외)", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig14_precip_yearly_dist.png", dpi=150)
plt.close()
print("Fig 14 저장 완료")

# ── 통계 출력 ─────────────────────────────────────────────────────
print("\n=== 관측소별 수위 기초 통계 ===")
for st in STATIONS:
    data = dfs[st["code"]]["wl"].dropna()
    q = data.quantile([0.25,0.5,0.75,0.95,0.99])
    print(f"  {st['name']}: mean={data.mean():.3f}  std={data.std():.3f}  "
          f"max={data.max():.2f}  95th={q[0.95]:.2f}  99th={q[0.99]:.2f}")

print("\n=== 강수량 기초 통계 ===")
prec = dfs[1004645]["precipitation"].dropna()
nonzero = prec[prec>0]
print(f"  전체: mean={prec.mean():.4f}  0mm 비율={((prec==0).mean()*100):.1f}%")
print(f"  강수시: mean={nonzero.mean():.3f}  max={nonzero.max():.1f}  "
      f"95th={nonzero.quantile(0.95):.1f}  99th={nonzero.quantile(0.99):.1f}")

print("\n=== 연도별 수위 최댓값 (목도교) ===")
df_md = dfs[1004693].dropna(subset=["wl"])
for yr in [2020,2021,2022,2023]:
    data = df_md[df_md["year"]==yr]["wl"]
    print(f"  {yr}: max={data.max():.2f}m  mean={data.mean():.3f}m  std={data.std():.3f}")

print("\n=== 연도별 최대 강수량 ===")
for yr in [2020,2021,2022,2023]:
    data = dfs[1004645][dfs[1004645]["year"]==yr]["precipitation"].dropna()
    print(f"  {yr}: max={data.max():.1f}mm  mean>0={data[data>0].mean():.3f}mm")

print("\n=== Phase 3 완료 ===")
