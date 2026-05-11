"""Phase 2: 결측치 분석"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path("data")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

STATIONS = [
    {"code": 1004645, "name": "수전교"},
    {"code": 1004646, "name": "비도교"},
    {"code": 1004661, "name": "제2괴산교"},
    {"code": 1004670, "name": "추산교"},
    {"code": 1004693, "name": "목도교"},
]

# ── 데이터 로드 ───────────────────────────────────────────────────
dfs = {}
for st in STATIONS:
    df = pd.read_csv(DATA_DIR / f"station_{st['code']}.csv", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    dfs[st["code"]] = df

warnings_df = pd.read_csv(DATA_DIR / "warnings.csv", parse_dates=["issued_at"])

# ── Fig 1: 관측소별 수위 결측률 바 차트 ──────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
names = [s["name"] for s in STATIONS]
null_pcts = [dfs[s["code"]]["wl"].isna().mean() * 100 for s in STATIONS]
colors = ["#d62728" if p > 50 else "#ff7f0e" if p > 10 else "#2ca02c" for p in null_pcts]
bars = ax.bar(names, null_pcts, color=colors)
for bar, pct in zip(bars, null_pcts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_ylabel("수위 결측률 (%)")
ax.set_title("관측소별 수위(wl) 결측률")
ax.set_ylim(0, 70)
ax.axhline(10, ls="--", color="gray", alpha=0.5, label="10% 기준선")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig01_missing_rate_by_station.png", dpi=150)
plt.close()
print("Fig 1 저장 완료")

# ── Fig 2: 월별 결측 히트맵 (주요 4개 관측소) ─────────────────────
target_stations = [s for s in STATIONS if s["code"] != 1004661]
fig, axes = plt.subplots(4, 1, figsize=(14, 10))
for ax, st in zip(axes, target_stations):
    df = dfs[st["code"]].copy()
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    pivot = df.groupby(["year","month"])["wl"].apply(lambda x: x.isna().mean() * 100).unstack()
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", vmin=0, vmax=100,
                annot=True, fmt=".0f", linewidths=0.5, cbar=True,
                cbar_kws={"label": "결측률(%)"})
    ax.set_title(f"{st['name']} ({st['code']}) — 연/월별 수위 결측률(%)")
    ax.set_xlabel("")
    ax.set_ylabel("연도")
plt.suptitle("관측소별 연/월별 수위 결측률 히트맵", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig02_missing_heatmap_monthly.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 2 저장 완료")

# ── Fig 3: 제2괴산교 결측 패턴 (월별) ────────────────────────────
df_2k = dfs[1004661].copy()
df_2k["year"] = df_2k["datetime"].dt.year
df_2k["month"] = df_2k["datetime"].dt.month
pivot_2k = df_2k.groupby(["year","month"])["wl"].apply(lambda x: x.isna().mean() * 100).unstack()
fig, ax = plt.subplots(figsize=(12, 3.5))
sns.heatmap(pivot_2k, ax=ax, cmap="YlOrRd", vmin=0, vmax=100,
            annot=True, fmt=".0f", linewidths=0.5, cbar=True,
            cbar_kws={"label": "결측률(%)"})
ax.set_title("제2괴산교(1004661) — 연/월별 수위 결측률 (is_missing 불일치 관측소)")
ax.set_xlabel("월")
ax.set_ylabel("연도")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig03_missing_heatmap_2k.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 3 저장 완료")

# ── Fig 4: 시간대별 결측 패턴 (목도교) ────────────────────────────
df_md = dfs[1004693].copy()
df_md["hour"] = df_md["datetime"].dt.hour
hourly_miss = df_md.groupby("hour")["wl"].apply(lambda x: x.isna().mean() * 100)
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(hourly_miss.index, hourly_miss.values, color="#1f77b4")
ax.set_xlabel("시간 (시)")
ax.set_ylabel("결측률 (%)")
ax.set_title("목도교 — 시간대별 수위 결측률")
ax.set_xticks(range(0, 24))
plt.tight_layout()
plt.savefig(FIG_DIR / "fig04_missing_hourly_mokdo.png", dpi=150)
plt.close()
print("Fig 4 저장 완료")

# ── Fig 5: 홍수 특보 기간과 결측 겹침 (목도교 + 비도교) ──────────
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for ax, code, name in zip(axes, [1004693, 1004646], ["목도교", "비도교"]):
    df = dfs[code].copy()
    df = df.set_index("datetime")
    is_null = df["wl"].isna().astype(int)
    ax.fill_between(df.index, is_null, alpha=0.4, color="#d62728", label="결측 구간")
    # 홍수 특보 표시
    for _, row in warnings_df.iterrows():
        ax.axvline(row["issued_at"], color="navy", alpha=0.7, lw=1.2)
    ax.set_ylabel("결측(1=결측)")
    ax.set_title(f"{name} — 수위 결측 구간 vs 홍수 특보 발령 시각(세로선)")
    ax.legend(loc="upper right")
ax.set_xlabel("날짜")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig05_missing_vs_warnings.png", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 5 저장 완료")

# ── Fig 6: 강수량 결측 월별 패턴 ─────────────────────────────────
df_ref = dfs[1004645].copy()
df_ref["ym"] = df_ref["datetime"].dt.to_period("M").astype(str)
prec_null_monthly = df_ref.groupby("ym")["precipitation"].apply(lambda x: x.isna().sum())
non_zero = prec_null_monthly[prec_null_monthly > 0]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(range(len(non_zero)), non_zero.values, color="#ff7f0e")
ax.set_xticks(range(len(non_zero)))
ax.set_xticklabels(non_zero.index, rotation=45, ha="right")
ax.set_ylabel("결측 건수")
ax.set_title("강수량(precipitation) 결측 발생 월 (5개 관측소 공통)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig06_precip_missing_monthly.png", dpi=150)
plt.close()
print("Fig 6 저장 완료")

# ── 텍스트 분석 출력 ─────────────────────────────────────────────
print("\n=== 홍수 특보 기간 중 목도교 결측 겹침 분석 ===")
df_md2 = dfs[1004693].set_index("datetime")
for _, row in warnings_df.iterrows():
    t = row["issued_at"]
    window = df_md2.loc[t - pd.Timedelta(hours=6): t + pd.Timedelta(hours=6)]
    null_cnt = window["wl"].isna().sum()
    print(f"  {t.strftime('%Y-%m-%d %H:%M')} [{row['content'][:10]}] → ±6h 결측: {null_cnt}건")

print("\n=== 제2괴산교 결측 연속 구간 탐지 ===")
df_2k2 = dfs[1004661].copy()
df_2k2["is_null"] = df_2k2["wl"].isna()
# 연속 결측 구간 계산
df_2k2["block"] = (df_2k2["is_null"] != df_2k2["is_null"].shift()).cumsum()
null_blocks = df_2k2[df_2k2["is_null"]].groupby("block")["datetime"].agg(["min","max"])
null_blocks["hours"] = (null_blocks["max"] - null_blocks["min"]).dt.total_seconds() / 3600
long_blocks = null_blocks[null_blocks["hours"] > 24*30].sort_values("hours", ascending=False)
print(f"  30일 이상 연속 결측 구간: {len(long_blocks)}개")
for _, b in long_blocks.iterrows():
    print(f"    {b['min'].date()} ~ {b['max'].date()} ({b['hours']/24:.0f}일)")

print("\n=== Phase 2 완료 ===")
