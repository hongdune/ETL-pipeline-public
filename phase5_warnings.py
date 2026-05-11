"""Phase 5: 홍수 특보 연계 분석"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path("data")
FIG_DIR = Path("outputs/figures")

dfs = {}
for code in [1004645, 1004646, 1004661, 1004670, 1004693]:
    df = pd.read_csv(DATA_DIR / f"station_{code}.csv", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    dfs[code] = df

warnings_df = pd.read_csv(DATA_DIR / "warnings.csv", parse_dates=["issued_at"])
warnings_df = warnings_df.sort_values("issued_at").reset_index(drop=True)

# 강수 데이터 (공통)
df_prec = dfs[1004645][["datetime","precipitation"]].copy()
for h in [6, 12, 24]:
    df_prec[f"prec_roll{h}h"] = df_prec["precipitation"].rolling(h, min_periods=1).sum()

df_md = dfs[1004693][["datetime","wl"]].merge(df_prec, on="datetime", how="inner")

# ── 홍수 이벤트 구분 (발령~해제 기간) ───────────────────────────
# 특보 이벤트를 발령(+변경)과 해제로 쌍으로 묶기
events = []
issue_time = None
for _, row in warnings_df.iterrows():
    content = row["content"]
    if "발령" in content and issue_time is None:
        issue_time = row["issued_at"]
        event_type = "경보" if "경보" in content else "주의보"
    elif "해제" in content and issue_time is not None:
        events.append({"start": issue_time, "end": row["issued_at"], "type": event_type})
        issue_time = None

print(f"홍수 이벤트 (발령~해제 쌍): {len(events)}건")
for ev in events:
    dur = (ev["end"] - ev["start"]).total_seconds() / 3600
    print(f"  {ev['start'].strftime('%Y-%m-%d %H:%M')} ~ {ev['end'].strftime('%Y-%m-%d %H:%M')} "
          f"({dur:.1f}h) [{ev['type']}]")

# ── Fig 20: 각 홍수 이벤트별 수위+강수 시계열 ──────────────────────
n_events = len(events)
fig, axes = plt.subplots(n_events, 1, figsize=(14, 4.5 * n_events))
if n_events == 1:
    axes = [axes]

for ax, ev in zip(axes, events):
    window_start = ev["start"] - pd.Timedelta(hours=48)
    window_end = ev["end"] + pd.Timedelta(hours=24)
    mask = (df_md["datetime"] >= window_start) & (df_md["datetime"] <= window_end)
    df_ev = df_md[mask]

    ax2 = ax.twinx()
    ax2.bar(df_ev["datetime"], df_ev["precipitation"],
            color="#1f77b4", alpha=0.5, width=0.04, label="강수량")
    ax2.set_ylabel("강수량 (mm/h)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    ax.plot(df_ev["datetime"], df_ev["wl"], color="#d62728", lw=2, label="수위(목도교)")
    ax.axvspan(ev["start"], ev["end"], alpha=0.15, color="red", label="특보 기간")
    ax.axvline(ev["start"], color="red", ls="--", lw=1.5)
    ax.axvline(ev["end"], color="darkgreen", ls="--", lw=1.5)
    ax.set_ylabel("수위 (m)", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")

    dur = (ev["end"] - ev["start"]).total_seconds() / 3600
    max_wl = df_ev["wl"].max()
    ax.set_title(f"[{ev['type']}] {ev['start'].strftime('%Y-%m-%d')} ~ "
                 f"{ev['end'].strftime('%Y-%m-%d')} ({dur:.0f}h) | 최대 수위: {max_wl:.2f}m")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

plt.suptitle("홍수 특보 이벤트별 수위·강수 시계열 (발령 48h 전~해제 24h 후)", fontsize=13, y=1.001)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig20_event_timeseries.png", dpi=120, bbox_inches="tight")
plt.close()
print("Fig 20 저장 완료")

# ── 발령 시점 수위 분석 ──────────────────────────────────────────
warning_wl = []
for _, row in warnings_df.iterrows():
    t = row["issued_at"]
    # 가장 가까운 시각 데이터 검색 (±1h)
    mask = abs(df_md["datetime"] - t) <= pd.Timedelta(hours=1)
    nearby = df_md[mask]
    if len(nearby) > 0:
        wl_val = nearby.iloc[(nearby["datetime"] - t).abs().argsort()].iloc[0]["wl"]
        warning_wl.append({
            "issued_at": t,
            "content": row["content"],
            "wl_at_issue": wl_val,
            "type": "경보" if "경보" in row["content"] else "주의보"
        })
warning_wl_df = pd.DataFrame(warning_wl)

print("\n=== 발령 시점 목도교 수위 ===")
print(warning_wl_df[["issued_at","content","wl_at_issue"]].to_string(index=False))

# ── Fig 21: 발령 유형별 수위 분포 ────────────────────────────────
issue_types = {
    "주의보 발령": warning_wl_df[warning_wl_df["content"].str.contains("주의보") & warning_wl_df["content"].str.contains("발령")]["wl_at_issue"],
    "경보 변경발령": warning_wl_df[warning_wl_df["content"].str.contains("경보") & warning_wl_df["content"].str.contains("발령")]["wl_at_issue"],
    "해제": warning_wl_df[warning_wl_df["content"].str.contains("해제")]["wl_at_issue"],
}

fig, ax = plt.subplots(figsize=(9, 5))
colors_t = ["#ff7f0e","#d62728","#2ca02c"]
for i, (label, data) in enumerate(issue_types.items()):
    ax.scatter([label]*len(data), data, s=80, alpha=0.8, color=colors_t[i], zorder=5)
    if len(data) > 0:
        ax.axhline(data.mean(), xmin=i/3+0.03, xmax=(i+1)/3-0.03,
                   color=colors_t[i], ls="--", lw=2)

ax.set_ylabel("목도교 수위 (m)")
ax.set_title("특보 발령 유형별 목도교 수위 분포")
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig21_warning_wl_by_type.png", dpi=150)
plt.close()
print("Fig 21 저장 완료")

# ── Fig 22: 발령 전 N시간 강수 패턴 ─────────────────────────────
# 주의보 발령 시점 전 12h 강수 vs 일반 시간대 비교
issue_times = warnings_df[warnings_df["content"].str.contains("발령")]["issued_at"]
random_times = df_md.sample(n=len(issue_times)*10, random_state=42)["datetime"]

def get_prec_window(times, hours=12):
    result = []
    for t in times:
        mask = (df_prec["datetime"] >= t - pd.Timedelta(hours=hours)) & (df_prec["datetime"] < t)
        total = df_prec[mask]["precipitation"].sum()
        result.append(total)
    return result

issue_prec = get_prec_window(issue_times)
random_prec = get_prec_window(random_times.values)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(random_prec, bins=40, alpha=0.6, color="#1f77b4", density=True, label="일반 시간대")
ax.hist(issue_prec, bins=15, alpha=0.8, color="#d62728", density=True, label="특보 발령 전 12h")
ax.set_xlabel("선행 12h 누적 강수량 (mm)")
ax.set_ylabel("밀도")
ax.set_title("특보 발령 전 12시간 누적 강수량 vs 일반 시간대 비교")
ax.legend()
ax.text(0.6, 0.8, f"발령 평균: {np.mean(issue_prec):.1f}mm\n일반 평균: {np.mean(random_prec):.1f}mm",
        transform=ax.transAxes, fontsize=10, bbox=dict(boxstyle="round", fc="white"))
plt.tight_layout()
plt.savefig(FIG_DIR / "fig22_prec_before_warning.png", dpi=150)
plt.close()
print("Fig 22 저장 완료")

# ── 임계 수위 추정 ─────────────────────────────────────────────
print("\n=== 임계 수위 추정 (목도교) ===")
issue_wl = warning_wl_df[warning_wl_df["content"].str.contains("주의보.*발령", regex=True)]["wl_at_issue"]
alert_wl = warning_wl_df[warning_wl_df["content"].str.contains("경보.*발령", regex=True)]["wl_at_issue"]

if len(issue_wl) > 0:
    print(f"  주의보 발령 시 수위: min={issue_wl.min():.2f}  mean={issue_wl.mean():.2f}  max={issue_wl.max():.2f}m")
if len(alert_wl) > 0:
    print(f"  경보 발령 시 수위:   min={alert_wl.min():.2f}  mean={alert_wl.mean():.2f}  max={alert_wl.max():.2f}m")
print(f"\n  선행 12h 누적 강수량:")
print(f"    발령 전: mean={np.mean(issue_prec):.1f}mm  max={max(issue_prec):.1f}mm")
print(f"    일반: mean={np.mean(random_prec):.1f}mm")

print("\n=== Phase 5 완료 ===")
