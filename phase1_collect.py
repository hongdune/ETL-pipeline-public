"""Phase 1: 데이터 수집 및 기본 구조 파악"""

import requests
import pandas as pd
import json
from pathlib import Path

BASE_URL = "https://2348-121-128-155-25.ngrok-free.app"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

STATIONS = [
    {"code": 1004645, "name": "수전교"},
    {"code": 1004646, "name": "비도교"},
    {"code": 1004661, "name": "제2괴산교"},
    {"code": 1004670, "name": "추산교"},
    {"code": 1004693, "name": "목도교"},
]

def fetch_station_data(station_code: int) -> pd.DataFrame:
    resp = requests.get(
        f"{BASE_URL}/data",
        params={"station_code": station_code, "start": "2020-01-01", "end": "2023-12-31"},
        timeout=120,
    )
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df

def fetch_warnings() -> pd.DataFrame:
    resp = requests.get(f"{BASE_URL}/warnings", timeout=30)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    df["issued_at"] = pd.to_datetime(df["issued_at"])
    return df

# ── 데이터 수집 ──────────────────────────────────────────────────
print("=== 데이터 수집 시작 ===")
all_dfs = {}
for st in STATIONS:
    print(f"  [{st['code']}] {st['name']} 수집 중...")
    df = fetch_station_data(st["code"])
    df.to_csv(DATA_DIR / f"station_{st['code']}.csv", index=False, encoding="utf-8-sig")
    all_dfs[st["code"]] = df
    print(f"    → {len(df):,}행 저장 완료")

warnings_df = fetch_warnings()
warnings_df.to_csv(DATA_DIR / "warnings.csv", index=False, encoding="utf-8-sig")
print(f"\n홍수 특보: {len(warnings_df)}건 저장 완료")

# ── 기본 구조 분석 ────────────────────────────────────────────────
print("\n=== 기본 구조 분석 ===")
summary_rows = []
for st in STATIONS:
    df = all_dfs[st["code"]]
    row = {
        "station_code": st["code"],
        "station_name": st["name"],
        "total_rows": len(df),
        "start_dt": df["datetime"].min().isoformat(),
        "end_dt": df["datetime"].max().isoformat(),
    }
    for col in ["wl", "precipitation", "temp", "wind_speed", "humidity"]:
        null_cnt = df[col].isna().sum()
        row[f"null_{col}"] = null_cnt
        row[f"null_pct_{col}"] = round(null_cnt / len(df) * 100, 2)
    # is_missing vs wl null 불일치
    is_missing_true = df["is_missing"].sum()
    wl_null = df["wl"].isna().sum()
    row["is_missing_true"] = int(is_missing_true)
    row["wl_null"] = int(wl_null)
    row["mismatch"] = int(abs(is_missing_true - wl_null))
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(DATA_DIR / "phase1_summary.csv", index=False, encoding="utf-8-sig")

# ── 출력 ─────────────────────────────────────────────────────────
print("\n[관측소별 레코드 수 & 기간]")
for r in summary_rows:
    print(f"  {r['station_name']} ({r['station_code']}): {r['total_rows']:,}행  "
          f"{r['start_dt'][:10]} ~ {r['end_dt'][:10]}")

print("\n[수위(wl) 결측 현황]")
for r in summary_rows:
    print(f"  {r['station_name']}: null {r['wl_null']:,}건 ({r['null_pct_wl']:.2f}%)  "
          f"is_missing={r['is_missing_true']}  불일치={r['mismatch']}")

print("\n[강수량(precipitation) 결측 현황]")
for r in summary_rows:
    print(f"  {r['station_name']}: null {r['null_precipitation']:,}건 ({r['null_pct_precipitation']:.2f}%)")

print("\n[기타 변수 결측 현황]")
for col in ["temp", "wind_speed", "humidity"]:
    print(f"  [{col}]")
    for r in summary_rows:
        print(f"    {r['station_name']}: {r[f'null_{col}']:,}건 ({r[f'null_pct_{col}']:.2f}%)")

# dtype 정보
print("\n[컬럼 타입 (수전교 기준)]")
df_ref = all_dfs[1004645]
print(df_ref.dtypes.to_string())

print("\n[기초 통계 (수전교)]")
print(df_ref[["wl","precipitation","temp","wind_speed","humidity"]].describe().round(4).to_string())

# 수전교 상세 저장
df_ref[["wl","precipitation","temp","wind_speed","humidity"]].describe().round(4).to_csv(
    DATA_DIR / "phase1_describe_1004645.csv", encoding="utf-8-sig")

print("\n=== Phase 1 완료 ===")
