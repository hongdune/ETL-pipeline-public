"""Step 2: 공통 데이터 전처리 및 Train/Val/Test 분할"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pickle

DATA_DIR = Path("data")
OUT_DIR = Path("data/ml")
OUT_DIR.mkdir(exist_ok=True)

# ── 핵심 피처 목록 (3개 모델 공통) ───────────────────────────────
CORE_FEATURES = [
    # 현재·lag 수위
    "wl_mokdo", "wl_lag1h", "wl_lag3h", "wl_lag6h", "wl_diff1h",
    # 상류 수위
    "wl_sujeon", "wl_bido",
    # 누적 강수량
    "prec_roll6h", "prec_roll12h", "prec_roll24h", "prec_roll48h",
    # 기상
    "temp", "humidity",
    # 시간
    "month", "season_num",
]
TARGET_COLS = ["wl_next1h", "wl_next3h", "wl_next6h"]

# ── 원시 데이터 로드 ─────────────────────────────────────────────
df = pd.read_csv(DATA_DIR / "model_dataset.csv", parse_dates=["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

print(f"원시 데이터: {df.shape}")
print(f"기간: {df['datetime'].min().date()} ~ {df['datetime'].max().date()}")

# prec_roll48h 추가 (원시 데이터에 없을 경우 재생성)
if "prec_roll48h" not in df.columns:
    df["prec_roll48h"] = df["precipitation"].rolling(48, min_periods=1).sum()

# ── 컬럼 선택 및 결측 현황 ──────────────────────────────────────
needed = ["datetime"] + CORE_FEATURES + TARGET_COLS
df = df[needed].copy()

print("\n[결측 현황]")
for col in CORE_FEATURES + TARGET_COLS:
    n = df[col].isna().sum()
    print(f"  {col:<20}: {n:,}건 ({n/len(df)*100:.2f}%)")

# ── 시계열 분할 ──────────────────────────────────────────────────
train_mask = df["datetime"] < "2022-01-01"
val_mask   = (df["datetime"] >= "2022-01-01") & (df["datetime"] < "2023-01-01")
test_mask  = df["datetime"] >= "2023-01-01"

df_train = df[train_mask].copy()
df_val   = df[val_mask].copy()
df_test  = df[test_mask].copy()

print(f"\n[분할 결과]")
print(f"  Train: {len(df_train):,}행  ({df_train['datetime'].min().date()} ~ {df_train['datetime'].max().date()})")
print(f"  Val:   {len(df_val):,}행  ({df_val['datetime'].min().date()} ~ {df_val['datetime'].max().date()})")
print(f"  Test:  {len(df_test):,}행  ({df_test['datetime'].min().date()} ~ {df_test['datetime'].max().date()})")

# ── ① XGBoost용: 결측 행 제거 ───────────────────────────────────
def prep_xgb(df_in):
    df_clean = df_in.dropna(subset=CORE_FEATURES + TARGET_COLS).copy()
    X = df_clean[CORE_FEATURES].values
    y = {h: df_clean[f"wl_next{h}h"].values for h in [1, 3, 6]}
    return X, y, df_clean["datetime"].values

Xtr_xgb, ytr_xgb, dt_tr = prep_xgb(df_train)
Xva_xgb, yva_xgb, dt_va = prep_xgb(df_val)
Xte_xgb, yte_xgb, dt_te = prep_xgb(df_test)

print(f"\n[XGBoost 데이터]  Train={len(Xtr_xgb):,}  Val={len(Xva_xgb):,}  Test={len(Xte_xgb):,}")

# ── ② LSTM용: 선형 보간 + MinMaxScaler + Sequence ───────────────
SEQ_LEN = 24

def prep_lstm_df(df_in):
    df_c = df_in.copy()
    for col in CORE_FEATURES + TARGET_COLS:
        df_c[col] = df_c[col].interpolate(method="linear", limit_direction="both")
    df_c = df_c.dropna(subset=CORE_FEATURES + TARGET_COLS)
    return df_c

df_train_l = prep_lstm_df(df_train)
df_val_l   = prep_lstm_df(df_val)
df_test_l  = prep_lstm_df(df_test)

# Train 기준으로 스케일러 피팅
feat_scaler = MinMaxScaler()
tgt_scaler  = MinMaxScaler()
feat_scaler.fit(df_train_l[CORE_FEATURES].values)
tgt_scaler.fit(df_train_l[TARGET_COLS].values)

def make_sequences(df_in, feat_sc, tgt_sc, seq_len=SEQ_LEN):
    X_sc = feat_sc.transform(df_in[CORE_FEATURES].values)
    y_sc = tgt_sc.transform(df_in[TARGET_COLS].values)
    X_seq, y_seq, dt_seq = [], [], []
    for i in range(seq_len, len(X_sc)):
        X_seq.append(X_sc[i - seq_len:i])
        y_seq.append(y_sc[i])
        dt_seq.append(df_in.iloc[i]["datetime"])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(dt_seq)

Xtr_lstm, ytr_lstm, dt_tr_lstm = make_sequences(df_train_l, feat_scaler, tgt_scaler)
Xva_lstm, yva_lstm, dt_va_lstm = make_sequences(df_val_l,   feat_scaler, tgt_scaler)
Xte_lstm, yte_lstm, dt_te_lstm = make_sequences(df_test_l,  feat_scaler, tgt_scaler)

print(f"[LSTM 데이터]  Train={Xtr_lstm.shape}  Val={Xva_lstm.shape}  Test={Xte_lstm.shape}")

# ── ③ ARIMAX용: 선형 보간 + StandardScaler (exog만) ─────────────
ARIMAX_EXOG = ["prec_roll24h", "wl_sujeon", "temp"]

def prep_arimax(df_in):
    df_c = df_in.copy()
    for col in ["wl_mokdo"] + ARIMAX_EXOG + TARGET_COLS:
        df_c[col] = df_c[col].interpolate(method="linear", limit_direction="both")
    df_c = df_c.dropna(subset=["wl_mokdo"] + ARIMAX_EXOG + TARGET_COLS)
    return df_c

df_train_a = prep_arimax(df_train)
df_val_a   = prep_arimax(df_val)
df_test_a  = prep_arimax(df_test)

exog_scaler = StandardScaler()
exog_scaler.fit(df_train_a[ARIMAX_EXOG].values)

def scale_arimax(df_in, sc):
    df_c = df_in.copy()
    df_c[ARIMAX_EXOG] = sc.transform(df_c[ARIMAX_EXOG].values)
    return df_c

df_train_a = scale_arimax(df_train_a, exog_scaler)
df_val_a   = scale_arimax(df_val_a,   exog_scaler)
df_test_a  = scale_arimax(df_test_a,  exog_scaler)

print(f"[ARIMAX 데이터] Train={len(df_train_a):,}  Val={len(df_val_a):,}  Test={len(df_test_a):,}")

# ── 고수위 구간 마스크 (SHAP용) ─────────────────────────────────
HIGH_WL_THRESH = 2.6
high_mask_te = yte_xgb[1] > HIGH_WL_THRESH  # 3h 타겟 기준
print(f"\n[Test 고수위(>2.6m) 구간]  {high_mask_te.sum():,}건 / 전체 {len(high_mask_te):,}건 "
      f"({high_mask_te.mean()*100:.2f}%)")

# ── 저장 ─────────────────────────────────────────────────────────
np.save(OUT_DIR / "Xtr_xgb.npy", Xtr_xgb)
np.save(OUT_DIR / "Xva_xgb.npy", Xva_xgb)
np.save(OUT_DIR / "Xte_xgb.npy", Xte_xgb)
for h in [1, 3, 6]:
    np.save(OUT_DIR / f"ytr_xgb_{h}h.npy", ytr_xgb[h])
    np.save(OUT_DIR / f"yva_xgb_{h}h.npy", yva_xgb[h])
    np.save(OUT_DIR / f"yte_xgb_{h}h.npy", yte_xgb[h])
np.save(OUT_DIR / "dt_te_xgb.npy", dt_te.astype(str))

np.save(OUT_DIR / "Xtr_lstm.npy", Xtr_lstm)
np.save(OUT_DIR / "ytr_lstm.npy", ytr_lstm)
np.save(OUT_DIR / "Xva_lstm.npy", Xva_lstm)
np.save(OUT_DIR / "yva_lstm.npy", yva_lstm)
np.save(OUT_DIR / "Xte_lstm.npy", Xte_lstm)
np.save(OUT_DIR / "yte_lstm.npy", yte_lstm)
np.save(OUT_DIR / "dt_te_lstm.npy", dt_te_lstm.astype(str))

df_train_a.to_csv(OUT_DIR / "arimax_train.csv", index=False, encoding="utf-8-sig")
df_val_a.to_csv(OUT_DIR / "arimax_val.csv",   index=False, encoding="utf-8-sig")
df_test_a.to_csv(OUT_DIR / "arimax_test.csv",  index=False, encoding="utf-8-sig")

with open(OUT_DIR / "feat_scaler.pkl", "wb") as f:
    pickle.dump(feat_scaler, f)
with open(OUT_DIR / "tgt_scaler.pkl", "wb") as f:
    pickle.dump(tgt_scaler, f)
with open(OUT_DIR / "exog_scaler.pkl", "wb") as f:
    pickle.dump(exog_scaler, f)

# 고수위 마스크 저장
np.save(OUT_DIR / "high_wl_mask_te.npy", high_mask_te)

print("\n=== Step 2 전처리 완료 ===")
print(f"  CORE_FEATURES: {CORE_FEATURES}")
print(f"  ARIMAX_EXOG:   {ARIMAX_EXOG}")
