# 괴산 목도교 수위 예측 — ML Plan

## 조건 검토 결과

### 환경 (Python 3.14.3)
| 패키지 | 버전 | 비고 |
|--------|------|------|
| XGBoost | 최신 | 정상 설치 가능 |
| PyTorch | 2.11.0 | LSTM 구현에 사용 |
| SHAP | 0.51.0 | XGBoost TreeExplainer 확정 |
| statsmodels | 최신 | ARIMAX(SARIMAX) 사용 |

### 이슈 및 결정 사항

| 이슈 | 결정 |
|------|------|
| ARIMA는 단변량 → 핵심 피처 동일 조건 충돌 | **ARIMAX(SARIMAX)**로 대체, 외생변수 포함 |
| 다중 horizon 전략 차이 | XGBoost·ARIMAX: horizon별 별도 모델 / LSTM: Multi-output head |
| SHAP for LSTM 불안정 | **XGBoost만 SHAP 확정**, LSTM은 GradientExplainer 시도 후 생략 가능 |
| 시계열 Train/Test 분할 | **2020-21 Train / 2022 Val / 2023 Test** (시간 기반 고정) |

---

## 공통 설정

### 핵심 피처 (3개 모델 동일)

| 그룹 | 피처 | 우선순위 |
|------|------|---------|
| 현재·lag 수위 | wl_mokdo, wl_lag1h, wl_lag3h, wl_lag6h, wl_diff1h | ★★★ |
| 상류 수위 | wl_sujeon, wl_bido | ★★★ |
| 누적 강수량 | prec_roll6h, prec_roll12h, prec_roll24h, prec_roll48h | ★★ |
| 기상 | temp, humidity | ★ |
| 시간 | month, season_num | △ |

**총 14개 피처** (wind_speed·wl_chusan·시간 단위 hour 제외)

### 예측 타겟
- `wl_next1h` — 1시간 후 목도교 수위
- `wl_next3h` — 3시간 후 목도교 수위
- `wl_next6h` — 6시간 후 목도교 수위

### 데이터 분할
| 구간 | 기간 | 목적 |
|------|------|------|
| Train | 2020-01-01 ~ 2021-12-31 | 모델 학습 |
| Validation | 2022-01-01 ~ 2022-12-31 | 하이퍼파라미터 튜닝 |
| Test | 2023-01-01 ~ 2023-12-31 | 최종 성능 평가 (최대 수위 8.30m 포함) |

### 평가 지표
| 지표 | 설명 |
|------|------|
| RMSE | 전체 구간 Root Mean Squared Error |
| MAE | 전체 구간 Mean Absolute Error |
| R² | 결정계수 |
| **High-WL RMSE** | wl > 2.6m 고수위 구간 전용 RMSE (핵심 지표) |

---

## 모델 A — XGBoost

### 전처리
- 결측값: 행 제거 (dropna)
- 스케일링: **없음** (트리 기반 모델 불필요)
- 인코딩: 수치형 그대로 사용

### 모델 구조
- horizon별 **독립 모델 3개** (1h / 3h / 6h)
- 타입: `XGBRegressor`

### 하이퍼파라미터 (Grid Search + Validation)
```
n_estimators:    [300, 500, 700]
max_depth:       [4, 6, 8]
learning_rate:   [0.01, 0.05, 0.1]
subsample:       [0.7, 0.9]
colsample_bytree:[0.7, 0.9]
early_stopping:  50 rounds
```

---

## 모델 B — LSTM (PyTorch)

### 전처리
- 결측값: 선형 보간 후 나머지 제거
- 스케일링: **MinMaxScaler** (피처 및 타겟 모두)
- 시퀀스 구성: `sequence_length = 24` (24시간 입력창)

### 모델 구조
```
Input: (batch, 24, 14)           ← 24h × 14 피처
→ LSTM Layer 1: hidden=128, dropout=0.2
→ LSTM Layer 2: hidden=64,  dropout=0.2
→ FC Layer: 64 → 3              ← 1h/3h/6h 동시 출력 (Multi-output)
```

### 학습 설정
```
Loss:        MSELoss
Optimizer:   Adam (lr=1e-3)
Scheduler:   ReduceLROnPlateau (patience=5)
Epochs:      50 (EarlyStopping patience=10)
Batch size:  256
```

---

## 모델 C — ARIMAX (statsmodels SARIMAX)

### 전처리
- 결측값: 선형 보간
- 외생변수(exog) 스케일링: **StandardScaler**
- 정상성 확보: 1차 차분 (d=1, ADF 검정 후 결정)
- 외생변수: `prec_roll24h`, `wl_sujeon`, `temp` (핵심 3개 — 다중공선성 최소화)

### 모델 구조
- horizon별 **독립 모델 3개** (1h / 3h / 6h)
- `SARIMAX(endog, exog, order=(p, d, q))`, 계절성 없음
- (p, q) 결정: AIC 기준 (p∈[1,2,3], q∈[0,1,2])

### 예측 방식
- **Direct method**: 각 horizon에 맞는 타겟을 직접 학습 (rolling forecast 오차 누적 방지)

---

## SHAP 분석

### 대상 모델: XGBoost (TreeExplainer)
- 샘플 필터: 실제 수위 `wl > 2.6m` 인 고수위 구간 (Test 2023)
- 출력물:
  1. **SHAP Summary Plot** — 피처별 전체 영향력
  2. **SHAP Waterfall Plot** — 2023년 홍수 피크 시각 단일 샘플
  3. **SHAP Dependence Plot** — 상위 3개 피처 (prec_roll24h, wl_mokdo, wl_sujeon)

### LSTM SHAP (GradientExplainer): 시도, 실패 시 생략

---

## 실행 순서

```
Step 1.  패키지 설치 (xgboost, torch, statsmodels, shap)
Step 2.  공통 데이터 전처리 및 분할
Step 3.  모델 A — XGBoost 학습 + 평가
Step 4.  모델 B — LSTM 학습 + 평가
Step 5.  모델 C — ARIMAX 학습 + 평가
Step 6.  3개 모델 성능 비교표 + 시각화
Step 7.  SHAP 분석 (XGBoost, 고수위 구간)
Step 8.  결과 보고서 저장
```

---

## 예상 결과 가설

| 모델 | 전체 RMSE | 고수위 RMSE | 강점 | 약점 |
|------|----------|-----------|------|------|
| XGBoost | 낮음 | 중간 | 빠른 학습, 피처 중요도 | 시계열 의존성 직접 포착 어려움 |
| LSTM | 낮음 | 낮음 (예상 최우수) | 시계열 패턴 학습 | 훈련 시간, 해석 어려움 |
| ARIMAX | 중간 | 높음 | 통계적 해석 가능 | 비선형성 포착 한계, 느림 |

---
*작성일: 2026-05-11*
