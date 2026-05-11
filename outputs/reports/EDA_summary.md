# 괴산 지역 수위 예측 EDA 종합 보고서

**기간:** 2020–2023 | **대상:** 괴산군 5개 하천 관측소 | **분석 목적:** 강수량 기반 수위 예측 모델 피처 설계

---

## 분석 단계별 보고서

| Phase | 제목 | 보고서 |
|-------|------|--------|
| Phase 1 | 데이터 수집 및 기본 구조 파악 | [phase1_report.md](phase1_report.md) |
| Phase 2 | 결측치 분석 | [phase2_report.md](phase2_report.md) |
| Phase 3 | 수위 및 강수량 분포 분석 | [phase3_report.md](phase3_report.md) |
| Phase 4 | 강수량-수위 상관 분석 | [phase4_report.md](phase4_report.md) |
| Phase 5 | 홍수 특보 연계 분석 | [phase5_report.md](phase5_report.md) |
| Phase 6 | 예측 모델링을 위한 피처 설계 | [phase6_report.md](phase6_report.md) |

---

## 시각화 목록

| 번호 | 파일 | 내용 |
|-----|------|------|
| Fig 01 | [fig01_missing_rate_by_station.png](../figures/fig01_missing_rate_by_station.png) | 관측소별 수위 결측률 |
| Fig 02 | [fig02_missing_heatmap_monthly.png](../figures/fig02_missing_heatmap_monthly.png) | 연/월별 결측 히트맵 (4개 관측소) |
| Fig 03 | [fig03_missing_heatmap_2k.png](../figures/fig03_missing_heatmap_2k.png) | 제2괴산교 결측 히트맵 |
| Fig 04 | [fig04_missing_hourly_mokdo.png](../figures/fig04_missing_hourly_mokdo.png) | 목도교 시간대별 결측률 |
| Fig 05 | [fig05_missing_vs_warnings.png](../figures/fig05_missing_vs_warnings.png) | 결측 구간 vs 홍수 특보 |
| Fig 06 | [fig06_precip_missing_monthly.png](../figures/fig06_precip_missing_monthly.png) | 강수량 결측 발생 월 |
| Fig 07 | [fig07_wl_histogram.png](../figures/fig07_wl_histogram.png) | 관측소별 수위 히스토그램 |
| Fig 08 | [fig08_wl_boxplot.png](../figures/fig08_wl_boxplot.png) | 관측소별 수위 박스플롯 |
| Fig 09 | [fig09_precip_distribution.png](../figures/fig09_precip_distribution.png) | 강수량 분포 (0mm 비율 포함) |
| Fig 10 | [fig10_wl_seasonal_dist.png](../figures/fig10_wl_seasonal_dist.png) | 목도교 계절별 수위 분포 |
| Fig 11 | [fig11_wl_monthly_mean.png](../figures/fig11_wl_monthly_mean.png) | 관측소별 월별 평균 수위 |
| Fig 12 | [fig12_precip_monthly_mean.png](../figures/fig12_precip_monthly_mean.png) | 월별 평균 강수량 |
| Fig 13 | [fig13_wl_yearly_dist.png](../figures/fig13_wl_yearly_dist.png) | 목도교 연도별 수위 분포 |
| Fig 14 | [fig14_precip_yearly_dist.png](../figures/fig14_precip_yearly_dist.png) | 연도별 강수량 분포 |
| Fig 15 | [fig15_scatter_precip_wl.png](../figures/fig15_scatter_precip_wl.png) | 동시각 강수 vs 수위 산점도 |
| Fig 16 | [fig16_corr_lag_rolling.png](../figures/fig16_corr_lag_rolling.png) | 시차·누적별 강수-수위 상관 |
| Fig 17 | [fig17_upstream_wl_lag_corr.png](../figures/fig17_upstream_wl_lag_corr.png) | 상류 수위 lag별 상관 |
| Fig 18 | [fig18_event_2023jul.png](../figures/fig18_event_2023jul.png) | 2023년 7월 홍수 이벤트 시계열 |
| Fig 19 | [fig19_roll6h_vs_wl.png](../figures/fig19_roll6h_vs_wl.png) | 6h 누적 강수 vs 수위 산점도 |
| Fig 20 | [fig20_event_timeseries.png](../figures/fig20_event_timeseries.png) | 홍수 이벤트별 시계열 |
| Fig 21 | [fig21_warning_wl_by_type.png](../figures/fig21_warning_wl_by_type.png) | 특보 유형별 발령 수위 |
| Fig 22 | [fig22_prec_before_warning.png](../figures/fig22_prec_before_warning.png) | 특보 발령 전 강수량 비교 |
| Fig 23 | [fig23_feature_correlation_heatmap.png](../figures/fig23_feature_correlation_heatmap.png) | 피처 상관 행렬 |
| Fig 24 | [fig24_feature_importance_corr.png](../figures/fig24_feature_importance_corr.png) | 피처별 6h 후 수위 상관 |
| Fig 25 | [fig25_target_distribution.png](../figures/fig25_target_distribution.png) | 예측 타겟 분포 |

---

## 핵심 발견 요약

### 데이터 품질
- 제2괴산교: 2020-01 ~ 2022-03 (821일) 미운영 → 타겟 제외
- 기상 변수(강수·기온·풍속·습도): 5개 관측소 공통 단일 소스
- 홍수 특보 기간 중 목도교 결측 없음 → 특보 데이터 신뢰도 높음

### 분포 특성
- 강수량 93.6%가 0mm → 희귀 이벤트 기반 예측 과제
- 목도교 수위: 평균 0.49m, 최대 8.30m (2023년)
- **2023년 역설**: 시간당 최대 강수 최저(27.5mm)이나 수위 최고(8.30m) → 누적 강수가 결정적

### 상관 분석
- 강수 반응 지연: **약 8시간** (lag=8h에서 r=0.397 최대)
- 24h 누적 강수 r=0.74 (동시각 r=0.17의 4배)
- 현재 수위가 6h 후 수위와 r=0.927 → 강한 자기상관
- 수전교(상류) 수위 r=0.91 → 상류 수위 핵심 피처

### 홍수 특보 임계
- 주의보 발령 임계: **≥2.59m**
- 경보 발령 임계: **≥3.96m**  
- 발령 전 12h 강수: 평균 66.9mm (일반의 20배)

### 최종 피처 우선순위 (6h 후 수위 예측)

| 우선순위 | 피처 | r |
|---------|------|---|
| ★★★ | wl_mokdo, wl_lag1h, wl_sujeon | >0.90 |
| ★★ | wl_lag3h, wl_bido, wl_lag6h, prec_roll48h, prec_roll24h | 0.73–0.88 |
| ★ | prec_roll12h, prec_roll6h, temp | 0.35–0.66 |
| △ | humidity, wl_chusan, 시간 피처 | <0.25 |
| ✗ | wind_speed | ~0 |

---
*생성일: 2026-05-11*
