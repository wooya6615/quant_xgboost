# 사전등록: 추세(국면) 피처 추가 -- 064350 BASE triple-barrier

브랜치: `experiment/trend-regime-features`
작성일: 2026-12-07 (결과 확인 전. 이후 값 변경 금지 -- 변경이 필요하면 addendum을 남길 것)

## 배경 / 가설

XGBoost는 각 날짜(row)를 독립 샘플로 보고, BASE 13개 피처 중 가장 긴 lookback은
`return_20d` / MACD(EMA26) 수준(약 1개월)이다. 즉 모델은 "지금 이 종목이 장기적으로
상승 추세인지 하락 추세인지"를 직접 볼 수 없다.

가설: 60~120일 추세 피처를 추가하면 트리가 추세로 먼저 분기한 뒤, 같은 BASE 피처
(예: RSI, 볼린저 위치)를 추세 국면에 따라 **다른 방향으로** 쓰는 조건부 구조를
학습하고, 그 결과 실제 매매 성과가 개선된다.

방향(하락 추세 + 과매도 → 반등 / 상승 추세 + 과열 → 하락 등)은 사전에 가정하지
않는다. 방향은 SHAP interaction으로 사후 확인만 하고, 판정에는 쓰지 않는다.

## 고정 파라미터

- 대상: 064350(현대로템) 단독. production과 같은 설정
- 라벨: triple-barrier, pt_sl=(2,1), num_days=30, D+1 종가체결, High/Low 장중 터치
  (`build_triple_barrier_dataset` 재사용. 기존 `..._pt2sl1_nd30_hl_base.csv`가 있으면 재사용)
- Walk-forward: TRAIN=300 / TEST=60 / STEP=60 / EMBARGO=30
- 5-seed: 42 / 1 / 7 / 123 / 2024
- XGB 파라미터: production과 동일 (n_estimators=200, max_depth=4, lr=0.05,
  subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0)
  -- max_depth=4라 추세 x 다른 피처 상호작용을 학습할 수 있는 깊이임
- 거래비용: 왕복 0.2%
- **판정 threshold: 0.60 하나로 고정** (production 채택값). 다른 threshold
  (0.50~0.70)는 참고용으로 출력만 하고 판정이나 선택에 쓰지 않음

### 추세 피처 (TREND, 4개 -- 이 정의로 고정)

전부 그날 종가까지의 과거 데이터만 사용 (trailing rolling). 중심 이동평균,
zigzag/고저점 라벨링, HP 필터처럼 미래가 섞이는 방법은 쓰지 않음.

| 피처 | 정의 | 의미 |
|---|---|---|
| `ma_ratio_60` | Close / MA60 - 1 | 중기 추세 위치 |
| `ma_ratio_120` | Close / MA120 - 1 | 장기 추세 위치 |
| `ma60_slope_20` | MA60 / MA60(20행 전) - 1 | 중기 추세의 기울기 |
| `mkt_ma_ratio_120` | KOSPI Close / KOSPI MA120 - 1 | 시장 전체 국면 |

범주형("상승=1/하락=0") 라벨은 넣지 않음. 연속값을 주고 경계는 트리가 찾게 함.
진단용 국면 구분은 `ma_ratio_60 > 0`이면 상승 추세, 아니면 하락 추세로 고정.

### 비교 설계

- **BASE**: 기존 13개
- **BASE+TREND**: 13 + 4 = 17개
- 두 arm 모두 **같은 행 집합**에서 비교 (MA120 워밍업 때문에 TREND가 NaN인 앞부분
  약 100행을 두 arm 모두에서 제거). 따라서 이번 BASE 수치는 production 기록과 fold
  경계가 달라 정확히 같지 않음. 비교는 이번 실행의 BASE 대비로만 함

## 판정 기준 (threshold = 0.60)

전부 BASE+TREND 기준이며 4개 관문을 모두 통과해야 [통과].

| 관문 | 기준 |
|---|---|
| G1. 전체기간 vs B&H | 5/5 seed에서 순수익 > 고정 구간 Buy & Hold |
| G2. vs BASE | 5/5 seed에서 같은 seed의 BASE보다 순수익이 높음 |
| G3. 국면 제외 | BASE+TREND 자체 최대 기여 연도를 제외해도 5/5 seed가 B&H(같은 연도 제외)를 이김. B&H가 -30% 아래로 무너지면 절대수익률 부호도 같이 보고함 |
| G4. 거래 집중도 | 상위 5개 거래를 빼도 5/5 seed에서 순수익 > 0 |

- G1·G3·G4는 통과했지만 G2가 실패: [실패] -- 추세 피처가 BASE를 개선하지 못함
- G2는 통과했지만 G1·G3·G4 중 하나가 실패: [부분] -- 개선은 있으나 채택 기준 미달
- 전부 통과: [통과 후보] -- 다음 단계는 threshold 축 PBO(0.50~0.70)를 BASE+TREND
  기준으로 다시 돌리는 것. PBO 전에는 production 교체 금지

## 메커니즘 진단 (판정에는 쓰지 않음)

seed=42 기준으로 각 fold test 구간에서 XGBoost 내장 SHAP interaction
(`pred_interactions=True`)을 계산:

1. 추세 피처 4개 x BASE 13개 interaction 강도 히트맵
2. 전체 interaction 중 추세 피처가 낀 비중
3. `rsi_14`, `bb_position`(사전 지정) + 데이터에서 `ma_ratio_60`과 interaction이
   가장 큰 BASE 피처 1개의 SHAP dependence를 상승/하락 국면으로 나눠서 그림
4. 백테스트 거래를 진입 시점 국면(상승/하락)으로 나눠 승률·평균 수익률 비교

5. **순환이동 null 비교 (20회)**: 추세 피처 4개를 시간축으로 통째로 순환이동
   (최소 250행)해서 라벨과의 관계만 끊고, 같은 분석을 반복. 실제 "추세 낀
   interaction 비중"이 null 20회 중 95% 이상보다 커야 메커니즘 근거로 인정

null 비교를 넣은 이유: 실데이터 실행 전에 합성 랜덤워크(신호 없음)로 파이프라인을
점검했더니, 추세 피처가 SHAP 1위, 추세 낀 interaction 비중 60%(쌍 개수 기준선
43%)가 나왔음. 느리게 움직이는 피처는 트리가 "지금이 어느 시기인지" 표시로 써서
시기별 라벨을 외우는 데 쓰일 수 있어서, SHAP 크기만으로는 메커니즘을 주장할 수 없음.

해석 규칙:
- null과 구분이 안 되면 SHAP 그림은 메커니즘 근거로 쓰지 않음 (G2를 통과했더라도)
- G2를 통과했고 null도 넘었는데 interaction보다 main effect가 크면, 개선 이유는
  "국면에 따라 피처 효과가 뒤집혀서"보다 추세 피처 자체의 직접 효과로 기록함
- dependence의 "뒤집힘"은 상승·하락 국면 모두 |Spearman| >= 0.10이고 부호가 반대일
  때만 인정. 기대 방향과 달라도 수정하지 않고 그대로 기록함

## 실행 순서

```powershell
python src/backtest_trend_regime_064350.py          # 판정 (G1~G4)
python src/analyze_trend_interactions_064350.py     # 메커니즘 진단 (SHAP)
python src/plot_trend_regime_064350.py              # README용 이미지
```