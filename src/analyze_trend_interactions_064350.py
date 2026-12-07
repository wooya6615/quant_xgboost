"""
[메커니즘 진단] BASE+TREND 모델이 "추세에 따라 다른 피처의 효과가 달라지는" 구조를
실제로 배웠는지 SHAP interaction으로 확인. 판정에는 쓰지 않음
(docs/prereg_trend_regime_features.md "메커니즘 진단" 절).

XGBoost 내장 SHAP을 써서 shap 패키지 설치가 필요 없음:
    booster.predict(dmatrix, pred_contribs=True)     -> 피처별 SHAP (n, F+1)
    booster.predict(dmatrix, pred_interactions=True) -> 피처쌍 SHAP interaction (n, F+1, F+1)
마지막 index는 bias. interaction 행렬은 대칭이고 i-j 효과가 [i,j]와 [j,i]에 절반씩 들어감.

seed=42, walk-forward 각 fold의 test 구간(OOS)에서만 계산 -- 학습 데이터 위의 SHAP은
과적합된 구조까지 보여주므로 쓰지 않음.

사용법 (레포 루트에서, backtest_trend_regime_064350.py 실행 후):
    python src/analyze_trend_interactions_064350.py

산출물:
    docs/images/trend_interaction_heatmap_064350.png
    docs/images/trend_dependence_064350.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from backtest_trend_regime_064350 import (
    TREND_DATASET_PATH, ARMS, XGB_PARAMS, TRAIN_SIZE, TEST_SIZE, STEP, EMBARGO,
    walk_forward_splits,
)
from feature_engineering_triple_barrier import FEATURE_COLS_BASE
from feature_engineering_trend import TREND_FEATURE_COLS, REGIME_COL

IMG_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
ARM = "BASE+TREND"
PRESPECIFIED = ["rsi_14", "bb_position"]   # 사전등록에서 지정한 dependence 대상
FLIP_MIN_RHO = 0.10                        # 양쪽 국면 모두 |rho| >= 이 값이어야 "뒤집힘"으로 인정
N_NULL = 20                                # 순환이동 null 반복 수
NULL_MIN_SHIFT = 250                       # 최소 이동 행 수 (약 1년 -- 원래 정렬과 확실히 어긋나게)
UP_COLOR, DOWN_COLOR = "#1D9E75", "#D85A30"


def collect_oos_shap(df: pd.DataFrame, cols: list):
    X, y = df[cols], df["label_tb_binary"]
    inter_list, contrib_list, x_list = [], [], []
    for train_idx, test_idx in walk_forward_splits(len(df), TRAIN_SIZE, TEST_SIZE, STEP, EMBARGO):
        y_train = y.iloc[list(train_idx)]
        if y_train.nunique() < 2:
            continue
        model = xgb.XGBClassifier(**XGB_PARAMS, random_state=SEED)
        model.fit(X.iloc[list(train_idx)], y_train)
        X_test = X.iloc[list(test_idx)]
        dm = xgb.DMatrix(X_test)
        booster = model.get_booster()
        inter_list.append(booster.predict(dm, pred_interactions=True)[:, :-1, :-1])
        contrib_list.append(booster.predict(dm, pred_contribs=True)[:, :-1])
        x_list.append(X_test)
    inter = np.concatenate(inter_list)
    contrib = pd.DataFrame(np.concatenate(contrib_list), columns=cols,
                           index=pd.concat(x_list).index)
    return inter, contrib, pd.concat(x_list)


def interaction_summary(inter: np.ndarray, cols: list) -> pd.DataFrame:
    """mean |phi_ij| (대칭 성분 합쳐서 i-j 쌍의 총 interaction 크기로)"""
    mean_abs = np.abs(inter).mean(axis=0)
    pair = mean_abs + mean_abs.T
    np.fill_diagonal(pair, np.diag(mean_abs))   # 대각선은 main effect
    return pd.DataFrame(pair, index=cols, columns=cols)


def trend_stats(inter: np.ndarray, cols: list) -> dict:
    """추세 피처가 낀 interaction 비중 + 추세 피처의 SHAP 총량(main+interaction)."""
    pair = interaction_summary(inter, cols).values
    F = len(cols)
    iu = np.triu_indices(F, k=1)
    is_trend = np.array([c in TREND_FEATURE_COLS for c in cols])
    involves = (is_trend[:, None] | is_trend[None, :])[iu]
    off = pair[iu]
    mean_abs = np.abs(inter).mean(axis=0)
    return {
        "trend_interaction_share": off[involves].sum() / off.sum(),
        "trend_shap_mass": mean_abs[is_trend].sum() / mean_abs.sum(),
    }


def circular_shift_null(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    [null] 추세 피처를 시간축으로 통째로 순환이동해서 라벨과의 실제 관계만 끊음.
    느리게 움직이는 성질(자기상관)은 그대로라서, "트리가 추세 피처를 '지금이 어느
    시기인지' 표시로 써서 시기를 외우는 효과"는 null에도 똑같이 남음. 실제 값이 이
    null 분포보다 뚜렷이 커야 '추세에 따라 효과가 달라지는 구조'의 근거로 인정.
    (합성 랜덤워크 smoke test에서, 신호가 전혀 없는데도 추세 피처가 SHAP 1위,
    interaction 비중 60%가 나왔음 -- 그래서 이 비교 없이 SHAP 크기만 보면 안 됨)
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for k in range(N_NULL):
        shift = int(rng.integers(NULL_MIN_SHIFT, len(df) - NULL_MIN_SHIFT))
        df_null = df.copy()
        df_null[TREND_FEATURE_COLS] = np.roll(df[TREND_FEATURE_COLS].values, shift, axis=0)
        inter, _, _ = collect_oos_shap(df_null, cols)
        rows.append({"shift": shift, **trend_stats(inter, cols)})
        print(f"  null {k + 1}/{N_NULL} (shift={shift}) 완료")
    return pd.DataFrame(rows)


def plot_heatmap(pair: pd.DataFrame, path: Path):
    sub = pair.loc[TREND_FEATURE_COLS, FEATURE_COLS_BASE]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    im = ax.imshow(sub.values, cmap="Purples", aspect="auto")
    ax.set_xticks(range(len(FEATURE_COLS_BASE)), FEATURE_COLS_BASE, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(TREND_FEATURE_COLS)), TREND_FEATURE_COLS, fontsize=9)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            ax.text(j, i, f"{sub.values[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if sub.values[i, j] > sub.values.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="mean |SHAP interaction|")
    ax.set_title(f"064350 trend x BASE SHAP interaction (OOS, seed={SEED})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def binned_means(x: pd.Series, y: pd.Series, n_bins: int = 8):
    if len(x) < n_bins * 5:
        return None, None
    bins = pd.qcut(x, n_bins, duplicates="drop")
    g = pd.DataFrame({"x": x, "y": y}).groupby(bins, observed=True)
    return g["x"].mean().values, g["y"].mean().values


def plot_dependence(contrib: pd.DataFrame, X: pd.DataFrame, features: list, path: Path):
    up = X[REGIME_COL] > 0
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), features):
        for mask, color, name in [(up, UP_COLOR, "uptrend"), (~up, DOWN_COLOR, "downtrend")]:
            ax.scatter(X.loc[mask, f], contrib.loc[mask, f], s=6, alpha=0.25, color=color)
            bx, by = binned_means(X.loc[mask, f], contrib.loc[mask, f])
            if bx is not None:
                ax.plot(bx, by, color=color, lw=2.2, marker="o", ms=4,
                        label=f"{name} (n={mask.sum()})")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xlabel(f)
        ax.set_title(f"SHAP of {f}", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    np.atleast_1d(axes)[0].set_ylabel("SHAP value (log-odds of label=1)")
    fig.suptitle(f"Does the feature effect flip by trend regime? ({REGIME_COL} > 0 = uptrend, OOS, seed={SEED})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(TREND_DATASET_PATH, index_col=0, parse_dates=True).sort_index()
    cols = ARMS[ARM]
    inter, contrib, X = collect_oos_shap(df, cols)
    print(f"OOS 행 수: {len(X)}")

    pair = interaction_summary(inter, cols)
    F = len(cols)
    off = pair.values[np.triu_indices(F, k=1)]
    trend_mask = np.array([[(a in TREND_FEATURE_COLS) or (b in TREND_FEATURE_COLS) for b in cols] for a in cols])
    trend_off = pair.values[np.triu_indices(F, k=1)][trend_mask[np.triu_indices(F, k=1)]]
    n_base, n_all = len(FEATURE_COLS_BASE), F
    chance = 1 - (n_base * (n_base - 1)) / (n_all * (n_all - 1))

    print(f"\n[1] 전체 interaction 중 추세 피처가 낀 쌍의 비중: {trend_off.sum() / off.sum():.1%} "
          f"(쌍 개수 비율로 본 기준선 {chance:.1%})")

    importance = contrib.abs().mean().sort_values(ascending=False)
    print("\n[2] mean |SHAP| 순위 (main + interaction 포함)")
    print(importance.round(4).to_string())

    main = pd.Series(np.diag(pair.values), index=cols)
    inter_total = pair.sum(axis=1) - main
    trend_split = pd.DataFrame({"main_effect": main, "interaction_total": inter_total}).loc[TREND_FEATURE_COLS]
    print("\n[3] 추세 피처: main effect vs interaction 합")
    print(trend_split.round(4).to_string())

    top_pairs = pair.loc[TREND_FEATURE_COLS, FEATURE_COLS_BASE].stack().sort_values(ascending=False).head(8)
    print("\n[4] 추세 x BASE interaction 상위 8쌍")
    print(top_pairs.round(4).to_string())

    # dependence 대상: 사전 지정 2개 + ma_ratio_60과 interaction 최대인 BASE 피처 1개
    ranked = pair.loc[REGIME_COL, FEATURE_COLS_BASE].sort_values(ascending=False)
    data_pick = next(f for f in ranked.index if f not in PRESPECIFIED)
    features = PRESPECIFIED + [data_pick]
    print(f"\n[5] 국면별 dependence (Spearman: 피처값 vs SHAP). 부호가 up/down에서 반대면 '효과 뒤집힘'")
    up = X[REGIME_COL] > 0
    print(f"    ('뒤집힘'은 양쪽 모두 |rho| >= {FLIP_MIN_RHO}이고 부호가 반대일 때만)")
    for f in features:
        r_up = X.loc[up, f].corr(contrib.loc[up, f], method="spearman")
        r_dn = X.loc[~up, f].corr(contrib.loc[~up, f], method="spearman")
        if min(abs(r_up), abs(r_dn)) < FLIP_MIN_RHO:
            flag = "약함 (판단 불가)"
        else:
            flag = "뒤집힘" if np.sign(r_up) != np.sign(r_dn) else "같은 방향"
        print(f"  {f:<20} up {r_up:+.2f} / down {r_dn:+.2f}  -> {flag}")

    # [6] null 비교 -- 위 [1]~[5]는 이 비교를 통과해야 의미가 있음
    print(f"\n[6] 순환이동 null 비교 ({N_NULL}회, 시간이 좀 걸림)")
    real = trend_stats(inter, cols)
    null = circular_shift_null(df, cols)
    for key, label in [("trend_interaction_share", "추세 낀 interaction 비중"),
                       ("trend_shap_mass", "추세 피처 SHAP 비중")]:
        pct = (null[key] < real[key]).mean()
        print(f"  {label}: 실제 {real[key]:.1%} / null 평균 {null[key].mean():.1%} "
              f"(null 95% 상단 {null[key].quantile(0.95):.1%}) -> null보다 큰 비율 {pct:.0%}")
    above = (null["trend_interaction_share"] < real["trend_interaction_share"]).mean()
    if above >= 0.95:
        print("  => 추세 interaction이 null보다 뚜렷이 큼: '국면에 따라 효과가 달라지는 구조' 근거로 인정")
    else:
        print("  => null과 구분 안 됨: SHAP 크기는 '시기 외우기' 효과일 가능성. 메커니즘 근거로 쓰지 말 것")
    null.to_csv(Path(__file__).resolve().parent.parent / "data" / "trend_interaction_null_064350.csv", index=False)

    plot_heatmap(pair, IMG_DIR / "trend_interaction_heatmap_064350.png")
    plot_dependence(contrib, X, features, IMG_DIR / "trend_dependence_064350.png")
    print("\n저장 완료: docs/images/trend_interaction_heatmap_064350.png, trend_dependence_064350.png")