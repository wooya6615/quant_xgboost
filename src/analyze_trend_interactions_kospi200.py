"""
[메커니즘 진단] KOSPI200 풀 -- 사전 지정 가설 H2, H3 (docs/prereg_trend_regime_kospi200.md)

H2: hist_vol_20d의 피처값-SHAP Spearman이 상승 추세 >= +0.10, 하락 추세 <= -0.10
H3: 추세 피처가 낀 interaction 비중 > 날짜축 순환이동 null 50회의 95 분위수

계산량 제한 (사전등록 고정): fold 3개 중 1개만(0, 3, 6, ...), fold당 test 행 300개 무작위
추출(seed=42). null도 같은 설정.

null은 "라벨만 날짜축으로 순환이동" (피처는 그대로). 이유와 규칙은 label_shifted 참고.
사전등록 문서에는 "추세 피처를 날짜축으로 이동"으로 적었으나, 실데이터 실행 전 smoke test에서
그 방식이 H3를 쉽게 채택되게 만드는 편향을 확인해서 바꿈 -- prereg addendum 참고.

사용법 (레포 루트에서, backtest_trend_regime_kospi200.py 실행 후):
    python src/analyze_trend_interactions_kospi200.py

null 50회 학습이 들어가서 30분~1시간 걸릴 수 있음.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from analyze_trend_interactions_064350 import interaction_summary, binned_means, UP_COLOR, DOWN_COLOR
from backtest_trend_regime_kospi200 import load_pool, walk_forward_splits_by_date, ARMS, XGB_PARAMS
from feature_engineering_triple_barrier import FEATURE_COLS_BASE
from feature_engineering_trend import TREND_FEATURE_COLS, REGIME_COL

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "docs" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
ARM = "BASE+TREND"
FOLD_EVERY = 3
ROWS_PER_FOLD = 300
N_NULL = 50
NULL_MIN_SHIFT = 250
FLIP_MIN_RHO = 0.10
H2_FEATURE = "hist_vol_20d"


def collect_oos_shap(df: pd.DataFrame, cols: list, splits):
    rng = np.random.default_rng(SEED)
    X_all = df[cols].to_numpy(np.float32)
    y = df["label_tb_binary"].to_numpy()
    dates = df["date"].to_numpy()
    inters, contribs, idxs = [], [], []
    for train_dates, test_dates in splits[::FOLD_EVERY]:
        tr = np.isin(dates, train_dates)
        te_idx = np.flatnonzero(np.isin(dates, test_dates))
        if len(np.unique(y[tr])) < 2 or len(te_idx) == 0:
            continue
        pick = rng.choice(te_idx, size=min(ROWS_PER_FOLD, len(te_idx)), replace=False)
        model = xgb.XGBClassifier(**XGB_PARAMS, random_state=SEED)
        model.fit(X_all[tr], y[tr])
        dm = xgb.DMatrix(X_all[pick], feature_names=cols)
        booster = model.get_booster()
        inters.append(booster.predict(dm, pred_interactions=True)[:, :-1, :-1])
        contribs.append(booster.predict(dm, pred_contribs=True)[:, :-1])
        idxs.append(pick)
    idx = np.concatenate(idxs)
    contrib = pd.DataFrame(np.concatenate(contribs), columns=cols, index=idx)
    return np.concatenate(inters), contrib, df.loc[idx, cols]


def trend_stats(inter: np.ndarray, cols: list) -> dict:
    pair = interaction_summary(inter, cols).values
    iu = np.triu_indices(len(cols), k=1)
    is_trend = np.array([c in TREND_FEATURE_COLS for c in cols])
    involves = (is_trend[:, None] | is_trend[None, :])[iu]
    mean_abs = np.abs(inter).mean(axis=0)
    return {"trend_interaction_share": pair[iu][involves].sum() / pair[iu].sum(),
            "trend_shap_mass": mean_abs[is_trend].sum() / mean_abs.sum()}


def label_shifted(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    [null] 피처는 전부 그대로 두고 라벨만 날짜축으로 k거래일 순환이동.

    처음엔 추세 피처를 밀었는데, 그러면 추세 피처와 atr_14/hist_vol_20d 같은 가격 기반 피처
    사이의 자연스러운 상관(같은 최근 가격 경로에서 나옴)까지 깨져서, 라벨과 무관한
    "피처끼리의 구조"가 실제 쪽 interaction에만 남음 -> null이 낮게 나와 H3가 쉽게 채택됨
    (합성 데이터 smoke test에서 확인). 라벨을 밀면 X의 결합 구조는 전부 유지되고 X->y 관계만
    끊김. 날짜축으로 같은 k만큼 밀기 때문에 라벨의 시기별 쏠림도 유지돼서, 날짜 식별자 피처가
    "시기를 외우는" 효과는 null에도 그대로 남음.

    (날짜 d, 종목 t)의 새 라벨 = (d를 k거래일 민 날짜, t)의 라벨. 그 날짜에 t가 풀에 없으면
    (편입 전후) t 자기 행들 안에서 k칸 순환이동한 값으로 채움 -- 라벨 결측 없이 종목별 라벨 비율 유지.
    """
    out = df.copy()
    all_dates = np.sort(df["date"].unique())
    pos = np.searchsorted(all_dates, df["date"].to_numpy())
    target_dates = all_dates[(pos + k) % len(all_dates)]

    lookup = df.set_index(["date", "ticker"])["label_tb_binary"]
    shifted = lookup.reindex(pd.MultiIndex.from_arrays([target_dates, df["ticker"].to_numpy()])).to_numpy(dtype=float, copy=True)

    missing = np.isnan(shifted)
    if missing.any():
        for ticker, rows in df[missing].groupby("ticker").groups.items():
            own = df.index[df["ticker"] == ticker]
            own_labels = df.loc[own, "label_tb_binary"].to_numpy()
            p = np.searchsorted(df.loc[own, "date"].to_numpy(), df.loc[rows, "date"].to_numpy())
            shifted[df.index.get_indexer(rows)] = own_labels[(p + k) % len(own)]
    out["label_tb_binary"] = shifted.astype(int)
    return out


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
    ax.set_title(f"KOSPI200 pool: trend x BASE SHAP interaction (OOS, seed={SEED})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_null(real: float, null: pd.Series, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(null * 100, bins=15, color="#B4B2A9", edgecolor="white", label=f"null ({len(null)} label shifts)")
    ax.axvline(null.quantile(0.95) * 100, color="#5F5E5A", ls="--", lw=1, label="null 95th pct")
    ax.axvline(real * 100, color="#534AB7", lw=2.2, label=f"actual ({real:.1%})")
    ax.set_xlabel("share of interaction involving trend features (%)")
    ax.set_ylabel("count")
    ax.set_title("H3: is the trend interaction bigger than period memorization?", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_h2(contrib: pd.DataFrame, X: pd.DataFrame, path: Path):
    up = X[REGIME_COL] > 0
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for mask, color, name in [(up, UP_COLOR, "uptrend"), (~up, DOWN_COLOR, "downtrend")]:
        ax.scatter(X.loc[mask, H2_FEATURE], contrib.loc[mask, H2_FEATURE], s=6, alpha=0.25, color=color)
        bx, by = binned_means(X.loc[mask, H2_FEATURE], contrib.loc[mask, H2_FEATURE])
        if bx is not None:
            ax.plot(bx, by, color=color, lw=2.2, marker="o", ms=4, label=f"{name} (n={mask.sum()})")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel(H2_FEATURE)
    ax.set_ylabel("SHAP value (log-odds of label=1)")
    ax.set_title(f"H2: does {H2_FEATURE} flip by regime? (KOSPI200 pool, OOS)", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load_pool()
    splits = walk_forward_splits_by_date(df["date"])
    cols = ARMS[ARM]
    inter, contrib, X = collect_oos_shap(df, cols, splits)
    print(f"SHAP 계산 행: {len(X)} (fold {len(splits[::FOLD_EVERY])}개 x 최대 {ROWS_PER_FOLD}행)")

    pair = interaction_summary(inter, cols)
    print("\n[1] mean |SHAP| 순위")
    print(contrib.abs().mean().sort_values(ascending=False).round(4).to_string())
    print("\n[2] 추세 x BASE interaction 상위 8쌍")
    print(pair.loc[TREND_FEATURE_COLS, FEATURE_COLS_BASE].stack().sort_values(ascending=False).head(8).round(4).to_string())

    # ---- H2 ----
    up = X[REGIME_COL] > 0
    r_up = X.loc[up, H2_FEATURE].corr(contrib.loc[up, H2_FEATURE], method="spearman")
    r_dn = X.loc[~up, H2_FEATURE].corr(contrib.loc[~up, H2_FEATURE], method="spearman")
    h2 = (r_up >= FLIP_MIN_RHO) and (r_dn <= -FLIP_MIN_RHO)
    print(f"\n>>> H2 ({H2_FEATURE} 국면별 반전): {'채택' if h2 else '기각'} "
          f"(up {r_up:+.2f} / down {r_dn:+.2f}, 기준 up >= +{FLIP_MIN_RHO}, down <= -{FLIP_MIN_RHO})")

    # ---- H3 ----
    n_dates = df["date"].nunique()
    rng = np.random.default_rng(SEED)
    real = trend_stats(inter, cols)
    null_rows = []
    print(f"\n[H3] 라벨 날짜축 순환이동 null {N_NULL}회")
    for i in range(N_NULL):
        k = int(rng.integers(NULL_MIN_SHIFT, n_dates - NULL_MIN_SHIFT))
        df_null = label_shifted(df, k)
        inter_null, _, _ = collect_oos_shap(df_null, cols, splits)
        null_rows.append({"shift": k, **trend_stats(inter_null, cols)})
        print(f"  null {i + 1}/{N_NULL} (shift={k}) 완료")
    null = pd.DataFrame(null_rows)
    for key, label in [("trend_interaction_share", "추세 낀 interaction 비중"),
                       ("trend_shap_mass", "추세 피처 SHAP 비중")]:
        print(f"  {label}: 실제 {real[key]:.1%} / null 평균 {null[key].mean():.1%} "
              f"(95 분위수 {null[key].quantile(0.95):.1%}) -> null보다 큰 비율 {(null[key] < real[key]).mean():.0%}")
    h3 = real["trend_interaction_share"] > null["trend_interaction_share"].quantile(0.95)
    print(f">>> H3 (null 95 분위수 초과): {'채택' if h3 else '기각'}")

    null.to_csv(ROOT / "data" / "trend_kospi200_interaction_null.csv", index=False)
    plot_heatmap(pair, IMG_DIR / "trend_kospi200_interaction_heatmap.png")
    plot_null(real["trend_interaction_share"], null["trend_interaction_share"], IMG_DIR / "trend_kospi200_null.png")
    plot_h2(contrib, X, IMG_DIR / "trend_kospi200_h2_hist_vol.png")
    print("\n저장 완료: docs/images/trend_kospi200_{interaction_heatmap,null,h2_hist_vol}.png")