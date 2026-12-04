"""
README 대표 그래프: "AUC는 전부 개선됐는데, 실전 수익률은?"

각 대체 데이터 실험에서 BASE(가격 feature만)와 COMBINED(+대체 데이터)의
백테스트 누적수익률을 나란히 비교한다. 숫자는 README '핵심 발견' 표에서 가져온 값.

실행 (레포 루트에서):
    python src/plot_auc_vs_return.py
결과:
    docs/images/auc_vs_return.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# ---------------------------------------------------------------
# 한글 폰트 설정 (Windows: 맑은 고딕 / macOS: 애플고딕 / Linux: 나눔고딕)
# ---------------------------------------------------------------
for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if any(font in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지

# ---------------------------------------------------------------
# 데이터 (README 핵심 발견 표 기준)
# (라벨, ΔAUC 표시, BASE 수익률 %, COMBINED 수익률 %)
# ---------------------------------------------------------------
experiments = [
    ("수급\n현대로템 h=5",               "ΔAUC +0.027", 271.9, 497.2),
    ("환율\n현대로템 h=3",               "ΔAUC +0.011",  13.6, 157.2),
    ("환율\n현대로템 h=3\n(2025년 제외)", "",             -53.0,  -8.4),
    ("환율\n대한제강 h=3",               "ΔAUC +0.015", -24.4, -60.9),
    ("외국인보유율\n현대로템 h=5",        "ΔAUC +0.023", 258.2, 113.8),
    ("외국인보유율\n삼성전자 h=5",        "ΔAUC +0.010", 819.8, 431.5),
]

labels = [e[0] for e in experiments]
auc_notes = [e[1] for e in experiments]
base = np.array([e[2] for e in experiments])
combined = np.array([e[3] for e in experiments])

# ---------------------------------------------------------------
# 그리기
# ---------------------------------------------------------------
BASE_COLOR = "#9AA5B1"      # 회색: 기준선
COMBINED_COLOR = "#2F6FDE"  # 파랑: 대체 데이터 추가
WORSE_COLOR = "#D9534F"     # 빨강: COMBINED가 더 나빠진 경우

x = np.arange(len(labels))
width = 0.38

fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)

ax.bar(x - width / 2, base, width, label="BASE (가격 feature만)", color=BASE_COLOR)
combined_colors = [COMBINED_COLOR if c >= b else WORSE_COLOR for b, c in zip(base, combined)]
ax.bar(x + width / 2, combined, width, color=combined_colors)

# 범례 (COMBINED는 개선/악화 두 색을 모두 표시)
from matplotlib.patches import Patch
ax.legend(
    handles=[
        Patch(color=BASE_COLOR, label="BASE (가격 feature만)"),
        Patch(color=COMBINED_COLOR, label="COMBINED — 수익률 개선"),
        Patch(color=WORSE_COLOR, label="COMBINED — 수익률 악화"),
    ],
    loc="upper left",
    frameon=False,
)

# 막대 위 수익률 숫자
for xi, (b, c) in enumerate(zip(base, combined)):
    for pos, val in ((xi - width / 2, b), (xi + width / 2, c)):
        offset = 12 if val >= 0 else -12
        ax.text(pos, val + offset, f"{val:.0f}%", ha="center",
                va="bottom" if val >= 0 else "top", fontsize=8.5)

# x축 아래 ΔAUC 표시: 모든 실험에서 AUC는 개선됐다는 점 강조
ax.set_xticks(x)
ax.set_xticklabels(
    [f"{lab}\n{note}" if note else lab for lab, note in zip(labels, auc_notes)],
    fontsize=9,
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("백테스트 누적수익률 (%)")
ax.set_title(
    "AUC는 모든 실험에서 개선됐지만, 실전 수익률은 오히려 악화되기도 했다",
    fontsize=13, fontweight="bold", pad=14,
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
ax.set_ylim(min(base.min(), combined.min()) - 80, max(base.max(), combined.max()) + 80)

fig.text(
    0.01, 0.01,
    "※ 거래비용 반영, threshold=0.55. '2025년 제외'는 국면 지배 연도(방산주 랠리)의 거래를 제거하고 재계산한 결과",
    fontsize=8, color="gray",
)

fig.tight_layout(rect=(0, 0.03, 1, 1))

# ---------------------------------------------------------------
# 저장: 레포 루트 기준 docs/images/
# ---------------------------------------------------------------
out_dir = Path(__file__).resolve().parent.parent / "docs" / "images"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "auc_vs_return.png"
fig.savefig(out_path, bbox_inches="tight", facecolor="white")
print(f"저장 완료: {out_path}")