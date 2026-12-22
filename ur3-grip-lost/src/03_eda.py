"""
2차시: 탐색 그래프 2개 (Train 만 사용)

하는 일 3줄 요약
1. Train 구간에서 관절 온도가 시간에 따라 어떻게 변하고, 파지 상실이 언제 일어났는지 한 그래프에 찍는다.
2. 정상 행과 파지 상실 행의 평균 차이(표준편차 단위)를 열마다 계산해 표로 남긴다.
3. 차이가 큰 열 4개의 분포를 상자그림으로 비교한다. 사람 규칙 기준선을 정할 때 참고용.

Valid·Test 는 보지 않는다. 그래프를 보고 규칙이나 모델을 고르면,
본 데이터에 맞춘 셈이 되어 Valid·Test 점수가 실제보다 좋게 나오기 때문이다.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import (C_GRID, C_LOST, C_NORMAL, C_TEXT, C_TEXT2, FEATURES, FIG_DIR,
                    REPORT_DIR, TARGET, load_split, setup_plot)

setup_plot()
FIG_DIR.mkdir(exist_ok=True)
tr = load_split("train").reset_index(drop=True)
y = tr[TARGET]

# ── 그래프 1: 시간에 따른 J3 온도 + 파지 상실 위치 ─────────────────────
fig, ax = plt.subplots(figsize=(9, 3.6))
t = np.arange(len(tr))  # 행 번호 ≈ 초 (1초에 한 번 기록)
# 기록이 약 5시간 끊긴 지점: 원본 Num 2,869 와 2,870 사이. 선을 이어 그리면 연속처럼 보이므로 두 구간을 따로 그린다.
gap = int(np.argmax(tr["Num"].to_numpy() >= 2870))
for seg in (slice(0, gap), slice(gap, None)):
    ax.plot(t[seg], tr["Temperature_J3"].iloc[seg], color=C_NORMAL, lw=2,
            label="J3 관절 온도" if seg.start == 0 else None)
ax.axvline(gap - 0.5, color=C_TEXT2, lw=1, ls="--")
ax.text(gap + 30, 37.2, "← 여기서 기록이 약 5시간 끊김\n(1구간 오전 / 2구간 오후)", color=C_TEXT2, fontsize=8.5)
lost = y == 1
ax.scatter(t[lost], tr.loc[lost, "Temperature_J3"], s=36, color=C_LOST,
           edgecolor="white", linewidth=1.5, zorder=3, label="파지 상실 발생 행")
ax.set_xlabel("Train 구간의 행 순서 (약 1초 간격, 점선에서만 시간이 건너뜀)")
ax.set_ylabel("온도 (°C)")
ax.set_title("Train: J3 관절 온도와 파지 상실이 일어난 위치", loc="left", pad=20)
ax.grid(axis="y")
ax.legend(frameon=False, loc="lower right", labelcolor=C_TEXT)
ax.text(0.0, 1.02, f"파지 상실 {lost.sum()}행 / 전체 {len(tr):,}행 = {lost.mean():.1%}",
        transform=ax.transAxes, color=C_TEXT2, fontsize=9, va="bottom")
fig.savefig(FIG_DIR / "eda1_temperature_timeline.png")
plt.close(fig)

# ── 평균 차이 표 (표준편차 단위) ───────────────────────────────────────
X = tr[FEATURES]
diff = ((X[y == 1].mean() - X[y == 0].mean()) / X.std()).sort_values(key=np.abs, ascending=False)
diff.round(2).to_csv(REPORT_DIR / "03_feature_diff_train.csv", header=["표준화_평균차"])

# ── 그래프 2: 차이 큰 열 4개 상자그림 ─────────────────────────────────
# 온도 6개는 서로 거의 같은 움직임이라 대표로 하나(J3)만 고른다.
picked = ["Temperature_J3"] + [c for c in diff.index if not c.startswith("Temperature")][:3]
units = {"Temperature": "°C", "Current": "A", "Speed": "rad/s", "Tool": "A"}
fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
for ax, col in zip(axes, picked):
    data = [X.loc[y == 0, col].dropna(), X.loc[y == 1, col].dropna()]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=2, markerfacecolor=C_TEXT2,
                                    markeredgewidth=0, alpha=0.4),
                    medianprops=dict(color="white", lw=2),
                    whiskerprops=dict(color=C_TEXT2), capprops=dict(color=C_TEXT2))
    for patch, c in zip(bp["boxes"], [C_NORMAL, C_LOST]):
        patch.set_facecolor(c)
        patch.set_edgecolor("white")
    ax.set_xticks([1, 2], ["정상", "파지 상실"])
    unit = next(v for k, v in units.items() if col.startswith(k))
    ax.set_title(f"{col}\n평균 차이 {diff[col]:+.2f} SD", fontsize=10, loc="left")
    ax.set_ylabel(unit)
    ax.grid(axis="y")
fig.suptitle("Train: 정상과 파지 상실의 차이가 큰 열 4개", x=0.01, ha="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.tight_layout()
fig.savefig(FIG_DIR / "eda2_feature_boxplots.png")
plt.close(fig)

print("표준화 평균차 (파지 상실 - 정상) / 표준편차, Train 기준:")
print(diff.round(2).to_string())
