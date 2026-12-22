"""
설명용 그래프: 정상 사이클 하나와 파지 상실이 있었던 사이클 하나를 나란히 비교 (Train 만 사용)

하는 일 3줄 요약
1. Train 에서 정상 사이클(cycle_id=4)과 파지 상실 사이클(cycle_id=6)을 꺼낸다.
2. 그리퍼 전류, 어깨(J1) 전류, 바닥 회전(J0) 속도를 1초 간격 그대로 그린다.
3. 파지 상실 플래그가 켜진 구간을 주황색 배경으로 칠한다.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import C_LOST, C_NORMAL, C_TEXT, C_TEXT2, FIG_DIR, TARGET, load_split, setup_plot

setup_plot()
tr = load_split("train")
cycles = {"정상 사이클 (cycle_id 4)": 4, "파지 상실이 있던 사이클 (cycle_id 6)": 6}
rows = [("Tool_current", "그리퍼 전류 (A)"),
        ("Current_J1", "어깨 J1 전류 (A)"),
        ("Speed_J0", "바닥 J0 회전 속도")]

fig, axes = plt.subplots(len(rows), 2, figsize=(11, 6.4), sharex="col", sharey="row")
for j, (title, cid) in enumerate(cycles.items()):
    c = tr[tr["cycle_id"] == cid].reset_index(drop=True)
    t = np.arange(len(c))  # 사이클 시작부터 지난 초
    for i, (col, label) in enumerate(rows):
        ax = axes[i, j]
        # 파지 상실 구간 배경
        lost = c[TARGET].to_numpy() == 1
        for k in np.where(lost)[0]:
            ax.axvspan(k - 0.5, k + 0.5, color=C_LOST, alpha=0.18, lw=0)
        ax.plot(t, c[col], color=C_NORMAL, lw=2, marker="o", markersize=4,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.grid(axis="y")
        if j == 0:
            ax.set_ylabel(label, fontsize=9)
        if i == 0:
            ax.set_title(title, loc="left", fontsize=11)
        if i == len(rows) - 1:
            ax.set_xlabel("사이클 시작 후 경과 시간 (초, 점 하나 = 1초에 한 번 찍은 값)")
fig.suptitle("한 사이클 안에서 센서 값이 어떻게 움직이나 (Train)", x=0.01, y=0.995, ha="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.text(0.01, 0.945, "주황 배경 = 로봇이 '파지 상실'로 기록한 초", color=C_TEXT2, fontsize=9, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "explain_cycle_compare.png")
print("저장:", FIG_DIR / "explain_cycle_compare.png")
