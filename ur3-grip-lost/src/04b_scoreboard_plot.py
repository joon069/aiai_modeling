"""
3차시: 순위표 막대그래프 (보고서 필수 그림)

하는 일 3줄 요약
1. scoreboard.csv 를 읽는다.
2. 왼쪽에 1순위 지표(정밀도 ≥ 16.7%에서의 재현율), 오른쪽에 보조 지표(PR-AUC)를 같은 순서로 그린다.
3. 기준선 두 개는 회색, 머신러닝 모델은 파란색으로 칠한다.
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import C_NORMAL, C_TEXT, C_TEXT2, FIG_DIR, SCOREBOARD_PATH, setup_plot

setup_plot()
b = pd.read_csv(SCOREBOARD_PATH).iloc[::-1]  # 1등이 맨 위로 오게 뒤집기
def short(model, inputs):
    """막대 이름: 머신러닝 모델만 '· 온도 포함/미포함'을 붙인다"""
    if "(" in inputs:
        return f"{model} · {inputs.split('(')[1].rstrip(')')}"
    return model


labels = [short(m, i) for m, i in zip(b["모델"], b["입력"])]
colors = ["#9e9e9e" if m in ("아무것도 안 함", "사람 규칙") else C_NORMAL for m in b["모델"]]
base_rate = b.loc[b["모델"] == "아무것도 안 함", "Valid_PR_AUC"].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True,
                         gridspec_kw={"width_ratios": [1.15, 1]})
panels = [("Valid_재현율(정밀도≥16.7%)", "1순위: 재현율 (정밀도 ≥ 16.7% 조건)"),
          ("Valid_PR_AUC", "보조: PR-AUC")]
for ax, (col, title) in zip(axes, panels):
    vals = b[col].fillna(0)
    ax.barh(labels, vals, color=colors, height=0.7, edgecolor="white", linewidth=2)
    for y, v in enumerate(vals):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9, color=C_TEXT)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlim(0, max(vals.max() * 1.25, 0.1))
    ax.grid(axis="x")
axes[1].axvline(base_rate, color=C_TEXT2, ls="--", lw=1)
axes[1].text(base_rate + 0.005, len(b) - 0.45, f"찍기 수준(정답 비율 {base_rate:.3f})", color=C_TEXT2, fontsize=8.5)
fig.suptitle("Valid 순위표: 3초 안에 놓침이 시작될지 예측", x=0.01, ha="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.text(0.01, 0.005, "회색 = 기준선, 파랑 = 머신러닝 모델. 임계값은 Valid에서 골라서 Valid 점수는 조금 낙관적임",
         color=C_TEXT2, fontsize=8.5)
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig(FIG_DIR / "scoreboard_bar.png")
print("저장:", FIG_DIR / "scoreboard_bar.png")
