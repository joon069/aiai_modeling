"""
2차시 추가 탐색: 놓침이 '시작되기 전'에 무슨 일이 있나 (Train 만 사용)

질문이 '감지'에서 '예측(N초 안에 시작되나)'으로 바뀌어서,
놓친 행과 정상 행을 비교한 03_eda.py 대신 '시작 직전 행'을 따로 본다.

하는 일 3줄 요약
1. 사이클 시작 후 몇 초째에 놓침이 시작됐는지 센다.
2. 놓침이 없던 정상 사이클에서, 몇 초째에 그리퍼 전류가 튀는지(> 0.15 A) 비율을 센다.
3. 놓침 시작 1~4초 전 행의 값이 정상 행과 얼마나 다른지 표로 남긴다.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (C_LOST, C_NORMAL, C_TEXT, C_TEXT2, FEATURES, FIG_DIR, REPORT_DIR,
                    TARGET, load_split, setup_plot)

SPIKE = 0.15  # 그리퍼 전류가 '튀었다'고 볼 기준 (정상 행 중앙값 약 0.085 A의 두 배 정도)
MAX_SEC = 30

setup_plot()
tr = load_split("train").reset_index(drop=True)
g = tr[TARGET].to_numpy()
cid = tr["cycle_id"].to_numpy()
sec = tr.groupby("cycle_id").cumcount().to_numpy()  # 사이클 시작 후 몇 번째 초인지
onset = np.where((g == 1) & (np.r_[0, g[:-1]] == 0))[0]  # 놓침이 '시작된' 행

# ── 1) 놓침 시작 시점 분포 ───────────────────────────────────────────
onset_sec = pd.Series(sec[onset]).value_counts().reindex(range(MAX_SEC), fill_value=0)

# ── 2) 정상 사이클에서 그리퍼 전류가 튀는 시점 ────────────────────────
had_loss = tr.groupby("cycle_id")[TARGET].transform("max").to_numpy() == 1
normal_cyc = tr[~had_loss].assign(sec=sec[~had_loss])
spike_rate = (normal_cyc.assign(spike=normal_cyc["Tool_current"] > SPIKE)
              .groupby("sec")["spike"].mean().reindex(range(MAX_SEC)))

fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
x = np.arange(MAX_SEC)
axes[0].bar(x, onset_sec.values, width=0.8, color=C_LOST, edgecolor="white", linewidth=1)
axes[0].set_ylabel("놓침 시작 횟수")
axes[0].set_title(f"놓침이 시작된 시점 (Train, 총 {len(onset)}번)", loc="left", fontsize=11)
axes[1].bar(x, spike_rate.values * 100, width=0.8, color=C_NORMAL, edgecolor="white", linewidth=1)
axes[1].set_ylabel("튄 사이클 비율 (%)")
axes[1].set_title(f"놓침 없던 정상 사이클에서 그리퍼 전류가 {SPIKE} A를 넘은 시점",
                  loc="left", fontsize=11)
axes[1].set_xlabel("사이클 시작 후 경과 시간 (초)")
for ax in axes:
    ax.grid(axis="y")
fig.suptitle("Train: 놓침은 사이클의 언제 시작되고, 그리퍼는 언제 움직이나",
             x=0.01, ha="left", fontsize=12, fontweight="bold", color=C_TEXT)
fig.tight_layout()
fig.savefig(FIG_DIR / "eda3_onset_timing.png")
plt.close(fig)

# ── 3) 시작 1~4초 전 행 vs 정상 행 ───────────────────────────────────
normal_rows = tr[g == 0]
rows = []
for f in [c for c in FEATURES if not c.startswith("Temperature")]:
    r = {"열": f, "정상행_중앙값": normal_rows[f].median()}
    for k in (1, 2, 3, 4):
        idx = onset - k
        ok = (idx >= 0) & (cid[np.clip(idx, 0, None)] == cid[onset])  # 같은 사이클 안에서만
        v = tr[f].to_numpy()[idx[ok]]
        r[f"{k}초전_중앙값"] = np.nanmedian(v)
        if f == "Tool_current":
            r[f"{k}초전_튄비율"] = np.mean(v > SPIKE)
    rows.append(r)
table = pd.DataFrame(rows)
table.to_csv(REPORT_DIR / "04_before_onset_train.csv", index=False, float_format="%.3f")

# 직전 그리퍼 스파이크부터 놓침 시작까지 걸린 시간
lags = []
for i in onset:
    j = i - 1
    while j >= 0 and cid[j] == cid[i] and tr.at[j, "Tool_current"] <= SPIKE:
        j -= 1
    lags.append(i - j if j >= 0 and cid[j] == cid[i] else None)
lag_s = pd.Series(lags, dtype="float")

print(f"놓침 시작 {len(onset)}번, 시작 시점(초): {sorted(sec[onset].tolist())}")
print("정상 행 그리퍼 전류 >0.15 비율:", round((normal_rows['Tool_current'] > SPIKE).mean(), 3))
print("시작 행 자체에서 >0.15 비율:", round((tr['Tool_current'].to_numpy()[onset] > SPIKE).mean(), 3))
print("직전 스파이크→시작 간격 분포:", lag_s.value_counts(dropna=False).sort_index().to_dict())
for n in (2, 3, 4):
    print(f"  간격 1~{n}초 안: {(lag_s <= n).sum()}번 / {len(onset)}번")
print(table.round(3).to_string())
