"""
4차시: 과적합 실험 · 임계값 실험 · 특성 중요도 (모두 Train 으로 학습, Valid 로 채점)

하는 일 3줄 요약
1. 3차시 1등(랜덤포레스트·온도 미포함)의 max_depth 를 바꿔 가며 Train·Valid PR-AUC 를 나란히 잰다.
2. 같은 모델(기본 설정)의 임계값을 0~1 사이로 옮기며 Valid 정밀도·재현율이 어떻게 바뀌는지 그린다.
3. 순열 중요도(permutation importance)로 모델이 어떤 열에 기댔는지 본다.
   열 하나를 Valid 안에서 무작위로 섞었을 때 PR-AUC 가 얼마나 떨어지는지 = 그 열의 중요도.
   (트리 기본 중요도는 값 종류가 많은 열을 부풀리는 경향이 있어서 비교용으로만 같이 남긴다)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve

from common import (C_LOST, C_NORMAL, C_TEXT, C_TEXT2, FEATURES_NO_TEMP, FIG_DIR, MIN_PRECISION,
                    RANDOM_STATE, REPORT_DIR, add_human_rule, load_split, make_pipeline,
                    make_target, recall_at_min_precision, setup_plot, xy)

setup_plot()
train = make_target(add_human_rule(load_split("train")))
valid = make_target(add_human_rule(load_split("valid")))
X_tr, y_tr = xy(train, FEATURES_NO_TEMP)
X_va, y_va = xy(valid, FEATURES_NO_TEMP)


def rf(depth=None):
    return make_pipeline(RandomForestClassifier(max_depth=depth, random_state=RANDOM_STATE, n_jobs=-1),
                         scale=False)


# ── 1) 과적합 실험 ────────────────────────────────────────────────────
depths = [1, 2, 3, 4, 6, 8, 12, 16, None]
rows = []
for d in depths:
    m = rf(d).fit(X_tr, y_tr)
    p_tr, p_va = m.predict_proba(X_tr)[:, 1], m.predict_proba(X_va)[:, 1]
    rec, prec, thr = recall_at_min_precision(y_va, p_va)
    trees = m.named_steps["model"].estimators_
    rows.append({"max_depth": "제한 없음" if d is None else d,
                 "Train_PR_AUC": average_precision_score(y_tr, p_tr),
                 "Valid_PR_AUC": average_precision_score(y_va, p_va),
                 "Valid_재현율(정밀도≥16.7%)": rec, "Valid_정밀도": prec, "임계값": thr,
                 "실제_평균_나무깊이": np.mean([t.get_depth() for t in trees])})
over = pd.DataFrame(rows)
over.to_csv(REPORT_DIR / "05_overfit_depth.csv", index=False, float_format="%.3f")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(len(depths))
xl = [str(v) for v in over["max_depth"]]
ax = axes[0]
for col, c, name in [("Train_PR_AUC", C_LOST, "Train"), ("Valid_PR_AUC", C_NORMAL, "Valid")]:
    ax.plot(x, over[col], color=c, lw=2, marker="o", markersize=6, markeredgecolor="white")
    ax.text(x[-1] + 0.15, over[col].iloc[-1], name, color=C_TEXT, va="center", fontsize=10)
best = over["Valid_PR_AUC"].idxmax()
ax.annotate(f"Valid 최고 {over['Valid_PR_AUC'][best]:.3f}\n(max_depth {xl[best]})",
            (x[best], over["Valid_PR_AUC"][best]), xytext=(0, 28), textcoords="offset points",
            ha="center", fontsize=8.5, color=C_TEXT2,
            arrowprops=dict(arrowstyle="-", color=C_TEXT2, lw=0.8))
ax.set_xticks(x, xl)
ax.set_xlabel("max_depth (나무가 연달아 할 수 있는 질문 수)")
ax.set_ylabel("PR-AUC")
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.4, len(x) - 0.2)
ax.set_title("Train·Valid PR-AUC", loc="left", fontsize=11)
ax.grid(axis="y")

ax = axes[1]
ax.bar(x, over["Valid_재현율(정밀도≥16.7%)"], color=C_NORMAL, width=0.65, edgecolor="white", linewidth=2)
for i, v in enumerate(over["Valid_재현율(정밀도≥16.7%)"]):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5, color=C_TEXT)
ax.set_xticks(x, xl)
ax.set_xlabel("max_depth")
ax.set_ylabel("재현율")
ax.set_ylim(0, max(0.7, over["Valid_재현율(정밀도≥16.7%)"].max() * 1.2))
ax.set_title("Valid 1순위 지표 (정밀도 ≥ 16.7%에서의 재현율)", loc="left", fontsize=11)
ax.grid(axis="y")
fig.suptitle("과적합 실험: 랜덤포레스트(온도 미포함) 나무 깊이를 바꾸면", x=0.01, ha="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.tight_layout()
fig.savefig(FIG_DIR / "overfit_depth.png")
plt.close(fig)

# ── 2) 임계값 실험 (3차시 1등 = 기본 설정) ─────────────────────────────
base = rf(None).fit(X_tr, y_tr)
p_va = base.predict_proba(X_va)[:, 1]
prec, rec, thr = precision_recall_curve(y_va, p_va)
prec, rec = prec[:-1], rec[:-1]
alarms = np.array([(p_va >= t).sum() for t in thr])
pd.DataFrame({"임계값": thr, "정밀도": prec, "재현율": rec, "경보수": alarms}).to_csv(
    REPORT_DIR / "05_threshold_curve.csv", index=False, float_format="%.4f")
chosen_rec, chosen_prec, chosen_thr = recall_at_min_precision(y_va, p_va)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(thr, rec, color=C_NORMAL, lw=2, drawstyle="steps-post")
ax.plot(thr, prec, color=C_LOST, lw=2, drawstyle="steps-post")
ax.text(thr[-1] + 0.01, rec[-1], "재현율", color=C_TEXT, va="center", fontsize=10)
ax.text(thr[-1] + 0.01, prec[-1], "정밀도", color=C_TEXT, va="center", fontsize=10)
ax.axhline(MIN_PRECISION, color=C_TEXT2, ls="--", lw=1)
ax.text(0.55, MIN_PRECISION + 0.015, "정밀도 조건선 16.7%", color=C_TEXT2, fontsize=8.5)
ax.axvline(chosen_thr, color=C_TEXT2, ls=":", lw=1)
ax.text(chosen_thr + 0.01, 0.93, f"고른 임계값 {chosen_thr:.2f}\n재현율 {chosen_rec:.3f}, 정밀도 {chosen_prec:.3f}",
        color=C_TEXT2, fontsize=8.5, va="top")
ax.set_xlabel("임계값 (모델이 낸 '3초 안에 놓칠 확률'이 이 값 이상이면 경보)")
ax.set_ylabel("비율")
ax.set_xlim(0, max(thr[-1] + 0.12, 0.6))
ax.set_ylim(0, 1.02)
ax.grid(axis="y")
ax.set_title("임계값 실험: 경보 기준을 옮기면 정밀도·재현율이 어떻게 바뀌나 (Valid)", loc="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.tight_layout()
fig.savefig(FIG_DIR / "threshold_curve.png")
plt.close(fig)

# ── 3) 특성 중요도 ───────────────────────────────────────────────────
perm = permutation_importance(base, X_va, y_va, scoring="average_precision",
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
imp = pd.DataFrame({"열": FEATURES_NO_TEMP,
                    "순열중요도_평균(PR-AUC 감소)": perm.importances_mean,
                    "순열중요도_표준편차": perm.importances_std,
                    "트리기본중요도": base.named_steps["model"].feature_importances_}
                   ).sort_values("순열중요도_평균(PR-AUC 감소)", ascending=False)
imp.to_csv(REPORT_DIR / "05_feature_importance.csv", index=False, float_format="%.4f")

fig, ax = plt.subplots(figsize=(8, 4.6))
s = imp.iloc[::-1]
ax.barh(s["열"], s["순열중요도_평균(PR-AUC 감소)"], xerr=s["순열중요도_표준편차"],
        color=C_NORMAL, height=0.65, edgecolor="white", linewidth=2,
        error_kw=dict(ecolor=C_TEXT2, lw=1, capsize=2))
ax.axvline(0, color=C_TEXT2, lw=0.8)
ax.set_xlabel("열을 섞었을 때 Valid PR-AUC가 떨어진 정도 (클수록 중요, 막대 끝 선 = 10번 반복의 흔들림)")
ax.grid(axis="x")
ax.set_title("특성 중요도: 랜덤포레스트(온도 미포함)가 기댄 열", loc="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.tight_layout()
fig.savefig(FIG_DIR / "feature_importance.png")
plt.close(fig)

print(over.round(3).to_string(index=False))
print(f"\n임계값 {chosen_thr:.3f}: 재현율 {chosen_rec:.3f}, 정밀도 {chosen_prec:.3f}")
print(imp.round(4).to_string(index=False))
