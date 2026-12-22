"""
4차시 보충: 최종 모델(랜덤포레스트 max_depth=6, 온도 미포함)의 특성 중요도 (Valid)

하는 일 3줄 요약
1. 최종 모델을 Train 으로 학습한다 (06_final_test.py 와 같은 설정).
2. Valid 에서 열 하나씩 무작위로 섞어 PR-AUC 가 얼마나 떨어지는지 10번 반복해 잰다 (순열 중요도).
3. 표와 그림으로 남긴다. 05_overfit_threshold_importance.py 의 중요도는 깊이 제한 없는 모델 기준이라 따로 계산했다.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from common import (C_NORMAL, C_TEXT, C_TEXT2, FEATURES_NO_TEMP, FIG_DIR, RANDOM_STATE, REPORT_DIR,
                    add_human_rule, load_split, make_pipeline, make_target, setup_plot, xy)

setup_plot()
train = make_target(add_human_rule(load_split("train")))
valid = make_target(add_human_rule(load_split("valid")))
X_tr, y_tr = xy(train, FEATURES_NO_TEMP)
X_va, y_va = xy(valid, FEATURES_NO_TEMP)
model = make_pipeline(RandomForestClassifier(max_depth=6, random_state=RANDOM_STATE, n_jobs=-1),
                      scale=False).fit(X_tr, y_tr)

perm = permutation_importance(model, X_va, y_va, scoring="average_precision",
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
imp = pd.DataFrame({"열": FEATURES_NO_TEMP,
                    "순열중요도_평균(PR-AUC 감소)": perm.importances_mean,
                    "순열중요도_표준편차": perm.importances_std}
                   ).sort_values("순열중요도_평균(PR-AUC 감소)", ascending=False)
imp.to_csv(REPORT_DIR / "05b_final_importance.csv", index=False, float_format="%.4f")

fig, ax = plt.subplots(figsize=(8, 4.6))
s = imp.iloc[::-1]
ax.barh(s["열"], s["순열중요도_평균(PR-AUC 감소)"], xerr=s["순열중요도_표준편차"],
        color=C_NORMAL, height=0.65, edgecolor="white", linewidth=2,
        error_kw=dict(ecolor=C_TEXT2, lw=1, capsize=2))
ax.axvline(0, color=C_TEXT2, lw=0.8)
ax.set_xlabel("열을 섞었을 때 Valid PR-AUC가 떨어진 정도 (클수록 중요, 막대 끝 선 = 10번 반복의 흔들림)")
ax.grid(axis="x")
ax.set_title("최종 모델(랜덤포레스트 깊이 6, 온도 미포함)의 특성 중요도", loc="left",
             fontsize=12, fontweight="bold", color=C_TEXT)
fig.tight_layout()
fig.savefig(FIG_DIR / "feature_importance_final.png")
print(imp.round(4).to_string(index=False))
