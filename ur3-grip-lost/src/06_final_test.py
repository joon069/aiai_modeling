"""
5차시: 최종 판정 — test.csv 를 읽는 유일한 파일

하는 일 3줄 요약
1. 최종 모델(랜덤포레스트, max_depth=6, 온도 미포함)을 Train 으로 학습한다.
2. 임계값은 Valid 에서 '정밀도 ≥ 16.7% 중 재현율 최대'로 고정한다. Test 를 보고 바꾸지 않는다.
3. Test 를 딱 한 번 채점하고 혼동행렬 그림과 결과 파일을 남긴다. 결과 파일이 이미 있으면 다시 돌지 않는다.

실행:  python 06_final_test.py 최종판정
점검:  python 06_final_test.py 점검      (Test 대신 Valid 로 코드만 확인. test.csv 를 읽지 않음)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from common import (C_NORMAL, C_TEXT, DATA_DIR, FEATURES_NO_TEMP, FIG_DIR, RANDOM_STATE,
                    REPORT_DIR, Y, add_human_rule, load_split, make_pipeline, make_target,
                    recall_at_min_precision, setup_plot, xy)

MAX_DEPTH = 6  # 준영이 Test 보기 전에 16 → 6 으로 최종 결정
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
if MODE not in ("최종판정", "점검"):
    sys.exit("사용법: python 06_final_test.py 최종판정   (또는 점검)")
RESULT_PATH = REPORT_DIR / ("06_final_test.txt" if MODE == "최종판정" else "06_dryrun_valid.txt")
if MODE == "최종판정" and RESULT_PATH.exists():
    print("이미 최종 판정을 했다. Test 는 한 번만 본다. 기록된 결과:\n")
    print(RESULT_PATH.read_text(encoding="utf-8"))
    sys.exit(0)

# 1) 최종 모델 학습 (Train 만)
train = make_target(add_human_rule(load_split("train")))
valid = make_target(add_human_rule(load_split("valid")))
X_tr, y_tr = xy(train, FEATURES_NO_TEMP)
X_va, y_va = xy(valid, FEATURES_NO_TEMP)
model = make_pipeline(RandomForestClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_STATE, n_jobs=-1),
                      scale=False).fit(X_tr, y_tr)

# 2) 임계값은 Valid 에서 고정
_, _, THRESHOLD = recall_at_min_precision(y_va, model.predict_proba(X_va)[:, 1])

# 3) 채점할 데이터: 최종판정이면 test.csv (여기서 처음이자 마지막으로 읽음), 점검이면 Valid
if MODE == "최종판정":
    raw = pd.read_csv(DATA_DIR / "test.csv")
else:
    raw = load_split("valid")
target = make_target(add_human_rule(raw))
X_te, y_te = xy(target, FEATURES_NO_TEMP)
y_te = y_te.to_numpy()
score = model.predict_proba(X_te)[:, 1]
alarm = score >= THRESHOLD


def counts(a):
    tp = int((a & (y_te == 1)).sum()); fp = int((a & (y_te == 0)).sum())
    fn = int((~a & (y_te == 1)).sum()); tn = int((~a & (y_te == 0)).sum())
    return tp, fp, fn, tn


tp, fp, fn, tn = counts(alarm)
recall = tp / max(tp + fn, 1)
precision = tp / max(tp + fp, 1)
rule = target["rule_alarm"].to_numpy() == 1
r_tp, r_fp, r_fn, _ = counts(rule)

name = "Test" if MODE == "최종판정" else "Valid(점검)"
lines = [
    f"[{name}] 최종 모델: 랜덤포레스트 max_depth={MAX_DEPTH}, 온도 미포함 13개 열, 임계값 {THRESHOLD:.4f} (Valid에서 고정)",
    f"행 {len(y_te)}개 (이미 놓친 행 제외), 정답(3초 안에 놓침 시작) {int(y_te.sum())}행",
    f"경보 {int(alarm.sum())}번: TP {tp}, FP {fp}, FN {fn}, TN {tn}",
    f"재현율 {recall:.3f}, 정밀도 {precision:.3f} → 정밀도 조건(≥ 0.167) {'충족' if precision >= 1/6 else '미달'}",
    f"PR-AUC {average_precision_score(y_te, score):.3f} (찍기 수준 = 정답 비율 {y_te.mean():.3f})",
    f"참고 · 사람 규칙: 경보 {int(rule.sum())}번, TP {r_tp}, 재현율 {r_tp / max(r_tp + r_fn, 1):.3f}, "
    f"정밀도 {r_tp / max(r_tp + r_fp, 1):.3f}",
    "참고 · 아무것도 안 함: 재현율 0",
]
text = "\n".join(lines)
print(text)
RESULT_PATH.write_text(text, encoding="utf-8")

# 혼동행렬 그림 (보고서 필수 그림)
setup_plot()
cm = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("one_hue", ["#eef4fc", C_NORMAL]))
names = [["TN 맞게 조용", "FP 헛경보"], ["FN 놓침", "TP 맞게 경보"]]
for i in range(2):
    for j in range(2):
        dark = cm[i, j] > cm.max() * 0.6
        ax.text(j, i, f"{cm[i, j]}\n{names[i][j]}", ha="center", va="center", fontsize=11,
                color="white" if dark else C_TEXT)
ax.set_xticks([0, 1], ["경보 안 함", "경보"])
ax.set_yticks([0, 1], ["실제: 3초 안 놓침 없음", "실제: 3초 안 놓침 시작"])
ax.set_title(f"{name} 혼동행렬 (재현율 {recall:.3f}, 정밀도 {precision:.3f})", loc="left",
             fontsize=11, fontweight="bold", color=C_TEXT)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / ("confusion_matrix_test.png" if MODE == "최종판정" else "confusion_matrix_dryrun.png"))
