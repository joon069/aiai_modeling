"""
3차시: 기준선 2개 + 모델 4개 비교 → scoreboard.csv

하는 일 3줄 요약
1. Train·Valid 에 '3초 안에 놓침 시작' 정답을 만들고, 사람 규칙 경보도 계산한다.
2. 로지스틱 회귀·결정트리·랜덤포레스트·XGBoost 를 '온도 포함(19개)'과 '온도 미포함(13개)'으로 각각 학습한다.
3. 모두 같은 Valid 로 채점해서 scoreboard.csv 에 한 줄씩 남긴다.

모델 설정은 라이브러리 기본값을 쓴다(random_state=42, 로지스틱 회귀만 max_iter=1000).
임계값은 Valid 에서 '정밀도 ≥ 16.7% 중 재현율 최대'가 되도록 고른다.
같은 Valid 로 임계값을 고르고 채점도 하므로 Valid 점수는 조금 낙관적이다 → 최종 확인은 Test 한 번.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import (FEATURES, FEATURES_NO_TEMP, MIN_PRECISION, RANDOM_STATE, SCOREBOARD_PATH,
                    Y, add_human_rule, load_split, make_pipeline, make_target,
                    recall_at_min_precision, xy)

warnings.filterwarnings("ignore", category=UserWarning)

# 1) 데이터: 규칙 경보는 놓친 행을 빼기 전에 계산 → 그다음 정답 만들기
train = make_target(add_human_rule(load_split("train")))
valid = make_target(add_human_rule(load_split("valid")))
print(f"Train {len(train)}행 (정답 {train[Y].sum()}), Valid {len(valid)}행 (정답 {valid[Y].sum()})")

rows = []


def record(name, inputs, y_tr, s_tr, y_va, s_va, note=""):
    """점수 계산 후 순위표에 한 줄 추가"""
    rec, prec, thr = recall_at_min_precision(y_va, s_va)
    alarm = s_va >= thr if not np.isnan(thr) else np.zeros(len(s_va), bool)
    tp = int((alarm & (y_va == 1)).sum())
    fp = int((alarm & (y_va == 0)).sum())
    rows.append({
        "모델": name, "입력": inputs,
        "Valid_재현율(정밀도≥16.7%)": round(rec, 3),
        "Valid_정밀도": round(prec, 3) if not np.isnan(prec) else None,
        "임계값": round(thr, 4) if not np.isnan(thr) else None,
        "경보수": int(alarm.sum()), "TP": tp, "FP": fp, "FN": int(y_va.sum()) - tp,
        "Valid_PR_AUC": round(average_precision_score(y_va, s_va), 3),
        "Train_PR_AUC": round(average_precision_score(y_tr, s_tr), 3),
        "비고": note,
    })


y_tr, y_va = train[Y].to_numpy(), valid[Y].to_numpy()

# 2-1) 기준선: 아무것도 안 함 (모든 행에 같은 점수 0 → 경보 없음)
record("아무것도 안 함", "-", y_tr, np.zeros(len(train)), y_va, np.zeros(len(valid)),
       "경보를 한 번도 안 울림. PR-AUC = 정답 비율")

# 2-2) 기준선: 사람 규칙 (0/1 경보라 임계값은 1 하나뿐)
#      정밀도 조건을 못 넘으면 1순위 지표는 0 이므로, 조건 적용 전 실제 성적도 비고에 남긴다.
rule_va = valid["rule_alarm"].to_numpy()
r_alarm = int(rule_va.sum())                       # 규칙이 울린 횟수
r_tp = int(((rule_va == 1) & (y_va == 1)).sum())   # 그중 진짜(3초 안에 놓침 시작)
record("사람 규칙", "그리퍼 전류 + 과거 3초", y_tr, train["rule_alarm"].to_numpy(), y_va, rule_va,
       f"Tool_current ≥ 0.15 A 이고 직전 3행 모두 < 0.15 A. 조건 적용 전: 경보 {r_alarm}번, "
       f"TP {r_tp}, 정밀도 {r_tp / max(r_alarm, 1):.3f}, 재현율 {r_tp / y_va.sum():.3f} → 정밀도 조건 미달")

# 3) 머신러닝 모델 4개 × 입력 2가지
models = {
    "로지스틱 회귀": (lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), True),
    "결정트리": (lambda: DecisionTreeClassifier(random_state=RANDOM_STATE), False),
    "랜덤포레스트": (lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1), False),
    "XGBoost": (lambda: XGBClassifier(random_state=RANDOM_STATE, n_jobs=2, eval_metric="logloss"), False),
}
for feats, label in [(FEATURES, "19개(온도 포함)"), (FEATURES_NO_TEMP, "13개(온도 미포함)")]:
    X_tr, _ = xy(train, feats)
    X_va, _ = xy(valid, feats)
    for name, (make, scale) in models.items():
        pipe = make_pipeline(make(), scale=scale)  # 전처리 기준값은 fit 할 때 Train 에서만
        pipe.fit(X_tr, y_tr)
        record(name, label, y_tr, pipe.predict_proba(X_tr)[:, 1],
               y_va, pipe.predict_proba(X_va)[:, 1])

board = (pd.DataFrame(rows)
         .sort_values(["Valid_재현율(정밀도≥16.7%)", "Valid_PR_AUC"], ascending=False)
         .reset_index(drop=True))
board.insert(0, "순위", board.index + 1)
board.to_csv(SCOREBOARD_PATH, index=False, encoding="utf-8-sig")
print(board.to_string(index=False))
