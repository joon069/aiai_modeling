"""
2차시: Train / Valid / Test 분할

하는 일 3줄 요약
1. 사이클 번호가 중간에 다시 시작되므로, 행 순서를 따라 '사이클이 바뀔 때마다 +1' 하는 cycle_id 를 새로 만든다.
2. 센서 값이 전부 빈 행은 지운다. 통계값(평균 등)을 쓰지 않는 규칙이라 누수가 없다.
3. 시간 순으로 앞 60% 사이클 = Train, 다음 20% = Valid, 마지막 20% = Test 로 나눈다.

왜 행을 무작위로 섞지 않나?
- 센서는 1초에 한 번 기록된다. 붙어 있는 두 행은 거의 똑같다.
- 파지 상실은 한 번 일어나면 최대 19행 연속으로 이어진다.
- 행을 섞으면 같은 사건의 앞뒤 행이 Train 과 Valid 에 나뉘어 들어가서, 모델이 '본 문제를 또 푸는' 셈이 된다.
- 실제로 이 모델을 쓸 때는 '앞으로 올 사이클'을 맞혀야 하므로 시간 순 분할이 현실과 같다.
"""
import pandas as pd

from common import DATA_DIR, FEATURES, RAW_PATH, REPORT_DIR, TARGET

df = pd.read_excel(RAW_PATH)
df.columns = [c.strip() for c in df.columns]

# 1) 행 순서(Num)는 시간 순서와 같다. 사이클이 바뀌는 지점마다 +1
df = df.sort_values("Num").reset_index(drop=True)
df["cycle_id"] = (df["cycle"] != df["cycle"].shift()).cumsum()

# 2) 센서 19개가 전부 비어 있는 행 제거
all_empty = df[FEATURES].isna().all(axis=1)
n_before = len(df)
df = df[~all_empty].copy()
df[TARGET] = df[TARGET].astype(int)

# 3) 시간 순 60 / 20 / 20 (사이클 단위)
cycles = df["cycle_id"].drop_duplicates().tolist()
a, b = int(len(cycles) * 0.6), int(len(cycles) * 0.8)
parts = {"train": cycles[:a], "valid": cycles[a:b], "test": cycles[b:]}

lines = [f"센서가 전부 빈 행 {all_empty.sum()}개 제거: {n_before} → {len(df)}행",
         f"사이클 구간 {len(cycles)}개를 시간 순으로 분할"]
for name, cs in parts.items():
    sub = df[df["cycle_id"].isin(cs)]
    sub.to_csv(DATA_DIR / f"{name}.csv", index=False)
    lines.append(
        f"{name:5s}: 사이클 {len(cs):3d}개, {len(sub):5d}행, 파지 상실 {sub[TARGET].sum():3d}행 "
        f"({sub[TARGET].mean():.2%}), 파지 상실이 있던 사이클 {sub.groupby('cycle_id')[TARGET].max().sum()}개"
    )

# 남은 부분 결측(일부 열만 빈 행) 개수 — Pipeline 의 중앙값 채우기가 처리한다
lines.append(f"일부 열만 빈 행: {df[FEATURES].isna().any(axis=1).sum()}개 (Train 중앙값으로 채움)")

text = "\n".join(lines)
print(text)
(REPORT_DIR / "02_split.txt").write_text(text, encoding="utf-8")
