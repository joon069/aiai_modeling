"""
1차시: 데이터 크기·열·정답 비율 확인

하는 일 3줄 요약
1. 원본 엑셀을 읽어서 행·열 개수와 열 이름을 출력한다.
2. 열마다 결측(빈칸)이 몇 개인지 센다.
3. 정답(grip_lost)이 1인 비율을 계산한다. 비율이 너무 작으면 '정확도'만 보면 안 되기 때문.
"""
import pandas as pd

from common import RAW_PATH, REPORT_DIR, TARGET

df = pd.read_excel(RAW_PATH)
df.columns = [c.strip() for c in df.columns]  # 'cycle ' 처럼 뒤에 붙은 공백 제거

lines = []
lines.append(f"행 x 열: {df.shape[0]} x {df.shape[1]}")
lines.append("열 이름: " + ", ".join(df.columns))

na = df.isna().sum()
lines.append("결측이 있는 열: " + ", ".join(f"{c}={n}" for c, n in na[na > 0].items()))

pos = int(df[TARGET].sum())
lines.append(f"정답 {TARGET}=1: {pos}행 / 전체 {len(df)}행 = {pos / len(df):.2%}")
lines.append(f"보호 정지=1: {int(df['Robot_ProtectiveStop'].sum())}행")
lines.append(f"cycle 고유값 {df['cycle'].nunique()}개, 행 순서상 사이클 구간 "
             f"{(df['cycle'] != df['cycle'].shift()).sum()}개 (번호가 중간에 다시 시작됨)")

text = "\n".join(lines)
print(text)
REPORT_DIR.mkdir(exist_ok=True)
(REPORT_DIR / "01_data_check.txt").write_text(text, encoding="utf-8")
