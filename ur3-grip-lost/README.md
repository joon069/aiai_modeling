# UR3 협동로봇 파지 상실 3초 전 예측

**질문**: 관제 프로그램이 관절·그리퍼 센서 값(19개)만 보고, 놓침이 시작되기 3초 전에 미리 알 수 있을까?

- 데이터: UR3 CobotOps (UCI Machine Learning Repository, CC BY 4.0) — `data/raw/dataset_02052023.xlsx`
- 1순위 지표: 정밀도 ≥ 16.7% 조건에서의 재현율 (헛경보 5건까지 감당) / 보조 지표: PR-AUC
- 자세한 데이터 설명은 `data_card.md`, 프로젝트 규칙은 `CLAUDE.md`, AI 활용 기록은 `ai_log.md`

## 실행 방법

Python 3.13에서 확인했다.

```bash
pip install -r requirements.txt
cd src
python 01_check_data.py        # 1차시: 데이터 크기·열·정답 비율
python 02_split.py             # 2차시: 시간 순 사이클 단위 60/20/20 분할 → data/train.csv, valid.csv, test.csv
python 03_eda.py               # 2차시: 탐색 그래프 (Train만)
python 03b_before_onset.py     # 2차시: 놓침 시작 시점·그리퍼 전류 타이밍 (Train만)
python explain_cycle.py        # 설명용: 정상 사이클과 놓침 사이클 비교 (Train만)
python 04_models.py            # 3차시: 기준선 2개 + 모델 4개 × 온도 포함/미포함 → scoreboard.csv
python 04b_scoreboard_plot.py  # 3차시: 순위표 막대그래프
python 05_overfit_threshold_importance.py  # 4차시: 과적합·임계값·특성 중요도(깊이 제한 없는 모델)
python 05b_final_importance.py  # 4차시: 최종 모델(깊이 6) 특성 중요도
python 06_final_test.py 최종판정  # 5차시: Test 한 번 (결과 파일이 있으면 다시 안 돎)
```

실행하면 `reports/`에 숫자 기록이, `figures/`에 그림이, 맨 위에 `scoreboard.csv`가 생긴다.
`random_state=42`로 고정했으므로 같은 버전이면 같은 숫자가 나와야 한다.

## 폴더 구조

```
CLAUDE.md          프로젝트 규칙 (Claude Code가 매번 읽음)
ai_log.md          AI 요청·예상·결과·검증 기록
data_card.md       데이터 출처, 열 설명, 분할, 발견한 점
scoreboard.csv     Valid 순위표
data/raw/          원본 엑셀
data/              분할된 train/valid/test.csv (02_split.py 가 만듦)
src/common.py      경로·입력 열·정답 만들기·사람 규칙·전처리 Pipeline·지표 함수
figures/           그림
reports/           숫자 기록
```

## 지켜야 할 것

- `data/test.csv`는 '최종 판정' 때 `src/06_final_test.py` 한 곳에서만 읽는다 (아직 없음).
- 전처리(결측 채우기·표준화)는 Pipeline 안에서 Train 기준값으로만 한다.
