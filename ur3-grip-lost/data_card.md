# 데이터 카드 — UR3 CobotOps (파지 상실 분류)

## 출처
- 이름: UR3 CobotOps, UCI Machine Learning Repository (dataset id 963), 2024년 기증
- 원본 파일: `data/raw/dataset_02052023.xlsx` (1.7 MB)
- 라이선스: CC BY 4.0 (출처 표기하면 자유롭게 사용 가능)
- 내용: Universal Robots UR3 협동로봇이 OnRobot RG6 그리퍼로 물건을 A 지점에서 B 지점으로 옮기는 작업(pick-and-place)을 반복하며 남긴 기록
- 실험 조건(논문 기준): 무게 1·2·3 kg, 속도 최대의 60·80·100%, 그립 힘 80·100·120 N을 바꿔 가며 반복. **이 세 조건은 데이터 열에 없다.**
- 수집: 로봇 컨트롤러에서 MODBUS·RTDE로 받음. 논문은 RTDE 125 Hz라고 하지만 이 파일의 행 간격은 약 1초다.
- 정답: `grip_lost`, `Robot_ProtectiveStop` 모두 로봇이 스스로 기록한 상태 플래그(초마다 참/거짓)
- 인용(데이터): Tyrovolas, M., Stylios, C., Aliev, K., Antonelli, D. (2024). UR3 CobotOps [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J891
- 인용(소개 논문): Tyrovolas, M. 외 (2024). Leveraging Information Flow-Based Fuzzy Cognitive Maps for Interpretable Fault Diagnosis in Industrial Robotics.

## 기록 시간대
- 2022-10-26 하루 동안 두 번 나눠 기록됐다. 사이에 약 5시간 13분 기록이 끊긴다.
- 1구간: 1~2,869행(약 49분). J3 온도가 32°C에서 40.7°C로 올라가는 '데워지는 중' 구간. 파지 상실 130행(4.5%).
- 2구간: 2,870~7,409행(약 77분). 온도가 43°C 근처로 거의 고정. Train에 들어간 앞부분 1,325행 중 파지 상실 14행(1.06%).
  (2구간 나머지는 Valid·Test라서, 판단 근거로 쓰는 숫자는 Train 부분만 센다.)
- Train 1구간을 J3 온도로 나눠 보면 파지 상실 비율은 31~34°C 9.8%, 34~36°C 6.2%, 36~38°C 3.4%, 38~41°C 3.1%로, **차가울수록 높다.**
- Train에는 1구간 전체와 2구간 앞부분이 들어가고, Valid·Test는 전부 2구간이다.
- 속도 단위는 논문 표에 °/s로 적혀 있지만 본문은 rad/s라고 해서 엇갈린다. 값 범위(약 −1.6 ~ 2.7)로 보면 rad/s에 가깝다.

## 크기와 정답 비율
- 원본 7,409행 × 24열
- 정답 `grip_lost`(파지 상실) = 1: 243행, 3.28% → 정답이 아주 드문 불균형 데이터라 정확도만 보면 안 된다
  (전부 '정상'이라고 찍어도 정확도 96.7%가 나오기 때문)

## 입력 열 19개
| 묶음 | 열 | 단위 |
|---|---|---|
| 관절 전류 6개 | Current_J0 ~ Current_J5 | A |
| 관절 온도 6개 | Temperature_T0(원본 오타, J0), Temperature_J1 ~ J5 | °C |
| 관절 속도 6개 | Speed_J0 ~ Speed_J5 | rad/s |
| 그리퍼 전류 1개 | Tool_current | A |

## 입력에서 뺀 열과 이유
- `Num`, `Timestamp`: 행 번호·시각. 로봇 상태가 아니라 '언제'를 알려 주는 값이라 외우면 미래 데이터에 못 쓴다.
- `cycle`: 작업 사이클 번호. 분할에만 쓰고 입력에는 안 넣는다.
- `Robot_ProtectiveStop`: 보호 정지 여부. 같은 순간에 기록되는 또 다른 결과값이라 입력하면 누수 위험이 있다.

## 정리 과정에서 발견한 것
1. **사이클 번호가 중간에 다시 시작된다.** 고유한 번호는 240개인데 행 순서를 따라가면 사이클 구간이 249개다
   (6,034번째 행에서 233 → 224로 되돌아감). 그래서 행 순서대로 사이클이 바뀔 때마다 +1 하는 `cycle_id`를 새로 만들었다.
2. **센서 19개가 전부 빈 행 46개**는 정보가 없어서 지웠다. 이 규칙은 평균 같은 통계값을 쓰지 않으므로 누수가 아니다.
   일부 열만 빈 행 8개는 Pipeline 안에서 Train 중앙값으로 채운다.
3. `Timestamp` 중 863개는 앞뒤에 따옴표가 붙어 있어 시각으로 바로 안 읽힌다. 입력에 안 쓰므로 그대로 둔다.

## 분할 (src/02_split.py)
시간 순으로 사이클 단위 60 / 20 / 20.

| 구간 | 사이클 | 행 | 파지 상실 행 | 비율 | 파지 상실이 있던 사이클 |
|---|---|---|---|---|---|
| Train | 149 | 4,186 | 144 | 3.44% | 25 |
| Valid | 50 | 1,496 | 70 | 4.68% | 17 |
| Test | 50 | 1,681 | 29 | 1.73% | 9 |

무작위로 섞지 않은 이유: 1초 간격 행은 앞뒤가 거의 같고, 파지 상실은 한 번 나면 최대 19행 연속으로 이어진다.
섞어서 나누면 같은 사건이 Train과 Valid 양쪽에 들어가 점수가 부풀려진다.
Test의 파지 상실이 29행(사이클 9개)뿐이라 Test 점수는 많이 흔들릴 수 있다. 보고서에 이 한계를 적어야 한다.

## 탐색 그래프 (Train만 사용, src/03_eda.py)
- `figures/eda1_temperature_timeline.png`: Train 1구간에서 J3 온도는 32°C에서 40.7°C로 오르고, 약 5시간 기록 공백 뒤 2구간은 43°C 근처다.
  Train의 파지 상실 144행 중 130행이 1구간에서 났다. (처음 그린 그래프는 공백을 이어 그려 연속처럼 보였기 때문에 점선 표시를 추가해 고쳤다.)
- `figures/eda2_feature_boxplots.png`: 정상 대비 차이가 큰 열은 온도(−0.8 SD), Current_J2·J1(+0.4 SD), Speed_J4(−0.3 SD).
  전체 열의 차이는 `reports/03_feature_diff_train.csv`.

## 준영이 검사할 것 (2차시 학생 확인 항목)
- [x] 결측 채우기·표준화가 Pipeline 안에 있어 Train에서만 기준값을 구하는지 (`src/common.py`의 `make_pipeline`)
      → 통과. SimpleImputer·StandardScaler가 모델과 한 Pipeline으로 묶여 있고, 04·05·05b·06 스크립트 모두 Train으로만 fit한다.
- [x] 정답을 미리 알려 주는 열이 입력에 없는지 (위 '뺀 열' 목록과 FEATURES 비교)
      → 통과. FEATURES 19개에 Num, Timestamp, cycle, cycle_id, Robot_ProtectiveStop, grip_lost가 하나도 없다.
- [x] **온도 열 문제**: Train에서는 온도가 32→43°C로 변하지만 Valid는 전부 43.0~43.2°C다.
      온도가 '파지 상실의 원인'인지 '로봇이 아직 덜 데워진 이른 시간'을 대신 알려 주는 값인지 판단하고, 넣을지 뺄지 정한다.
      → 준영 판단: 넣은/뺀 버전을 Valid로 비교(랜덤포레스트 0.242 대 0.561)하고, '이른 시간대'를 대신 알려 줄 수 있어 최종 모델에서 뺐다.
- [x] test.csv를 읽는 코드가 06_final_test.py 한 곳뿐인지
      → 통과. `pd.read_csv`로 test.csv를 읽는 곳은 `src/06_final_test.py` 48행뿐이다. `common.py`의 test 관련 코드는 읽기를 막는 코드다.

(12/22) 온도 열 외 3개는 준영의 요청으로 Claude가 GitHub에 올라간 코드로 확인했고, 준영이 결과를 함께 봤다.
