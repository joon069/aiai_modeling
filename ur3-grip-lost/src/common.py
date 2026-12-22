"""
모든 스크립트가 같이 쓰는 설정 모음.

여기에 경로, 특성(입력 열) 목록, 전처리 Pipeline, 그래프 스타일을 한 군데 모아 두는 이유는
스크립트마다 따로 적으면 한 곳만 고치고 다른 곳을 깜빡하는 실수가 생기기 때문이다.

주의: 이 파일에는 test.csv 를 읽는 함수가 없다.
test.csv 는 06_final_test.py 한 곳에서만 읽는다. (CLAUDE.md 규칙)
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── 경로 ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "dataset_02052023.xlsx"
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
SCOREBOARD_PATH = ROOT / "scoreboard.csv"

RANDOM_STATE = 42  # 실행할 때마다 같은 결과가 나오게 고정

# ── 정답 열과 입력 열 ────────────────────────────────────────────────
TARGET = "grip_lost"  # 1 = 그리퍼가 물건을 놓침, 0 = 정상

# 관절 6개(J0~J5)의 전류·온도·속도 + 그리퍼(툴) 전류 = 19개
# 원본 데이터에서 J0 온도 열 이름이 'Temperature_T0' 로 오타가 나 있지만 원본 이름을 그대로 쓴다.
CURRENT_COLS = [f"Current_J{i}" for i in range(6)]
TEMP_COLS = ["Temperature_T0"] + [f"Temperature_J{i}" for i in range(1, 6)]
SPEED_COLS = [f"Speed_J{i}" for i in range(6)]
TOOL_COLS = ["Tool_current"]
FEATURES = CURRENT_COLS + TEMP_COLS + SPEED_COLS + TOOL_COLS

# 입력으로 쓰지 않는 열과 그 이유 (데이터 카드에도 같은 내용을 적는다)
EXCLUDED = {
    "Num": "행 번호(ID) — 순서만 알려 주고 로봇 상태와 무관",
    "Timestamp": "기록 시각 — 시간 자체를 외우면 미래 데이터에 못 씀",
    "cycle": "작업 사이클 번호 — 중간에 번호가 다시 시작돼 ID로도 불완전",
    "cycle_id": "분할용으로 새로 만든 사이클 번호 — ID라서 입력 금지",
    "Robot_ProtectiveStop": "보호 정지 여부 — 같은 순간에 기록되는 '또 다른 정답'이라 입력하면 누수 위험",
}


def load_split(name: str) -> pd.DataFrame:
    """train / valid 만 읽는다. test 는 여기서 못 읽게 막아 둔다."""
    if name not in ("train", "valid"):
        raise ValueError("test.csv 는 06_final_test.py 에서만 읽는다 (CLAUDE.md 규칙)")
    return pd.read_csv(DATA_DIR / f"{name}.csv")


HORIZON = 3  # 예측 시간 N(초). 준영이 3초로 확정 (Train 탐색 결과를 보고 정함)
Y = "y_next3s"  # 예측 정답 열 이름


def make_target(df: pd.DataFrame, n: int = HORIZON) -> pd.DataFrame:
    """
    예측 정답 만들기.
    - 지금 '정상'(grip_lost=0)인 행에서, 같은 사이클 안의 다음 n초(n행) 사이에
      놓침이 '시작'되면 1, 아니면 0.
    - 이미 놓친 상태인 행은 미리 알릴 게 없으므로 뺀다.
    행 순서 = 시간 순서라는 전제(02_split.py 가 Num 순으로 저장)에서만 맞다.
    """
    df = df.reset_index(drop=True)
    g = df[TARGET].to_numpy()
    cid = df["cycle_id"].to_numpy()
    onset = (g == 1) & (np.r_[0, g[:-1]] == 0)
    y = np.zeros(len(df), dtype=int)
    for k in range(1, n + 1):
        later_onset = np.r_[onset[k:], np.zeros(k, bool)]
        same_cycle = np.r_[cid[k:] == cid[:-k], np.zeros(k, bool)]
        y |= later_onset & same_cycle
    out = df.assign(**{Y: y})
    return out[out[TARGET] == 0].reset_index(drop=True)


MIN_PRECISION = 1 / 6  # 헛경보 5건까지 감당 → 정밀도 ≥ 1/(1+5) ≈ 16.7%
FEATURES_NO_TEMP = [c for c in FEATURES if c not in TEMP_COLS]  # 온도 6개를 뺀 13개


def add_human_rule(df: pd.DataFrame, thr: float = 0.15, past: int = 3) -> pd.DataFrame:
    """
    준영이 정한 사람 규칙 기준선.
    '지금 그리퍼 전류 ≥ 0.15 A 이고, 바로 앞 3행(3초) 동안은 모두 0.15 A 미만이면 경보'.
    관제 프로그램은 실시간으로 값을 쌓으므로, 놓친 상태인 행을 빼기 '전에' 시간 순서 그대로 계산한다.
    값이 비어 있으면 0.15 A 미만으로 본다(경보를 울리지 않는 쪽).
    """
    tool = df["Tool_current"].fillna(0)
    now_high = tool >= thr
    past_high = (tool.shift(1).rolling(past, min_periods=1).max() >= thr).fillna(False)
    return df.assign(rule_alarm=(now_high & ~past_high).astype(int))


def recall_at_min_precision(y_true, score, min_precision: float = MIN_PRECISION):
    """
    1순위 지표: 정밀도가 min_precision 이상이 되는 임계값 중에서 재현율이 가장 높은 값.
    조건을 만족하는 임계값이 없으면 재현율 0 (조건 미달).
    돌려주는 값: 재현율, 그때 정밀도, 임계값
    """
    from sklearn.metrics import precision_recall_curve
    y_true = np.asarray(y_true)
    if y_true.sum() == 0 or np.all(score == score[0]):
        return 0.0, float("nan"), float("nan")
    prec, rec, thr = precision_recall_curve(y_true, score)
    prec, rec = prec[:-1], rec[:-1]  # 마지막 점은 '경보 0개' 상태라 뺀다
    ok = prec >= min_precision
    if not ok.any():
        return 0.0, float("nan"), float("nan")
    best = np.lexsort((prec[ok], rec[ok]))[-1]  # 재현율 최대, 같으면 정밀도 높은 쪽
    return float(rec[ok][best]), float(prec[ok][best]), float(thr[ok][best])


def xy(df: pd.DataFrame, features=None):
    """make_target 을 거친 데이터프레임을 입력(X)과 예측 정답(y)으로 나눈다."""
    features = features or FEATURES
    return df[features], df[Y].astype(int)


def make_preprocess(scale: bool = True) -> list:
    """
    전처리 단계 목록.
    - 결측은 중앙값으로 채운다: 평균보다 튀는 값(이상치)에 덜 흔들리기 때문.
    - scale=True 면 표준화까지 한다: 로지스틱 회귀·kNN 은 열마다 단위가 다르면
      큰 숫자 열에 끌려가기 때문. 트리 모델은 크기 비교만 하므로 표준화가 필요 없다.
    이 단계들은 반드시 Pipeline 안에 넣어서 fit 해야 기준값(중앙값·평균·표준편차)이
    Train 에서만 계산된다.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_pipeline(model, scale: bool = True) -> Pipeline:
    return Pipeline(make_preprocess(scale) + [("model", model)])


# ── 그래프 스타일 ────────────────────────────────────────────────────
# 색: 정상 = 파랑, 파지 상실 = 주황 (색약 검사를 통과한 기본 팔레트 1·2번)
C_NORMAL = "#257de0"
C_LOST = "#f47230"
C_TEXT = "#191919"
C_TEXT2 = "#666666"
C_GRID = "#e6e6e6"


def setup_plot():
    """한글 글꼴과 공통 스타일. 윈도우(맑은 고딕)·맥·리눅스 어디서든 한글이 깨지지 않게 후보를 여러 개 둔다."""
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 없는 글꼴 경고 숨김
    matplotlib.use("Agg")
    plt.rcParams.update({
        "font.family": ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": C_GRID,
        "axes.labelcolor": C_TEXT2,
        "axes.titlecolor": C_TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": C_TEXT2,
        "ytick.color": C_TEXT2,
        "grid.color": C_GRID,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })
