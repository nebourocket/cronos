"""実験 1〜8 の特徴量を取る区間 (窓) の定義を 1 か所にまとめる。

t0 は FOOD_SEARCH_INITIATION (犬が餌を探し始める合図) の開始、放す時刻は
cronos#7 の定義 (t0 + t1) / 2 (release_time.py と同じ。1 試行に複数あれば最も早いもの)。
時刻はすべて Phase 開始からの秒。窓は半開区間 [start, end)。

- 1-1: [0, 放す時刻)        開始から放すまで
- 1-2: [0, 放す時刻 + 15)   開始から放した後 15 秒まで
- 1-3: [t0, t0 + 15)        犬が餌を探し始めてから 15 秒
"""
import math

from release_time import RELEASE_LABEL

WINDOW_NAMES = ("1-1", "1-2", "1-3")
AFTER_SEC = 15.0  # 放した後 (1-2)・探し始めた後 (1-3) の長さ [秒]


def window_bounds(onset_start, release_mid, name):
    """窓名から (start, end) [秒] を返す。名前が不正なら ValueError。"""
    if name == "1-1":
        return 0.0, release_mid
    if name == "1-2":
        return 0.0, release_mid + AFTER_SEC
    if name == "1-3":
        return onset_start, onset_start + AFTER_SEC
    raise ValueError(f"Unknown window: {name!r}; choose from {WINDOW_NAMES}")


def onset_and_release(events):
    """(tier, label, start, end) の一覧から (t0, 放す時刻) を返す。最も早い FSI を使う。"""
    rows = [event for event in events if event[1] == RELEASE_LABEL]
    if not rows:
        raise ValueError(f"{RELEASE_LABEL} is missing")
    first = min(rows, key=lambda event: event[2])
    onset_start = first[2]
    if not math.isfinite(onset_start) or onset_start <= 0:
        raise ValueError(f"{RELEASE_LABEL} must be positive and finite")
    return onset_start, (first[2] + first[3]) / 2


def clip_to_window(start, end, window_start, window_end):
    """区間を [window_start, window_end) に切る。窓と重ならなければ None。

    正の長さの区間は正の重なりがあるときだけ残し、点イベント (start == end) は
    窓の左端を含み右端を含まない。
    """
    if start >= window_end:
        return None
    if start == end:
        if start < window_start:
            return None
    elif end <= window_start:
        return None
    return max(start, window_start), min(end, window_end)
