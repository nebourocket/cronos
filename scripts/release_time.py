# -*- coding: utf-8 -*-
"""犬を放した時刻 (リリース時刻) の定義を 1 か所にまとめます (cronos#7)。

放した合図の FOOD_SEARCH_INITIATION は区間が短い (中央値 0.31 秒，最大 1.64 秒) ので，始まり (t0) ではなく
区間の中点 (t0 + t1) / 2 を放した時刻とします。1 試行に複数あれば，いちばん早いものを使います。
ml_select.py は従来どおり t0 を使い，この定義は annot_from_sensor.py と ml_quadrant.py だけが使います。
"""
from __future__ import annotations

import pandas as pd

RELEASE_LABEL = "FOOD_SEARCH_INITIATION"


def release_times(ev: pd.DataFrame) -> pd.Series:
    """events.csv の表から，(session, phase) ごとの放した時刻 [秒] (区間の中点) を返します。"""
    r = ev[ev.label == RELEASE_LABEL].sort_values("t0").groupby(["session", "phase"]).first()
    return (r.t0 + r.t1) / 2
