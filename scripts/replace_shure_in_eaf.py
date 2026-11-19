# -*- coding: utf-8 -*-
"""ELAN の eaf の音声を Shure から GoPro に差し替えます。GoPro が無いセッションは Shure の行だけ外します (#831)。

Shure は時刻がずれる試行があるので，音の確認には GoPro，無ければ壁カメラを使います。壁カメラの音声は eaf に元からあります。
元のファイルは同じフォルダの annotation.eaf.before_no_shure に残します。ラベルには触れません。

実行例: python dev/cronos/scripts/replace_shure_in_eaf.py /mnt/c/cronos_data_edit/CRONOS_SESSION
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

DESCRIPTOR = re.compile(r"[ \t]*<MEDIA_DESCRIPTOR\b[^>]*?mic_shure[^>]*?/>[ \t]*\r?\n?", re.S)


def replace_one(path: Path) -> str:
    text = path.read_bytes().decode("utf-8")
    if "mic_shure" not in text:
        return "skip"
    gopro = next(iter(sorted(path.parent.glob("gopro_A*.wav"))), None)
    backup = path.with_name(path.name + ".before_no_shure")
    if not backup.exists():
        shutil.copy2(path, backup)
    if gopro is None:
        new = DESCRIPTOR.sub("", text)
        state = "removed"
    else:
        new = re.sub(r"mic_shure[^\"/\\]*\.wav", gopro.name, text)
        state = gopro.name
    assert "mic_shure" not in new and new.count("<ANNOTATION>") == text.count("<ANNOTATION>")
    path.write_bytes(new.encode("utf-8"))
    return state


if __name__ == "__main__":
    for eaf in sorted(Path(sys.argv[1]).glob("S*/PHASE*/annotation.eaf")):
        print(eaf.parent.parent.name, eaf.parent.name, replace_one(eaf))
