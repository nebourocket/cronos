"""K-Means の状態の列から「A が起きた後に B が起きる」という決まりを探します (2026-10-22 ユーザー依頼)。

feature_extractor_interaction.py の [8] は、モダリティごとに動画の 1 フレーム (試行のカメラの fps) へ
K-Means の状態の番号 (0〜9, -1 = 不明) を付け、``interaction_frames/*.parquet`` の ``km_<モダリティ>``
列に残します。このスクリプトはその列を読み、次の 2 種類の決まりを探します。

1. 同じモダリティの中の並び (transitions)
   状態の列を「続いた状態」の並びに縮めます (例: 0 0 0 3 3 3 3 7 7 7 → 0 → 3 → 7)。
   0.3 秒 (min_run_sec) より短い滞在は 1 フレームの揺れとみなして並びに入れません。
   「A の次に B が来た回数」を、B が A と無関係に来るときの期待値と比べます。
   期待値は「A 以外から B へ入った割合」(B への入りやすさ) で、次の状態が直前の状態と無関係なら
   P(B | A) はこの値になります。lift = 実際の P(B | A) ÷ 期待値。二項検定で p を出します。

2. 違うモダリティのあいだの「きっかけ → 反応」(rules)
   モダリティ M1 の状態 A に入った時刻 (0.3 秒以上続いたもの) の後 W 秒以内に、モダリティ M2 の
   状態 B に入ったか (当たり) を数えます。偶然の当たりの割合は、M2 の状態の列を試行の中で
   ぐるりとずらした列 (10 秒以上ずらす。ずらしても状態の割合と続き方は変わらない) で同じ数を
   数えて求めます。lift = 実際の当たりの割合 ÷ ずらした列の当たりの割合。z 得点から p を出し、
   BH 法で q にします。q < 0.05・lift ≥ 1.5・当たり min_hits 回以上を「一緒に起きやすい組」(is_cooccur) とします。さらに、B が A の前 W 秒だけにあった回数と後 W 秒だけにあった回数を比べ
   (二項検定, 向き。前後どちらの窓も試行の中に収まるきっかけだけで数える)、後の方が多いものだけを「A の後に B」の決まり (is_rule) とします。ずらした列との
   比較だけだと、同じ時間帯に一緒に起きるだけの組 (例: デモ中に両方が起きる) も残るためです。
   調べる組は「人と犬のやり取り」になるものだけです
   (参加者の側 ⇄ 犬の側, 部屋の音 ⇄ 犬・参加者)。

   実験の手順 (参加者が座る → ブリーダーが犬を放す) そのものも「参加者が止まる → 犬が動く」の
   決まりとして見つかります。手順によらないやり取りを見るため、参加者が座った後 (着席区間) だけでも
   同じことをします (scope = seated)。

3. 成功と失敗の違い
   全体 (試行 2・3) で決まり (is_rule) になった組について、試行ごとの強さ
   (当たりの割合 − その試行のずらした列の当たりの割合。A が 3 回以上の試行だけ) を求め、
   成功と失敗を Mann-Whitney U で比べます (BH 法はこの決まりの中だけ)。
   2 者を含む並び (dyad・dyad_pose) は 1 試行あたりの遷移が少ないので、成功の試行をまとめた P(B | A) と
   失敗の試行をまとめた P(B | A) の差を、試行の成否のラベルを入れ替えた差 (n_perm 回) と比べます
   (BH 法は 2 者の並びの全候補をまとめて 1 つの族。同じセッションの試行 2・3 は同じ犬と参加者なので、
   試行を独立とみなす分だけ p は小さめに出ます)。
   注意: 並びの lift の帰無仮説は「次の状態は今の状態と無関係」です。体の動きは連続的に変わるので、
   中心が近い状態どうしの行き来はどのモダリティでも多くなり、lift ≥ 1.5 でも「決まった順番」とは言えません。強さは「1 回のきっかけあたり」で
   偶然の分を引いてあるので、試行の長さに比例しません。念のため試行の長さとの順位相関も出します
   (試行の長さそのものは検定しません)。

仮説 (H8〜H10)
---------------
H8  人と犬 2 者の 3D 姿勢 (dyad_pose) の状態の並びには、偶然より起きやすい決まった順番がある
    (例: 犬が参加者に近づく → 犬が止まって参加者を見る → 犬が離れる)。
H9  着席区間でも、参加者の声 (par_voice) や姿勢の変化の後に、犬の姿勢・動きの状態が変わる
    (人から犬への働きかけ)。逆に犬の動きの後に参加者が声を出す (犬から人)。
H10 成功試行では、人のきっかけの後に犬が人の方へ向かう決まりが弱い (犬が人に頼らず自分で回る)。

入力: data/output/interaction_frames/*.parquet (km_* 列), data/output/interaction.xlsx (features・QC)
出力: data/output/state_rules.xlsx
      transitions : 同じモダリティの中の並び (scope × モダリティ × A → B)
      rules       : 違うモダリティのあいだのきっかけ → 反応 (scope × M1:A → M2:B)
      group       : 決まりの強さの成功と失敗の比較 (試行 2・3)
      trans_group : 人と犬の組・2 者の 3D 姿勢の並び (A → B) の P(B | A) の成功と失敗の比較 (試行 2・3。
                    試行の成否のラベルを入れ替える並べ替え検定)
      lag         : 時間のずれごとの当たりの割合 (実際とずらした列。kind = cooccur: 犬を含む組で一緒に起きやすい上位,
                    rule: 向きもある決まり)
      states      : 状態の中心 (interaction.xlsx の kmeans シートの写し。名前を付けるため)

試行 1 で失敗したセッションだけ (--p1fail, 2026-10-28 #756)
---------------------------------------------------------
研究の方向の修正 (試行 1 で成功した犬は分析しない) に合わせ、試行 1 が失敗のセッション (interaction.xlsx の
features の PHASE1 の result = 0) の試行だけで、上の 1〜3 をすべてやり直します。決まりの選び方も
このセッションの試行 2・3 だけで決め直します。出力は state_rules_p1fail.xlsx (全セッションの state_rules.xlsx は残す)。

実行例 (ホストの conda gpu):
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/state_sequence_rules.py
    # 試行 1 で失敗したセッションだけ
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/state_sequence_rules.py --p1fail
    # 窓の長さの感度分析
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/state_sequence_rules.py --window-sec 1 --output dev/cronos/data/output/state_rules_w1.xlsx
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/state_sequence_rules.py --window-sec 5 --output dev/cronos/data/output/state_rules_w5.xlsx
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from feature_extractor_interaction import series_hz
from statsmodels.stats.multitest import multipletests

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"
TS_DIR = OUTPUT_DIR / "interaction_frames"

# どちらの側のモダリティか。違う側の組だけを「やり取り」として調べます。
# dyad と dyad_pose は 2 者の両方を含むので、きっかけ → 反応の組には入れず、並び (transitions) だけ見ます。
SIDE = {
    "dog_imu": "dog", "dog_pose": "dog", "dog_hr": "dog",
    "par_pose": "par", "par_physio": "par", "par_voice": "par",
    "room_audio": "room",
    "dyad": "both", "dyad_pose": "both",
}
PAIR_SIDES = {("par", "dog"), ("dog", "par"), ("room", "dog"), ("dog", "room"), ("room", "par"), ("par", "room")}


@dataclass
class Config:
    min_run_sec: float = 0.3  # 状態に「入った」とみなす最短の滞在 [秒] (1 フレームの揺れを除く)
    window_sec: float = 3.0  # きっかけの後、反応を待つ長さ [秒]
    n_shift: int = 200  # ずらした列の数 (偶然の当たりの割合を求める)
    min_shift_sec: float = 10.0  # ずらす量の下限 [秒] (近い時刻どうしの関係を残さないため)
    min_events_trial: int = 3  # 試行ごとの強さを出すのに要る、きっかけの最少の回数
    min_events_pooled: int = 30  # 全体で調べるのに要る、きっかけの最少の回数
    rule_q: float = 0.05  # 成功と失敗を比べる決まりの選び方 (全体の q)
    rule_lift: float = 1.5  # 同じく lift の下限
    min_hits: int = 15  # 一緒に起きやすいとみなす当たりの最少の回数 (1 回だけの当たりでもずらした列の分散が 0 に近いと q が小さく出るため)
    lag_max_sec: float = 6.0  # lag シートの時間のずれの範囲 [秒]
    lag_bin_sec: float = 0.5  # lag シートの箱の幅 [秒]
    n_lag_rules: int = 12  # lag シートに載せる決まりの数 (scope ごと)
    n_perm: int = 2000  # 並べ替え検定の回数
    seed: int = 0


def runs(lab: np.ndarray) -> list[tuple[int, int, int]]:
    """状態の列を (状態, 開始, 終了) の区間に分けます。-1 (不明) の区間も含みます。"""
    if len(lab) == 0:
        return []
    cut = np.flatnonzero(np.diff(lab) != 0) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(lab)]
    return [(int(lab[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def onsets(lab: np.ndarray, k: int, min_run: int) -> dict[int, np.ndarray]:
    """状態ごとの「入った」フレームの番号です。min_run フレーム以上続いた区間の先頭だけを数えます。"""
    out = {j: [] for j in range(k)}
    for v, s, e in runs(lab):
        # 先頭の区間は「入った」のではなく記録 (着席区間なら切り出し) の始まりなので数えません
        if v >= 0 and e - s >= min_run and s > 0:
            out[v].append(s)
    return {j: np.asarray(v, dtype=int) for j, v in out.items()}


def collapsed_sequence(lab: np.ndarray, min_run: int) -> list[list[int]]:
    """続いた状態の並びです。短い滞在は飛ばし、不明 (-1) が min_run フレーム以上続いたら並びを切ります。"""
    seqs, cur = [], []
    for v, s, e in runs(lab):
        if e - s < min_run:
            continue
        if v < 0:
            if len(cur) >= 2:
                seqs.append(cur)
            cur = []
            continue
        if not cur or cur[-1] != v:
            cur.append(v)
    if len(cur) >= 2:
        seqs.append(cur)
    return seqs


def transition_counts(seqs: list[list[int]], k: int) -> np.ndarray:
    c = np.zeros((k, k))
    for s in seqs:
        np.add.at(c, (np.asarray(s[:-1]), np.asarray(s[1:])), 1)
    return c


def transition_table(counts: np.ndarray) -> pd.DataFrame:
    """A → B の回数・P(B|A)・期待値・lift・二項検定の p です (自分への遷移は縮めたので無い)。"""
    k = len(counts)
    into = counts.sum(axis=0)
    total = into.sum()
    rows = []
    for a in range(k):
        out_a = counts[a].sum()
        for b in range(k):
            if a == b or out_a == 0:
                continue
            exp = into[b] / max(total - into[a], 1)
            n = counts[a, b]
            p = stats.binomtest(int(n), int(out_a), min(max(exp, 1e-9), 1.0), alternative="greater").pvalue
            rows.append({"A": a, "B": b, "n_AB": int(n), "n_A": int(out_a), "p_B_given_A": n / out_a,
                         "p_expected": exp, "lift": (n / out_a) / exp if exp > 0 else np.nan, "p": p})
    return pd.DataFrame(rows)


def trans_group_test(trials: list["Trial"], m: str, k: int, cand: pd.DataFrame, cfg: Config,
                     rng: np.random.Generator) -> pd.DataFrame:
    """候補の A → B ごとに、成功と失敗の P(B | A) (試行をまとめた値) の差を並べ替え検定で比べます。"""
    counts = np.stack([transition_counts(collapsed_sequence(t.labels[m], t.min_run(cfg)), k) for t in trials])
    res = np.array([t.result == 1 for t in trials])
    perms = np.stack([rng.permutation(res) for _ in range(cfg.n_perm)])
    rows = []
    for r in cand.itertuples():
        ab, out_a = counts[:, r.A, r.B], counts[:, r.A, :].sum(axis=1)

        def diff(lab: np.ndarray) -> np.ndarray:
            ps = (lab * ab).sum(-1) / np.maximum((lab * out_a).sum(-1), 1)
            pf = (~lab * ab).sum(-1) / np.maximum((~lab * out_a).sum(-1), 1)
            return ps - pf

        obs = float(diff(res[None, :])[0])
        null = diff(perms)
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + cfg.n_perm)
        rows.append({"modality": m, "A": r.A, "B": r.B, "lift": r.lift,
                     "p_success": (ab[res]).sum() / max(out_a[res].sum(), 1),
                     "p_failure": (ab[~res]).sum() / max(out_a[~res].sum(), 1),
                     "n_A_success": int(out_a[res].sum()), "n_A_failure": int(out_a[~res].sum()),
                     "diff": obs, "p_perm": p})
    return pd.DataFrame(rows)


def shifted_hits(on_a: np.ndarray, on_b: np.ndarray, shifts: np.ndarray, n: int, w: int) -> np.ndarray:
    """B に入った時刻を s 箱だけ循環的に回した列での当たりの数です (s ごと)。

    実際の当たりと同じく A の後の窓は試行の終わりで切り、回した B は継ぎ目をまたいでも数えます
    (継ぎ目で窓を切ると偶然の当たりが少なく出て lift が大きくなるため。#815)。
    """
    mark = np.zeros(n, dtype=int)
    mark[on_b] = 1
    cum = np.r_[0, np.cumsum(np.r_[mark, mark])]
    start = (on_a[:, None] - shifts[None, :]) % n
    width = np.minimum(w, n - 1 - on_a)[:, None]
    return ((cum[start + width + 1] - cum[start + 1]) > 0).sum(axis=0)


def behind_indicator(on_b: np.ndarray, n: int, w: int) -> np.ndarray:
    """箱 t の前 [t - w, t) に状態 B に入ったかの 0/1 です (向きの検定用)。"""
    mark = np.zeros(n)
    mark[on_b] = 1
    c = np.r_[0, np.cumsum(mark)]
    t = np.arange(n)
    return (c[t] - c[np.maximum(t - w, 0)]) > 0


def ahead_indicator(on_b: np.ndarray, n: int, w: int) -> np.ndarray:
    """箱 t の後 (t, t + w] に状態 B に入ったかの 0/1 です。"""
    mark = np.zeros(n + w + 1)
    mark[on_b] = 1
    c = np.r_[0, np.cumsum(mark)]
    t = np.arange(n)
    return (c[t + w + 1] - c[t + 1]) > 0


@dataclass
class Trial:
    session: str
    phase: str
    result: float
    n: int
    labels: dict[str, np.ndarray]
    hz: float  # この試行のカメラの fps

    def min_run(self, cfg: Config) -> int:
        """最短の滞在をこの試行のフレーム数にします (10 fps で 3, 15 fps で 5, 30 fps で 9)。"""
        return int(np.ceil(cfg.min_run_sec * self.hz - 1e-9))


def load_trials(phases: set[str], seated: dict[tuple[str, str], float], scope: str,
                sessions: set[str] | None = None) -> list[Trial]:
    """km_* 列を読みます。scope = seated なら参加者が座った後だけを切り出します (座らない試行は除く)。
    sessions を渡したら、そのセッションの試行だけにします (--p1fail)。"""
    feats = pd.read_excel(OUTPUT_DIR / "interaction.xlsx", sheet_name="features", usecols=["session", "phase", "result"])
    result = {(r.session, r.phase): r.result for r in feats.itertuples()}
    out = []
    for path in sorted(TS_DIR.glob("*.parquet")):
        session, phase = path.stem.split("_")
        if phase not in phases or (session, phase) not in result:
            continue
        if sessions is not None and session not in sessions:
            continue
        ts = pd.read_parquet(path)
        hz = series_hz(ts)
        lab = {c[3:]: ts[c].to_numpy(int) for c in ts.columns if c.startswith("km_")}
        if scope == "seated":
            start = seated.get((session, phase), np.nan)
            if not np.isfinite(start):
                continue
            i0 = int(round(start * hz))
            lab = {m: v[i0:] for m, v in lab.items()}
        n = len(next(iter(lab.values()))) if lab else 0
        out.append(Trial(session, phase, result[(session, phase)], n, lab, hz))
    return out


def rule_scan(trials: list[Trial], m1: str, m2: str, k: int, cfg: Config, rng: np.random.Generator):
    """M1 の各状態 → M2 の各状態の当たりを、実際とずらした列で数えます。

    返り値: obs[a, b], surr[a, b, s] (全試行の合計), n_a[a], 試行ごとの (当たり, 期待, 回数) の配列,
            fwd[a, b] / bwd[a, b] (B が A の後 W 秒だけにあった回数 / 前 W 秒だけにあった回数)
    """
    obs = np.zeros((k, k))
    surr = np.zeros((k, k, cfg.n_shift))
    n_a = np.zeros(k)
    per_trial = np.full((len(trials), k, k, 3), np.nan)
    fwd, bwd = np.zeros((k, k)), np.zeros((k, k))
    for ti, tr in enumerate(trials):
        if m1 not in tr.labels or m2 not in tr.labels:
            continue
        n = tr.n
        w = int(round(cfg.window_sec * tr.hz))
        lo = int(cfg.min_shift_sec * tr.hz)
        if n <= 2 * lo + 1:
            continue
        shifts = rng.integers(lo, n - lo, size=cfg.n_shift)
        on_a = onsets(tr.labels[m1], k, tr.min_run(cfg))
        on_b = onsets(tr.labels[m2], k, tr.min_run(cfg))
        for b in range(k):
            ahead = ahead_indicator(on_b[b], n, w)
            behind = behind_indicator(on_b[b], n, w)
            for a in range(k):
                ia = on_a[a]
                if len(ia) == 0:
                    continue
                hit = ahead[ia].sum()
                sh = shifted_hits(ia, on_b[b], shifts, n, w)
                obs[a, b] += hit
                surr[a, b] += sh
                per_trial[ti, a, b] = (hit, sh.mean(), len(ia))
                # 向き: 前後どちらの窓も試行の中に収まるきっかけだけで数えます (端では片方の窓が短くなり偏るため)
                inner = ia[(ia >= w) & (ia < n - w)]
                fwd[a, b] += np.sum(ahead[inner] & ~behind[inner])
                bwd[a, b] += np.sum(~ahead[inner] & behind[inner])
        for a in range(k):
            n_a[a] += len(on_a[a])
    return obs, surr, n_a, per_trial, fwd, bwd


def lag_profile(trials: list[Trial], m1: str, a: int, m2: str, b: int, k: int, cfg: Config,
                rng: np.random.Generator) -> pd.DataFrame:
    """A に入った時刻を 0 として、B に入った時刻のずれの分布 (1 回のきっかけあたり) です。"""
    edges = np.arange(-cfg.lag_max_sec, cfg.lag_max_sec + 1e-9, cfg.lag_bin_sec)
    obs = np.zeros(len(edges) - 1)
    sur = np.zeros(len(edges) - 1)
    n_events = 0
    for tr in trials:
        if m1 not in tr.labels or m2 not in tr.labels:
            continue
        n = tr.n
        lo = int(cfg.min_shift_sec * tr.hz)
        if n <= 2 * lo + 1:
            continue
        ia = onsets(tr.labels[m1], k, tr.min_run(cfg))[a]
        ib = onsets(tr.labels[m2], k, tr.min_run(cfg))[b]
        if len(ia) == 0 or len(ib) == 0:
            continue
        n_events += len(ia)
        d = (ib[None, :] - ia[:, None]).ravel() / tr.hz
        obs += np.histogram(d, edges)[0]
        for s in rng.integers(lo, n - lo, size=50):
            d = (((ib + s) % n)[None, :] - ia[:, None]).ravel() / tr.hz
            sur += np.histogram(d, edges)[0] / 50
    centers = (edges[:-1] + edges[1:]) / 2
    scale = max(n_events, 1)
    return pd.DataFrame({"lag_sec": centers, "rate_observed": obs / scale, "rate_shifted": sur / scale,
                         "n_events": n_events})


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return np.nan
    return float((np.sign(x[:, None] - y[None, :])).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=None,
                        help="既定: state_rules.xlsx (--p1fail なら state_rules_p1fail.xlsx)")
    parser.add_argument("--p1fail", action="store_true", help="試行 1 で失敗したセッションだけで調べる")
    parser.add_argument("--window-sec", type=float, default=Config.window_sec,
                        help="きっかけの後、反応を待つ長さ [秒] (感度分析で 1・5 秒も見る)")
    args = parser.parse_args()
    args.output = args.output or OUTPUT_DIR / ("state_rules_p1fail.xlsx" if args.p1fail else "state_rules.xlsx")
    cfg = Config(window_sec=args.window_sec)
    rng = np.random.default_rng(cfg.seed)

    km = pd.read_excel(OUTPUT_DIR / "interaction.xlsx", sheet_name="kmeans")
    ks = km.groupby("modality")["k"].first().to_dict()
    qc = pd.read_excel(OUTPUT_DIR / "interaction.xlsx", sheet_name="QC")
    seated = {(r.session, r.phase): r.seated_start_sec for r in qc.itertuples()}
    sessions = None
    if args.p1fail:
        f = pd.read_excel(OUTPUT_DIR / "interaction.xlsx", sheet_name="features", usecols=["session", "phase", "result"])
        sessions = set(f.loc[(f["phase"] == "PHASE1") & (f["result"] == 0), "session"])
        print(f"[p1fail] 試行 1 で失敗したセッション: {len(sessions)}")

    trans_rows, rule_rows, group_rows, lag_rows, tgroup_rows = [], [], [], [], []
    for scope in ("all", "seated"):
        for phase_key, phases in (("phase2_3", {"PHASE2", "PHASE3"}), ("phase1", {"PHASE1"})):
            trials = load_trials(phases, seated, scope, sessions)
            mods = [m for m in ks if all(m in t.labels for t in trials[:1])]
            print(f"[{scope} {phase_key}] {len(trials)} 試行")
            # 1. 同じモダリティの中の並び (成功・失敗・全体)
            for m in mods:
                k = int(ks[m])
                for grp, sel in (("all", lambda t: True), ("success", lambda t: t.result == 1),
                                 ("failure", lambda t: t.result == 0)):
                    seqs = [s for t in trials if sel(t) for s in collapsed_sequence(t.labels[m], t.min_run(cfg))]
                    tab = transition_table(transition_counts(seqs, k))
                    if tab.empty:
                        continue
                    tab.insert(0, "group", grp)
                    tab.insert(0, "modality", m)
                    tab.insert(0, "phase", phase_key)
                    tab.insert(0, "scope", scope)
                    trans_rows.append(tab)
                    # 2 者を含む並びは、成功と失敗の P(B | A) の差も調べます (試行 2・3 だけ)
                    if grp == "all" and phase_key == "phase2_3" and SIDE[m] == "both":
                        cand = tab[(tab["p"] < 0.05 / len(tab)) & (tab["lift"] >= cfg.rule_lift) & (tab["n_AB"] >= 20)]
                        tg = trans_group_test(trials, m, k, cand, cfg, rng)
                        if len(tg):
                            tg.insert(0, "scope", scope)
                            tgroup_rows.append(tg)
            # 2. 違う側のモダリティのあいだのきっかけ → 反応
            pairs = [(a, b) for a in mods for b in mods if (SIDE[a], SIDE[b]) in PAIR_SIDES]
            scope_rules = []
            for m1, m2 in pairs:
                k = int(min(ks[m1], ks[m2]))
                obs, surr, n_a, per_trial, fwd, bwd = rule_scan(trials, m1, m2, k, cfg, rng)
                for a in range(k):
                    for b in range(k):
                        if n_a[a] < cfg.min_events_pooled:
                            continue
                        mu, sd = surr[a, b].mean(), surr[a, b].std(ddof=1)
                        z = (obs[a, b] - mu) / sd if sd > 0 else np.nan
                        row = {"scope": scope, "phase": phase_key, "M1": m1, "A": a, "M2": m2, "B": b,
                               "n_A": int(n_a[a]), "hits": int(obs[a, b]), "hit_rate": obs[a, b] / n_a[a],
                               "hit_rate_shifted": mu / n_a[a], "lift": obs[a, b] / mu if mu > 0 else np.nan,
                               "z": z, "p": stats.norm.sf(z) if np.isfinite(z) else np.nan,
                               "n_after_only": int(fwd[a, b]), "n_before_only": int(bwd[a, b]),
                               "p_direction": (stats.binomtest(int(fwd[a, b]), int(fwd[a, b] + bwd[a, b]), 0.5,
                                                               alternative="greater").pvalue
                                               if fwd[a, b] + bwd[a, b] > 0 else np.nan)}
                        # 成功・失敗それぞれの全体の lift (決まりが両方で起きているか)
                        for grp, val in (("success", 1), ("failure", 0)):
                            idx = [i for i, t in enumerate(trials) if t.result == val]
                            pt = per_trial[idx, a, b]
                            ok = np.isfinite(pt[:, 0])
                            h, e = pt[ok, 0].sum(), pt[ok, 1].sum()
                            row[f"lift_{grp}"] = h / e if e > 0 else np.nan
                        # 試行ごとの強さ (成功と失敗の比較用。A が min_events_trial 回以上)
                        strength = (per_trial[:, a, b, 0] - per_trial[:, a, b, 1]) / per_trial[:, a, b, 2]
                        enough = per_trial[:, a, b, 2] >= cfg.min_events_trial
                        row["_strength"] = np.where(enough, strength, np.nan)
                        scope_rules.append(row)
            if not scope_rules:
                continue
            df = pd.DataFrame(scope_rules)
            ok = df["p"].notna()
            df["q"] = np.nan
            df.loc[ok, "q"] = multipletests(df.loc[ok, "p"], method="fdr_bh")[1]
            ok = df["p_direction"].notna()
            df["q_direction"] = np.nan
            df.loc[ok, "q_direction"] = multipletests(df.loc[ok, "p_direction"], method="fdr_bh")[1]
            # 一緒に起きやすい組 = 偶然より多く (q, lift)、当たりが min_hits 回以上
            # 「決まり」= そのうち B が A の前より後に多い (向き)
            df["is_cooccur"] = (df["q"] < cfg.rule_q) & (df["lift"] >= cfg.rule_lift) & (df["hits"] >= cfg.min_hits)
            df["is_rule"] = df["is_cooccur"] & (df["q_direction"] < cfg.rule_q)
            # 3. 成功と失敗の違い (試行 2・3 だけ)
            if phase_key == "phase2_3":
                res = np.array([t.result for t in trials])
                dur = np.array([t.n / t.hz for t in trials])
                cand = df[df["is_rule"]]
                grows = []
                for i, r in cand.iterrows():
                    s = r["_strength"]
                    x, y = s[(res == 1) & np.isfinite(s)], s[(res == 0) & np.isfinite(s)]
                    if len(x) < 5 or len(y) < 5:
                        continue
                    p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
                    fin = np.isfinite(s)
                    rho = stats.spearmanr(s[fin], dur[fin]).statistic
                    grows.append({"scope": scope, "M1": r["M1"], "A": r["A"], "M2": r["M2"], "B": r["B"],
                                  "lift": r["lift"], "q_pooled": r["q"], "n_success": len(x), "n_failure": len(y),
                                  "strength_success_median": np.median(x), "strength_failure_median": np.median(y),
                                  "strength_success_mean": x.mean(), "strength_failure_mean": y.mean(),
                                  "cliffs_delta": cliffs_delta(x, y), "p_MWU": p, "rho_duration": rho})
                if grows:
                    g = pd.DataFrame(grows)
                    g["q_MWU"] = multipletests(g["p_MWU"], method="fdr_bh")[1]
                    group_rows.append(g.sort_values("p_MWU"))
                # 時間のずれ: 犬を含む組で偶然より一緒に起きやすい上位 (kind = cooccur) と、向きもある決まり
                # (kind = rule) を描きます。前者は A の前にも後にも B が増えるか (同じ時間帯に起きるだけか) を見るためです
                dog = np.array(["dog" in (SIDE[a], SIDE[b]) for a, b in zip(df["M1"], df["M2"])])
                co = df[df["is_cooccur"] & dog]
                picks = [("cooccur", co.sort_values("lift", ascending=False).head(cfg.n_lag_rules)),
                         ("rule", df[df["is_rule"]].sort_values("lift", ascending=False).head(cfg.n_lag_rules))]
                for kind, top in picks:
                    for _, r in top.iterrows():
                        k = int(min(ks[r["M1"]], ks[r["M2"]]))
                        lp = lag_profile(trials, r["M1"], int(r["A"]), r["M2"], int(r["B"]), k, cfg, rng)
                        lp.insert(0, "rule", f'{r["M1"]}:{int(r["A"])}→{r["M2"]}:{int(r["B"])}')
                        lp.insert(0, "kind", kind)
                        lp.insert(0, "scope", scope)
                        lag_rows.append(lp)
            rule_rows.append(df.drop(columns="_strength"))
            print(f"  きっかけ → 反応: {len(df)} 組中 一緒に起きやすい組: "
                  f"{int(df['is_cooccur'].sum())}, そのうち向きもある決まり: "
                  f"{int(df['is_rule'].sum())}")

    trans = pd.concat(trans_rows, ignore_index=True)
    for (sc, ph, m, g), idx in trans.groupby(["scope", "phase", "modality", "group"]).groups.items():
        trans.loc[idx, "q"] = multipletests(trans.loc[idx, "p"], method="fdr_bh")[1]
    with pd.ExcelWriter(args.output) as xw:
        trans.to_excel(xw, sheet_name="transitions", index=False)
        pd.concat(rule_rows, ignore_index=True).sort_values(["scope", "phase", "p"]).to_excel(
            xw, sheet_name="rules", index=False)
        (pd.concat(group_rows, ignore_index=True) if group_rows else pd.DataFrame()).to_excel(
            xw, sheet_name="group", index=False)
        (pd.concat(lag_rows, ignore_index=True) if lag_rows else pd.DataFrame()).to_excel(
            xw, sheet_name="lag", index=False)
        tgroup = pd.concat(tgroup_rows, ignore_index=True) if tgroup_rows else pd.DataFrame()
        if len(tgroup):
            # BH は 2 者の並び (dyad・dyad_pose, 試行全体・着席区間) の全候補をまとめて 1 つの族にします
            tgroup["q_perm"] = multipletests(tgroup["p_perm"], method="fdr_bh")[1]
        tgroup.to_excel(xw, sheet_name="trans_group", index=False)
        km.to_excel(xw, sheet_name="states", index=False)
    print(f"[OK] {args.output}")


if __name__ == "__main__":
    main()
