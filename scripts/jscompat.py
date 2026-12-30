"""JavaScript (Node.js 24 / V8) の数値と出力の挙動を Python で再現します。

旧 .mjs の出力と同じ値・同じ文字列を得るための部品です。
- V8 の Math.exp・Math.log1p・Math.sin・Math.cos は fdlibm の移植で、libm と最終桁が異なることがあるため同じ手順で計算します。
- Math.hypot は最大値で正規化した Kahan 加算 (V8 の実装) を使います。
- 数値の文字列化 (Number.prototype.toString)、JSON.stringify、console.table、console.log の書式を再現します。
"""

import json
import re
import math
import struct

_pack = struct.Struct("<d")
_words = struct.Struct("<II")


def _hi(x):
    """倍精度の上位 32 ビットを符号付き整数で返します。"""
    lo, hi = _words.unpack(_pack.pack(x))
    return hi - (1 << 32) if hi & 0x80000000 else hi


def _lo(x):
    return _words.unpack(_pack.pack(x))[0]


def _make(hi, lo):
    return _pack.unpack(_words.pack(lo & 0xFFFFFFFF, hi & 0xFFFFFFFF))[0]


def _set_hi(x, hi):
    return _make(hi, _lo(x))


def imul(a, b):
    """Math.imul と同じ 32 ビット符号付きの積です。"""
    r = (a * b) & 0xFFFFFFFF
    return r - (1 << 32) if r & 0x80000000 else r


# ---------- fdlibm exp ----------
_halF = (0.5, -0.5)
_o_threshold = 7.09782712893383973096e02
_u_threshold = -7.45133219101941108420e02
_ln2HI = (6.93147180369123816490e-01, -6.93147180369123816490e-01)
_ln2LO = (1.90821492927058770002e-10, -1.90821492927058770002e-10)
_invln2 = 1.44269504088896338700e00
_P1 = 1.66666666666666019037e-01
_P2 = -2.77777777770155933842e-03
_P3 = 6.61375632143793436117e-05
_P4 = -1.65339022054652515390e-06
_P5 = 4.13813679705723846039e-08
_E = 2.718281828459045
_twom1000 = 9.33263618503218878990e-302
_two1023 = 8.988465674311579539e307


def exp(x):
    """Math.exp (V8 の ieee754::exp) です。"""
    hi = 0.0
    lo = 0.0
    k = 0
    hx = _hi(x)
    xsb = (hx >> 31) & 1
    hx &= 0x7FFFFFFF
    if hx >= 0x40862E42:
        if hx >= 0x7FF00000:
            if ((hx & 0xFFFFF) | _lo(x)) != 0:
                return x + x
            return x if xsb == 0 else 0.0
        if x > _o_threshold:
            return math.inf
        if x < _u_threshold:
            return 0.0
    if hx > 0x3FD62E42:
        if hx < 0x3FF0A2B2:
            if x == 1.0:
                return _E
            hi = x - _ln2HI[xsb]
            lo = _ln2LO[xsb]
            k = 1 - xsb - xsb
        else:
            k = int(_invln2 * x + _halF[xsb])
            t = float(k)
            hi = x - t * _ln2HI[0]
            lo = t * _ln2LO[0]
        x = hi - lo
    elif hx < 0x3E300000:
        if 1e300 + x > 1.0:
            return 1.0 + x
    else:
        k = 0
    t = x * x
    if k >= -1021:
        twopk = _make(0x3FF00000 + (k << 20), 0)
    else:
        twopk = _make(0x3FF00000 + ((k + 1000) << 20), 0)
    c = x - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    if k >= -1021:
        if k == 1024:
            return y * 2.0 * _two1023
        return y * twopk
    return y * twopk * _twom1000


# ---------- fdlibm log1p ----------
_ln2_hi = 6.93147180369123816490e-01
_ln2_lo = 1.90821492927058770002e-10
_Lp = (
    6.666666666666735130e-01,
    3.999999999940941908e-01,
    2.857142874366239149e-01,
    2.222219843214978396e-01,
    1.818357216161805012e-01,
    1.531383769920937332e-01,
    1.479819860511658591e-01,
)


def log1p(x):
    """Math.log1p (V8 の ieee754::log1p) です。"""
    hx = _hi(x)
    ax = hx & 0x7FFFFFFF
    k = 1
    f = 0.0
    hu = 0
    c = 0.0
    if hx < 0x3FDA827A:
        if ax >= 0x3FF00000:
            if x == -1.0:
                return -math.inf
            return math.nan
        if ax < 0x3E200000:
            if ax < 0x3C900000:
                return x
            return x - x * x * 0.5
        if hx > 0 or hx <= -1076707644:  # (int32_t)0xbfd2bec4
            k = 0
            f = x
            hu = 1
    if hx >= 0x7FF00000:
        return x + x
    if k != 0:
        if hx < 0x43400000:
            u = 1.0 + x
            hu = _hi(u)
            k = (hu >> 20) - 1023
            c = 1.0 - (u - x) if k > 0 else x - (u - 1.0)
            c /= u
        else:
            u = x
            hu = _hi(u)
            k = (hu >> 20) - 1023
            c = 0.0
        hu &= 0x000FFFFF
        if hu < 0x6A09E:
            u = _set_hi(u, hu | 0x3FF00000)
        else:
            k += 1
            u = _set_hi(u, hu | 0x3FE00000)
            hu = (0x00100000 - hu) >> 2
        f = u - 1.0
    hfsq = 0.5 * f * f
    if hu == 0:
        if f == 0.0:
            if k == 0:
                return 0.0
            c += k * _ln2_lo
            return k * _ln2_hi + c
        R = hfsq * (1.0 - 0.66666666666666666 * f)
        if k == 0:
            return f - R
        return k * _ln2_hi - ((R - (k * _ln2_lo + c)) - f)
    s = f / (2.0 + f)
    z = s * s
    Lp1, Lp2, Lp3, Lp4, Lp5, Lp6, Lp7 = _Lp
    R = z * (Lp1 + z * (Lp2 + z * (Lp3 + z * (Lp4 + z * (Lp5 + z * (Lp6 + z * Lp7))))))
    if k == 0:
        return f - (hfsq - s * (hfsq + R))
    return k * _ln2_hi - ((hfsq - (s * (hfsq + R) + (k * _ln2_lo + c))) - f)


# ---------- fdlibm sin / cos ----------
_S1 = -1.66666666666666324348e-01
_S2 = 8.33333333332248946124e-03
_S3 = -1.98412698298579493134e-04
_S4 = 2.75573137070700676789e-06
_S5 = -2.50507602534068634195e-08
_S6 = 1.58969099521155010221e-10
_C1 = 4.16666666666666019037e-02
_C2 = -1.38888888888741095749e-03
_C3 = 2.48015872894767294178e-05
_C4 = -2.75573143513906633035e-07
_C5 = 2.08757232129817482790e-09
_C6 = -1.13596475577881948265e-11


def _ksin(x, y, iy):
    ix = _hi(x) & 0x7FFFFFFF
    if ix < 0x3E400000 and int(x) == 0:
        return x
    z = x * x
    v = z * x
    r = _S2 + z * (_S3 + z * (_S4 + z * (_S5 + z * _S6)))
    if iy == 0:
        return x + v * (_S1 + z * r)
    return x - ((z * (0.5 * y - v * r) - y) - v * _S1)


def _kcos(x, y):
    ix = _hi(x) & 0x7FFFFFFF
    if ix < 0x3E400000 and int(x) == 0:
        return 1.0
    z = x * x
    r = z * (_C1 + z * (_C2 + z * (_C3 + z * (_C4 + z * (_C5 + z * _C6)))))
    if ix < 0x3FD33333:
        return 1.0 - (0.5 * z - (z * r - x * y))
    qx = 0.28125 if ix > 0x3FE90000 else _make(ix - 0x00200000, 0)
    iz = 0.5 * z - qx
    a = 1.0 - qx
    return a - (iz - (z * r - x * y))


_invpio2 = 6.36619772367581382433e-01
_pio2_1 = 1.57079632673412561417e00
_pio2_1t = 6.07710050650619224932e-11
_pio2_2 = 6.07710050630396597660e-11
_pio2_2t = 2.02226624879595063154e-21
_pio2_3 = 2.02226624871116645580e-21
_pio2_3t = 8.47842766036889956997e-32
_npio2_hw = (
    0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C,
    0x4025FDBB, 0x402921FB, 0x402C463A, 0x402F6A7A, 0x4031475C, 0x4032D97C,
    0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB, 0x403AB41B, 0x403C463A,
    0x403DD85A, 0x403F6A7A, 0x40407E4C, 0x4041475C, 0x4042106C, 0x4042D97C,
    0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB,
    0x404858EB, 0x404921FB,
)


def _rem_pio2(x):
    hx = _hi(x)
    ix = hx & 0x7FFFFFFF
    if ix <= 0x3FE921FB:
        return 0, x, 0.0
    if ix < 0x4002D97C:
        if hx > 0:
            z = x - _pio2_1
            if ix != 0x3FF921FB:
                y0 = z - _pio2_1t
                return 1, y0, (z - y0) - _pio2_1t
            z -= _pio2_2
            y0 = z - _pio2_2t
            return 1, y0, (z - y0) - _pio2_2t
        z = x + _pio2_1
        if ix != 0x3FF921FB:
            y0 = z + _pio2_1t
            return -1, y0, (z - y0) + _pio2_1t
        z += _pio2_2
        y0 = z + _pio2_2t
        return -1, y0, (z - y0) + _pio2_2t
    # shortcut: |x| > 2^19*(pi/2) の大きな引数は使わないため実装していません。必要になったら fdlibm の __kernel_rem_pio2 を移植します。
    assert ix <= 0x413921FB, "argument too large for sin/cos port"
    t = abs(x)
    n = int(t * _invpio2 + 0.5)
    fn = float(n)
    r = t - fn * _pio2_1
    w = fn * _pio2_1t
    if n < 32 and ix != _npio2_hw[n - 1]:
        y0 = r - w
    else:
        j = ix >> 20
        y0 = r - w
        i = j - ((_hi(y0) >> 20) & 0x7FF)
        if i > 16:
            t = r
            w = fn * _pio2_2
            r = t - w
            w = fn * _pio2_2t - ((t - r) - w)
            y0 = r - w
            i = j - ((_hi(y0) >> 20) & 0x7FF)
            if i > 49:
                t = r
                w = fn * _pio2_3
                r = t - w
                w = fn * _pio2_3t - ((t - r) - w)
                y0 = r - w
    y1 = (r - y0) - w
    if hx < 0:
        return -n, -y0, -y1
    return n, y0, y1


def sin(x):
    """Math.sin (V8 の ieee754::sin) です。"""
    ix = _hi(x) & 0x7FFFFFFF
    if ix <= 0x3FE921FB:
        return _ksin(x, 0.0, 0)
    if ix >= 0x7FF00000:
        return math.nan
    n, y0, y1 = _rem_pio2(x)
    n &= 3
    if n == 0:
        return _ksin(y0, y1, 1)
    if n == 1:
        return _kcos(y0, y1)
    if n == 2:
        return -_ksin(y0, y1, 1)
    return -_kcos(y0, y1)


def cos(x):
    """Math.cos (V8 の ieee754::cos) です。"""
    ix = _hi(x) & 0x7FFFFFFF
    if ix <= 0x3FE921FB:
        return _kcos(x, 0.0)
    if ix >= 0x7FF00000:
        return math.nan
    n, y0, y1 = _rem_pio2(x)
    n &= 3
    if n == 0:
        return _kcos(y0, y1)
    if n == 1:
        return -_ksin(y0, y1, 1)
    if n == 2:
        return -_kcos(y0, y1)
    return _ksin(y0, y1, 1)


def hypot(*values):
    """Math.hypot (V8 の実装: 最大値で正規化した Kahan 加算) です。None は undefined として NaN 扱いにします。"""
    if not values:
        return 0
    nan = False
    peak = 0.0
    absolute = []
    for v in values:
        v = math.nan if v is None else float(v)
        if v != v:
            nan = True
            absolute.append(0.0)
        else:
            a = abs(v)
            absolute.append(a)
            if a > peak:
                peak = a
    if peak == math.inf:
        return math.inf
    if nan:
        return math.nan
    if peak == 0:
        return 0
    total = 0.0
    compensation = 0.0
    for a in absolute:
        n = a / peak
        summand = n * n - compensation
        preliminary = total + summand
        compensation = (preliminary - total) - summand
        total = preliminary
    return math.sqrt(total) * peak


def js_round(x):
    """Math.round です (0.5 は正の無限大の方向に丸めます)。"""
    if x != x or x in (math.inf, -math.inf):
        return x
    r = math.ceil(x)
    return r - 1 if r - 0.5 > x else r


def sign(x):
    """Math.sign です。"""
    if x != x:
        return x
    return 1 if x > 0 else -1 if x < 0 else x


def num(v):
    """足し算・比較での ToNumber です (null は 0、undefined は NaN、真偽値は 0/1)。"""
    if v is None:
        return 0
    return v


def gt(a, b):
    """JavaScript の a > b です (null は 0 として比較します)。"""
    return num(a) > num(b)


def js_min(*values):
    """Math.min です (null は 0、NaN を含めば NaN、空なら Infinity)。"""
    out = math.inf
    for v in values:
        v = num(v)
        if v != v:
            return math.nan
        if v < out or (v == 0 and out == 0 and math.copysign(1, v) < 0):
            out = v
    return out


def js_max(*values):
    """Math.max です (null は 0、NaN を含めば NaN、空なら -Infinity)。"""
    out = -math.inf
    for v in values:
        v = num(v)
        if v != v:
            return math.nan
        if v > out or (v == 0 and out == 0 and math.copysign(1, out) < 0):
            out = v
    return out


def add(values, start=0):
    """reduce((s, x) => s + x, 0) と同じ順で足します (Python の sum は補正加算のため使いません)。"""
    s = start
    for v in values:
        s = s + num(v)
    return s


def div(a, b):
    """JavaScript の a / b です (0 除算で Infinity か NaN を返します)。"""
    a = num(a)
    b = num(b)
    if b == 0:
        if a != a or a == 0:
            return math.nan
        neg = (a < 0) != (math.copysign(1, b) < 0)
        return -math.inf if neg else math.inf
    return a / b


def mean(values):
    """a.reduce((s, x) => s + x, 0) / a.length です (空なら NaN)。"""
    return div(add(values), len(values))


def finite(v):
    """Number.isFinite です。"""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def number_str(v):
    """Number.prototype.toString(10) と同じ文字列にします。"""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        v = float(v)
    if v != v:
        return "NaN"
    if v == math.inf:
        return "Infinity"
    if v == -math.inf:
        return "-Infinity"
    if v == 0:
        return "0"
    sgn = "-" if v < 0 else ""
    # repr は最短で元に戻る桁を返すので、その桁と指数を使います。
    mant, _, e = repr(abs(v)).partition("e")
    point = mant.index(".") if "." in mant else len(mant)
    digits = mant.replace(".", "")
    s = digits.lstrip("0")
    n = point + (int(e) if e else 0) - (len(digits) - len(s))
    s = s.rstrip("0")
    k = len(s)
    if k <= n <= 21:
        out = s + "0" * (n - k)
    elif 0 < n <= 21:
        out = s[:n] + "." + s[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + s
    else:
        ex = n - 1
        es = ("+" if ex >= 0 else "-") + str(abs(ex))
        out = s[0] + ("." + s[1:] if k > 1 else "") + "e" + es
    return sgn + out


def join(values, sep=","):
    """Array.prototype.join です (null と undefined は空文字)。"""
    return sep.join(text(v) for v in values)


def text(v):
    """String(v) です (配列は join、null は空文字として join 用)。"""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return join(v)
    return number_str(v)


class Undefined:
    """JSON.stringify で省略される値 (undefined) です。"""

    def __repr__(self):
        return "undefined"

    def __reduce__(self):
        # 別プロセスへ渡しても同じ UNDEFINED を指すようにします。
        return "UNDEFINED"


UNDEFINED = Undefined()


def _key_order(obj):
    """Object のキー順です (整数の形のキーを昇順で先に並べます)。"""
    ints = []
    rest = []
    for k in obj:
        s = str(k)
        if s.isdigit() and (s == "0" or s[0] != "0") and int(s) < 2**32 - 1:
            ints.append((int(s), k))
        else:
            rest.append(k)
    return [k for _, k in sorted(ints)] + rest


def _json(v, indent, level):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return number_str(v) if math.isfinite(v) else "null"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    pad = "\n" + indent * (level + 1) if indent else ""
    end = "\n" + indent * level if indent else ""
    if isinstance(v, (list, tuple)):
        if not v:
            return "[]"
        items = ["null" if x is UNDEFINED or callable(x) else _json(x, indent, level + 1) for x in v]
        return "[" + pad + ("," + pad).join(items) + end + "]"
    if isinstance(v, dict):
        colon = ": " if indent else ":"
        items = [
            json.dumps(str(k), ensure_ascii=False) + colon + _json(v[k], indent, level + 1)
            for k in _key_order(v)
            if v[k] is not UNDEFINED and not callable(v[k])
        ]
        if not items:
            return "{}"
        return "{" + pad + ("," + pad).join(items) + end + "}"
    raise TypeError(type(v))


def stringify(v, indent=None):
    """JSON.stringify(v, null, indent) です。"""
    return _json(v, " " * indent if indent else "", 0)


def parse(s):
    """JSON.parse です。"""
    return json.loads(s)


def inspect(v):
    """util.inspect の短い値 (1 行に収まる配列・文字列・数値) です。"""
    if v is None:
        return "null"
    if v is UNDEFINED:
        return "undefined"
    if isinstance(v, str):
        return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if isinstance(v, (bool, int, float)):
        return number_str(v)
    if isinstance(v, list):
        return "[ " + ", ".join(inspect(x) for x in v) + " ]" if v else "[]"
    raise TypeError(type(v))


def log(*values):
    """console.log です (文字列はそのまま、ほかは inspect)。"""
    print(" ".join(v if isinstance(v, str) else inspect(v) for v in values), flush=True)


def _width(s):
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def table(rows):
    """console.table(配列) です。"""
    head = ["(index)"]
    for r in rows:
        for k in _key_order(r):
            if k not in head:
                head.append(k)
    cells = [[str(i)] + [inspect(r[k]) if k in r else "" for k in head[1:]] for i, r in enumerate(rows)]
    widths = [max([_width(h)] + [_width(c[i]) for c in cells]) for i, h in enumerate(head)]

    def render(row):
        out = []
        for c, w in zip(row, widths):
            out.append(c + " " * (w - _width(c)))
        return "│ " + " │ ".join(out) + " │"

    div = ["─" * (w + 2) for w in widths]
    lines = ["┌" + "┬".join(div) + "┐", render(head), "├" + "┼".join(div) + "┤"]
    lines += [render(c) for c in cells]
    lines.append("└" + "┴".join(div) + "┘")
    print("\n".join(lines), flush=True)


_NUMBER = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|Infinity)")


def js_number(s):
    """Number(文字列) です (前後の空白を除き、10 進の数値でなければ NaN)。"""
    s = s.strip()
    if not s:
        return 0
    if not _NUMBER.fullmatch(s):
        return math.nan
    return float(s.replace("Infinity", "inf"))
