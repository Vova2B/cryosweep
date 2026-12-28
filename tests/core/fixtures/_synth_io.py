"""Deterministic numerics and the QD writer for the synthetic fixtures (`make_syn_fixtures.py`).

The fixtures are committed and regenerated in CI on Linux, Windows and macOS under several
Python versions, and compared byte for byte. So everything here uses only operations that are
correctly rounded (or exact) on every CPython target:

* `+ - * /` on floats and ints, `math.sqrt`, `math.fsum`, `math.floor`, `math.ceil`,
  `math.ldexp`, `math.frexp`, `math.isfinite`, `math.copysign`;
* float formatting (CPython's own correctly rounded dtoa).

Not used: `**`/`pow` (they call the C library's `pow`, which is not correctly rounded and
differs between platforms even for integer exponents), `math.exp/log/tanh/...` (same),
builtin `sum` on floats (compensated since Python 3.12, plain before), numpy (SIMD paths and
summation order vary), `random` and set iteration. `exp`, `log`, `tanh` and real powers are
implemented below from the allowed operations; `test_syn_fixtures.py` checks them against
`math` and lints the generator for the banned ones.
"""
from __future__ import annotations

import math

LN2 = 0.6931471805599453          # nearest double to ln 2
# Cody-Waite split of ln 2 (fdlibm): LN2_HI has its low 32 bits zero, so k * LN2_HI is exact
# for |k| < 2**20 and the reduced argument keeps full precision up to |x| = 700
LN2_HI = 6.93147180369123816490e-01
LN2_LO = 1.90821492927058770002e-10
_SQRT_HALF = 0.7071067811865476   # nearest double to sqrt(1/2)


# ---- elementary functions from + - * / only ------------------------------------------------
def ipow(x: float, n: int) -> float:
    """x to a non-negative integer power by repeated multiplication (fixed order)."""
    if n < 0:
        return 1.0 / ipow(x, -n)
    out = 1.0
    for _ in range(n):
        out = out * x
    return out


def exp_(x: float) -> float:
    """e**x: range reduction x = k ln2 + r, |r| <= ln2/2, then a fixed 22-term series."""
    if x > 700.0:
        raise OverflowError("exp_ argument too large")
    if x < -700.0:
        return 0.0
    k = math.floor(x / LN2 + 0.5)
    r = (x - k * LN2_HI) - k * LN2_LO
    term, acc = 1.0, 1.0
    for i in range(1, 23):
        term = term * r / i
        acc = acc + term
    return math.ldexp(acc, int(k))


def expm1_(x: float) -> float:
    """e**x - 1, accurate for small |x| (series), else exp_(x) - 1."""
    if -0.5 < x < 0.5:
        term, acc = x, x
        for i in range(2, 30):
            term = term * x / i
            acc = acc + term
        return acc
    return exp_(x) - 1.0


def log_(x: float) -> float:
    """Natural log for x > 0: x = m 2**e with m in [sqrt(1/2), sqrt(2)), then the atanh series."""
    if not x > 0.0:
        raise ValueError("log_ needs x > 0")
    m, e = math.frexp(x)
    if m < _SQRT_HALF:
        m = m * 2.0
        e = e - 1
    s = (m - 1.0) / (m + 1.0)
    s2 = s * s
    term, acc = s, s
    for i in range(1, 40):
        term = term * s2
        acc = acc + term / (2 * i + 1)
    return 2.0 * acc + e * LN2


def pow_real(x: float, y: float) -> float:
    """x**y for x >= 0 and real y, as exp(y log x); 0**y = 0 for y > 0."""
    if x == 0.0:
        if y > 0.0:
            return 0.0
        raise ValueError("pow_real(0, y<=0)")
    return exp_(y * log_(x))


def tanh_(x: float) -> float:
    """tanh from expm1 (accurate near 0); saturates exactly beyond |x| = 20."""
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    e = expm1_(2.0 * x)
    return e / (e + 2.0)


def fsum(values) -> float:
    """Correctly rounded sum (math.fsum is exact on every Python version)."""
    return math.fsum(values)


# ---- deterministic random numbers -------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_TWO53 = 1 << 53


class Rng:
    """xorshift64* on Python ints. `normal()` is the Irwin-Hall sum of 12 uniforms, formed in
    integers and divided once (int/int true division is correctly rounded): exact and
    platform independent."""

    def __init__(self, seed: int):
        self.state = (seed * 0x9E3779B97F4A7C15 + 0x2545F4914F6CDD1D) & _MASK64 or 1

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12)
        x ^= (x << 25) & _MASK64
        x ^= (x >> 27)
        self.state = x
        return (x * 0x2545F4914F6CDD1D) & _MASK64

    def u53(self) -> int:
        return self.next_u64() >> 11

    def uniform(self) -> float:
        return self.u53() / _TWO53

    def normal(self) -> float:
        acc = 0
        for _ in range(12):
            acc = acc + self.u53()
        return (acc - 6 * _TWO53) / _TWO53


# ---- writing -----------------------------------------------------------------------------------
def fmt(value, precision: int) -> str:
    """`%.<precision>g` with -0 written as 0; refuses NaN/inf (a fixture never carries them)."""
    if value is None:
        return ""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if not math.isfinite(value):
        raise ValueError("non-finite value in a synthetic fixture")
    if value == 0.0:
        value = 0.0
    return f"{value:.{precision}g}"


def fmt_fixed(value: float, decimals: int) -> str:
    if value == 0.0:
        value = 0.0
    return f"{value:.{decimals}f}"


def write_lf(dst, lines) -> None:
    """latin-1, LF line ends, exactly one trailing newline -- the same bytes on every OS."""
    with open(dst, "w", encoding="latin-1", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
