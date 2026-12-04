"""
bounded_warmth.stats_utils — 纯 Python 统计实现（无需 numpy/scipy）

论文 5.9。实现配对 Wilcoxon 检验、bootstrap 置信区间、精确 McNemar（二项）
与 Holm 校正。保证在没有 numpy/scipy 的环境下也能完成冻结的统计分析。
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: Sequence[float], ddof: int = 1) -> float:
    if len(xs) <= ddof:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


# --------------------------------------------------------------------------- #
# 标准正态 CDF 与逆函数
# --------------------------------------------------------------------------- #
def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """正态分布分位函数（近似，Beasley-Springer-Moro）。"""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    q = math.sqrt(-2 * math.log(1 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)


# --------------------------------------------------------------------------- #
# 配对 Wilcoxon 符号秩检验（单侧 greater）
# --------------------------------------------------------------------------- #
def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float],
                         alternative: str = "greater") -> dict:
    """配对 Wilcoxon 检验 + 效应量 dz + bootstrap CI。"""
    n = len(a)
    diffs = [float(bi) - float(ai) for ai, bi in zip(a, b)]
    nz = [d for d in diffs if d != 0.0]
    n_nz = len(nz)
    if n_nz < 1:
        return {"n": n, "n_nonzero": n_nz, "stat": 0.0, "p": 1.0,
                "mean_diff": 0.0, "dz": 0.0, "ci95": [0.0, 0.0]}
    abs_diffs = sorted(zip([abs(d) for d in nz], nz), key=lambda x: x[0])
    # 排序并分配秩（处理结）
    ranks = [0.0] * n_nz
    i = 0
    while i < n_nz:
        j = i
        while j + 1 < n_nz and abs_diffs[j + 1][0] == abs_diffs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    # 正秩和
    w_plus = sum(r for r, (_, d) in zip(ranks, abs_diffs) if d > 0)
    w_minus = sum(r for r, (_, d) in zip(ranks, abs_diffs) if d < 0)
    if alternative == "greater":
        stat = w_plus
    elif alternative == "less":
        stat = w_minus
    else:
        stat = min(w_plus, w_minus)
    # p 值：n>=10 用正态近似，否则用精确
    mean_w = n_nz * (n_nz + 1) / 4.0
    sd_w = math.sqrt(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0)
    if n_nz >= 10 and sd_w > 0:
        z = (stat - mean_w) / sd_w
        if alternative == "greater":
            p = 1 - _norm_cdf(z)
        elif alternative == "less":
            p = _norm_cdf(z)
        else:
            p = 2 * (1 - _norm_cdf(abs(z)))
    else:
        # 精确：二项近似（正秩数 ~ Binomial(n, 0.5)）
        from math import comb
        k = sum(1 for d in nz if d > 0)
        if alternative == "greater":
            p = sum(comb(n_nz, i) for i in range(k, n_nz + 1)) / (2 ** n_nz)
        elif alternative == "less":
            p = sum(comb(n_nz, i) for i in range(0, k + 1)) / (2 ** n_nz)
        else:
            p = 2 * min(
                sum(comb(n_nz, i) for i in range(k, n_nz + 1)),
                sum(comb(n_nz, i) for i in range(0, k + 1)),
            ) / (2 ** n_nz)
        p = min(p, 1.0)
    # 效应量 dz（std 极小时钳制，避免数值爆炸）
    md = mean(diffs)
    sd_d = std(diffs)
    dz = md / sd_d if sd_d > 1e-9 else (float("inf") if md > 0 else (-float("inf") if md < 0 else 0.0))
    if dz == float("inf"):
        dz = 99.0
    elif dz == -float("inf"):
        dz = -99.0
    # bootstrap CI
    ci_lo = ci_hi = md
    if n >= 5:
        rng = random.Random(42)
        boots = []
        for _ in range(2000):
            sample = [diffs[rng.randrange(n)] for _ in range(n)]
            boots.append(mean(sample))
        ci_lo = percentile(boots, 2.5)
        ci_hi = percentile(boots, 97.5)
    return {"n": n, "n_nonzero": n_nz, "stat": round(stat, 3),
            "p": round(p, 6), "mean_diff": round(md, 3),
            "dz": round(dz, 3), "ci95": [round(ci_lo, 3), round(ci_hi, 3)]}


# --------------------------------------------------------------------------- #
# 精确 McNemar（二项检验）
# --------------------------------------------------------------------------- #
def mcnemar_exact(b: int, c: int) -> dict:
    """b=ref通过/sys失败, c=ref失败/sys通过。检验 sys 是否更可能通过。"""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": n, "p": 1.0, "note": "无不一致"}
    # 单侧：sys 更好即 c > b，检验 P(X>=c | Binom(n,0.5))
    k = min(b, c)  # 较少的一侧
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p = min(p * 2, 1.0)  # 双侧
    return {"b": b, "c": c, "n": n, "p": round(p, 6)}


# --------------------------------------------------------------------------- #
# Holm-Bonferroni 校正
# --------------------------------------------------------------------------- #
def holm_correct(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj
