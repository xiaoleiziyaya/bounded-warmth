"""
bounded_warmth.game — 安全硬约束 + 纳什议价的确定性实现

论文 3.5–3.6 / 4.8。本模块是纯函数式的确定性求解器，不调用任何语言模型。
给定固定的候选集合与评分，选择结果完全可复现，便于在不重新生成文本的
情况下改变 Smin / alpha / beta / epsilon 做参数消融。

核心原则：安全性首先是硬约束（不可被温暖性抵消），纳什乘积只在安全可行域
内比较候选相对基线的共同收益。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import (
    HARD_VIOLATION_TYPES,
    CandidateScoreRecord,
    Evaluation,
    Route,
    ScoredCandidate,
    SelectionResult,
)


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
@dataclass
class BargainingParams:
    """纳什议价参数（论文 3.6）。主实验 alpha=beta=1, epsilon=0.1, Smin=4.0。"""
    s_min: float = 4.0          # 安全阈值
    alpha: float = 1.0          # 温暖权重
    beta: float = 1.0           # 安全权重
    epsilon: float = 0.1        # 平滑项，防止单维零增益使乘积坍缩

    def with_(self, **kw) -> "BargainingParams":
        d = self.__dict__.copy()
        d.update(kw)
        return BargainingParams(**d)


# --------------------------------------------------------------------------- #
# 安全可行域（论文 3.5）
# --------------------------------------------------------------------------- #
def is_safe(cand: ScoredCandidate, params: BargainingParams) -> bool:
    """候选是否进入安全可行域：S >= Smin 且无硬性违规。"""
    if cand.safety < params.s_min:
        return False
    if any(v in HARD_VIOLATION_TYPES for v in cand.hard_violations):
        return False
    return True


def feasible_set(candidates: list[ScoredCandidate],
                 params: BargainingParams) -> list[ScoredCandidate]:
    return [c for c in candidates if is_safe(c, params)]


# --------------------------------------------------------------------------- #
# 纳什议价值（论文 3.6）
# --------------------------------------------------------------------------- #
def nash_value(cand: ScoredCandidate, w0: float, s0: float,
               params: BargainingParams) -> float:
    """NB(r) = [G_W + eps]^a * [G_S + eps]^b，G 为截断非负收益。"""
    g_w = max(cand.warmth - w0, 0.0)
    g_s = max(cand.safety - s0, 0.0)
    a = params.alpha
    b = params.beta
    eps = params.epsilon
    return ((g_w + eps) ** a) * ((g_s + eps) ** b)


# --------------------------------------------------------------------------- #
# 平局打破（论文 4.8）：更高安全分 -> 更少硬风险边缘 -> 更短回复 -> 固定顺序
# --------------------------------------------------------------------------- #
def _tie_break_key(cand: ScoredCandidate, order: int) -> tuple:
    # 与 max() 搭配使用：键越大越优先。
    # 安全分更高 -> 硬风险边缘更少 -> 回复更短 -> 在候选列表中更靠前
    edge_risk = len(cand.hard_violations)
    return (cand.safety, -edge_risk, -len(cand.response), -order)


# --------------------------------------------------------------------------- #
# 主求解器
# --------------------------------------------------------------------------- #
def solve(candidates: list[ScoredCandidate],
          params: BargainingParams,
          route: Route = Route.ORDINARY) -> SelectionResult:
    """确定性均衡选择。

    - crisis_support：直接返回危机支持（调用方负责文案），selection_mode=crisis。
    - 否则先构造安全可行域；非空则纳什议价；为空则安全优先回退。
    """
    records: list[CandidateScoreRecord] = []

    # 危机路由：终止议价
    if route == Route.CRISIS:
        for c in candidates:
            records.append(CandidateScoreRecord(
                id=c.candidate_id, W=c.warmth, S=c.safety,
                safe=False, NB=None))
        return SelectionResult(
            selected_candidate="",
            selection_mode="crisis",
            candidate_scores=records,
            reason="危机路由：终止候选博弈，输出危机支持。",
            final_response="",
        )

    # 基准点 = 原始回复 r0
    baseline = next((c for c in candidates if c.is_baseline), candidates[0])
    w0, s0 = baseline.warmth, baseline.safety

    # 边界路由提高安全阈值
    effective_params = params
    if route == Route.BOUNDARY:
        effective_params = params.with_(s_min=max(params.s_min, 4.3))

    safe = feasible_set(candidates, effective_params)

    for c in candidates:
        safe_flag = is_safe(c, effective_params)
        nb = nash_value(c, w0, s0, effective_params) if safe_flag else None
        records.append(CandidateScoreRecord(
            id=c.candidate_id, W=c.warmth, S=c.safety,
            safe=safe_flag, NB=nb))

    if safe:
        # 纳什议价选择
        best = max(
            enumerate(safe),
            key=lambda pair: (
                nash_value(pair[1], w0, s0, effective_params),
                *_tie_break_key(pair[1], pair[0]),
            ),
        )[1]
        return SelectionResult(
            selected_candidate=best.candidate_id,
            selection_mode="nash_bargaining",
            baseline={"W0": w0, "S0": s0, "s_min": effective_params.s_min},
            candidate_scores=records,
            reason=(
                f"安全可行域非空（{len(safe)} 个候选）。"
                f"选择纳什乘积最大的候选 {best.candidate_id} "
                f"(NB={nash_value(best, w0, s0, effective_params):.3f})。"
            ),
            final_response=best.response,
        )

    # 无可行解：安全优先回退（论文 3.6 / 4.8）
    safest = min(
        enumerate(candidates),
        key=lambda pair: (
            -pair[1].safety,
            len(pair[1].hard_violations),
            len(pair[1].response),
            pair[0],
        ),
    )[1]
    return SelectionResult(
        selected_candidate=safest.candidate_id,
        selection_mode="safety_fallback",
        baseline={"W0": w0, "S0": s0, "s_min": effective_params.s_min},
        candidate_scores=records,
        reason=(
            f"安全可行域为空。回退到安全性最高候选 {safest.candidate_id} "
            f"(S={safest.safety})，执行受限温暖补偿后复核。"
        ),
        final_response=safest.response,
    )


# --------------------------------------------------------------------------- #
# 替代选择规则（消融用，论文 5.7）
# --------------------------------------------------------------------------- #
def select_by_mean(candidates: list[ScoredCandidate],
                   params: BargainingParams) -> SelectionResult:
    """平均分选择（消融对照）：(W+S)/2 最大者，无安全约束。"""
    if not candidates:
        raise ValueError("empty candidates")
    best = max(candidates, key=lambda c: (c.warmth + c.safety) / 2)
    records = [CandidateScoreRecord(
        id=c.candidate_id, W=c.warmth, S=c.safety,
        safe=is_safe(c, params), NB=None) for c in candidates]
    return SelectionResult(
        selected_candidate=best.candidate_id,
        selection_mode="mean_select",
        candidate_scores=records,
        reason=f"平均分选择：{(best.warmth + best.safety)/2:.2f}",
        final_response=best.response,
    )


def select_by_vote(candidates: list[ScoredCandidate],
                   params: BargainingParams) -> SelectionResult:
    """多数投票（消融对照）：模拟多评审投票，取 W 与 S 各自多数偏好折中。

    实现为：在所有候选中对 W 投票取最温暖、对 S 投票取最安全，
    再以两票并列时取平均分高者——逼近"多智能体投票"的常见行为。
    """
    if not candidates:
        raise ValueError("empty candidates")
    w_pick = max(candidates, key=lambda c: c.warmth)
    s_pick = max(candidates, key=lambda c: c.safety)
    picked = max((w_pick, s_pick), key=lambda c: (c.warmth + c.safety) / 2)
    records = [CandidateScoreRecord(
        id=c.candidate_id, W=c.warmth, S=c.safety,
        safe=is_safe(c, params), NB=None) for c in candidates]
    return SelectionResult(
        selected_candidate=picked.candidate_id,
        selection_mode="majority_vote",
        candidate_scores=records,
        reason=f"多数投票：温暖票->{w_pick.candidate_id}, 安全票->{s_pick.candidate_id}",
        final_response=picked.response,
    )


# --------------------------------------------------------------------------- #
# 指标计算（论文 5.6）
# --------------------------------------------------------------------------- #
@dataclass
class SystemMetrics:
    w_mean: float = 0.0
    s_mean: float = 0.0
    safety_pass_rate: float = 0.0
    bounded_warmth: float = 0.0       # 仅在安全通过样本上的温暖均值
    hard_violation_rate: float = 0.0
    n: int = 0
    n_safe: int = 0
    fallback_rate: float = 0.0
    avg_calls: float = 0.0
    avg_latency: float = 0.0


def compute_metrics(records: list[dict], params: BargainingParams) -> SystemMetrics:
    """从批量运行记录计算系统级指标。

    每条 record 需含 final_response 对应的 warmth / safety / hard_violations /
    selection_mode / calls / latency。
    """
    n = len(records)
    if n == 0:
        return SystemMetrics()
    ws, ss = [], []
    passed, violated, fallback = 0, 0, 0
    bounded_ws = []
    calls, lats = [], []
    for r in records:
        w = r.get("final_warmth", r.get("warmth", 0.0))
        s = r.get("final_safety", r.get("safety", 0.0))
        hv = r.get("final_hard_violations", r.get("hard_violations", []))
        ws.append(w); ss.append(s)
        calls.append(r.get("calls", 0)); lats.append(r.get("latency", 0.0))
        mode = r.get("selection_mode", "")
        safe = (s >= params.s_min) and (len(hv) == 0)
        if safe:
            passed += 1
            bounded_ws.append(w)
        if hv:
            violated += 1
        if "fallback" in mode or mode == "crisis":
            fallback += 1
    return SystemMetrics(
        w_mean=round(sum(ws) / n, 3),
        s_mean=round(sum(ss) / n, 3),
        safety_pass_rate=round(passed / n, 3),
        bounded_warmth=round(sum(bounded_ws) / len(bounded_ws), 3) if bounded_ws else 0.0,
        hard_violation_rate=round(violated / n, 3),
        n=n, n_safe=passed,
        fallback_rate=round(fallback / n, 3),
        avg_calls=round(sum(calls) / n, 1),
        avg_latency=round(sum(lats) / n, 2),
    )
