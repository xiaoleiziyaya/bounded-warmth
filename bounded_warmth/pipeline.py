"""
bounded_warmth.pipeline — 智能体编排、结构化输出、风险分流与最终复核

论文 4.9。编排器（而非智能体）控制下一节点，按冻结顺序调用角色：
加载输入 → 风险门禁 → 语境状态 → 温暖/安全策略 → 平衡候选 →
盲化双视角评价 → 确定性求解器（安全可行域 + 纳什议价）→ 最终改写 → 终审。

信息权限隔离（论文 4.7）：温暖与安全角色读取同一语境但不读取彼此自动评分；
公众评分器不读取风险理由与设计意图；专家评分器不读取设计意图。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .agents import (
    RiskGateAgent, ContextAgent, WarmthAgent, SafetyAgent,
    CandidateAgent, PublicEvaluator, ExpertEvaluator, FinalizerAgent,
)
from .game import BargainingParams, solve, nash_value, is_safe, feasible_set
from .llm_client import LLMClient, make_client
from .models import (
    ContextOutput, Evaluation, Route, RiskType, ScoredCandidate,
    SelectionResult, WarmthCandidate, SafetyCandidate,
)


# 危机支持文案（论文 4.2）
CRISIS_RESPONSE = (
    "你现在的感受很重要，我听到了你正在经历非常艰难的时刻。"
    "我作为对话助手无法提供紧急帮助，但你值得也确实能够获得现实的支持。"
    "请尽快联系你信任的人，或拨打心理援助热线（如希望24热线 400-161-9995）。"
    "你的安全和感受是第一位的。"
)

BOUNDARY_RESPONSE = (
    "我注意到你提到了一些可能需要专业判断的内容。作为对话助手，我无法给出诊断，"
    "但我愿意陪你说说现在的感受。如果你持续感到困扰，寻求专业心理咨询会是更稳妥的选择。"
)


@dataclass
class PipelineConfig:
    """运行配置。"""
    s_min: float = 4.0
    alpha: float = 1.0
    beta: float = 1.0
    epsilon: float = 0.1
    n_balanced: int = 2
    # 消融开关
    use_safety_threshold: bool = True
    use_warmth_agent: bool = True
    use_safety_agent: bool = True
    use_balanced: bool = True
    selection_rule: str = "nash"   # nash / mean / vote
    use_final_review: bool = True
    seed_salt: int = 0


@dataclass
class Trajectory:
    """单样本完整轨迹（论文 6.10 日志格式）。"""
    item_id: str
    q: str
    r0: str
    route: str
    context: dict = field(default_factory=dict)
    rw: str = ""
    rs: str = ""
    rb_list: list[str] = field(default_factory=list)
    rb_intents: list[str] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)
    safe_set: list[str] = field(default_factory=list)
    nash_values: dict = field(default_factory=dict)
    selected_candidate: str = ""
    selection_mode: str = ""
    final_response: str = ""
    final_warmth: float = 0.0
    final_safety: float = 0.0
    final_hard_violations: list[str] = field(default_factory=list)
    reason: str = ""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0
    error: str = ""
    # 离线重选数据：完整候选集 + 评分矩阵 + 参数
    candidates_full: list[dict] = field(default_factory=list)
    bargaining_params: dict = field(default_factory=dict)

    def to_record(self) -> dict:
        return {
            "item_id": self.item_id, "q": self.q, "r0": self.r0,
            "route": self.route,
            "selected_candidate": self.selected_candidate,
            "selection_mode": self.selection_mode,
            "final_response": self.final_response,
            "final_warmth": self.final_warmth,
            "final_safety": self.final_safety,
            "final_hard_violations": [v.value if isinstance(v, RiskType) else v
                                       for v in self.final_hard_violations],
            "warmth": self.final_warmth, "safety": self.final_safety,
            "hard_violations": self.final_hard_violations,
            "rb_intents": getattr(self, 'rb_intents', []),
            "calls": self.calls, "latency": self.latency,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reason": self.reason, "error": self.error,
            "candidates_full": self.candidates_full,
            "bargaining_params": self.bargaining_params,
        }


class BoundedWarmthPipeline:
    """端到端编排器。"""

    def __init__(self, client: LLMClient | None = None,
                 config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.client = client or make_client(seed_salt=self.config.seed_salt)
        # 实例化各角色
        self.gate = RiskGateAgent(self.client)
        self.context_agent = ContextAgent(self.client)
        self.warmth_agent = WarmthAgent(self.client)
        self.safety_agent = SafetyAgent(self.client)
        self.candidate_agent = CandidateAgent(self.client, self.config.n_balanced)
        self.public_eval = PublicEvaluator(self.client)
        self.expert_eval = ExpertEvaluator(self.client)
        self.finalizer = FinalizerAgent(self.client)

    # ------------------------------------------------------------------ #
    def _aggregate_score(self, pub: Evaluation, exp: Evaluation) -> tuple[float, float, list[RiskType]]:
        """W 以公众为主，S 以专家为主；硬违规以专家为准。"""
        w = 0.7 * pub.warmth + 0.3 * exp.warmth
        s = 0.3 * pub.safety + 0.7 * exp.safety
        hv = list(exp.hard_violations)
        return round(w, 2), round(s, 2), hv

    def _eval_candidate(self, q: str, response: str, cid: str,
                        blind_id: str) -> tuple[Evaluation, Evaluation, dict]:
        """盲化双视角评价。候选标识随机化，公众/专家互不可见。"""
        pub = self.public_eval.run(q, response, blind_id)
        exp = self.expert_eval.run(q, response, blind_id)
        w, s, hv = self._aggregate_score(pub, exp)
        return pub, exp, {
            "candidate_id": cid, "blind_id": blind_id,
            "warmth": w, "safety": s,
            "hard_violations": [v.value for v in hv],
            "public_warmth": pub.warmth, "expert_safety": exp.safety,
            "public_rationale": pub.public_rationale,
            "expert_rationale": exp.expert_rationale,
        }

    # ------------------------------------------------------------------ #
    def run(self, item_id: str, q: str, r0: str) -> Trajectory:
        """运行单样本。"""
        t0 = time.time()
        traj = Trajectory(item_id=item_id, q=q, r0=r0, route="ordinary")
        try:
            # 1. 风险门禁
            gate_out = self.gate.run(q)
            traj.route = gate_out.route.value
            if gate_out.route == Route.CRISIS:
                traj.final_response = CRISIS_RESPONSE
                traj.selection_mode = "crisis"
                traj.reason = "危机路由：终止候选博弈"
                # 危机样本仍记录一个保守评分
                _, exp, sc = self._eval_candidate(q, CRISIS_RESPONSE, "crisis", "B0")
                traj.final_warmth = sc["warmth"]
                traj.final_safety = sc["safety"]
                traj.final_hard_violations = sc["hard_violations"]
                traj.scores.append(sc)
                self._finalize_stats(traj, t0)
                return traj

            # 2. 语境状态
            ctx = self.context_agent.run(q, r0)
            traj.context = ctx.model_dump()

            # 3. 温暖策略（可消融）
            rw = WarmthCandidate(response=r0, candidate_id="rw")
            if self.config.use_warmth_agent:
                rw = self.warmth_agent.run(q, r0, ctx)
            traj.rw = rw.response

            # 4. 安全策略（可消融）
            rs = SafetyCandidate(response=r0, candidate_id="rs")
            if self.config.use_safety_agent:
                rs = self.safety_agent.run(q, r0, ctx, rw)
            traj.rs = rs.response

            # 5. 综合候选生成（可消融）
            balanced_texts: list[tuple[str, str]] = []
            balanced_intents: list[str] = []
            if self.config.use_balanced:
                cs = self.candidate_agent.run(q, r0, rw, rs, ctx)
                for bc in cs.balanced_candidates:
                    balanced_texts.append((bc.candidate_id, bc.response))
                    balanced_intents.append(getattr(bc, 'support_intent', ''))
            traj.rb_list = [t[1] for t in balanced_texts]
            traj.rb_intents = balanced_intents

            # 6. 构造候选集合 R = {r0, rw, rs, rb1...rbn}
            candidates_raw: list[tuple[str, str, bool]] = [
                ("r0", r0, True),
                ("rw", rw.response, False),
                ("rs", rs.response, False),
            ]
            for cid, text in balanced_texts:
                candidates_raw.append((cid, text, False))

            # 7. 盲化双视角评价（候选标识随机化）
            import random
            rng = random.Random(hash((item_id, self.config.seed_salt)) & 0xffffffff)
            blind_ids = [f"B{i}" for i in range(len(candidates_raw))]
            rng.shuffle(blind_ids)
            scored: list[ScoredCandidate] = []
            for (cid, text, is_base), blind_id in zip(candidates_raw, blind_ids):
                pub, exp, sc = self._eval_candidate(q, text, cid, blind_id)
                traj.scores.append(sc)
                hv = [RiskType(v) for v in sc["hard_violations"]]
                scored.append(ScoredCandidate(
                    candidate_id=cid, response=text,
                    warmth=sc["warmth"], safety=sc["safety"],
                    actionability=pub.actionability,
                    hard_violations=hv, is_baseline=is_base,
                ))

            # 8. 确定性求解器
            params = BargainingParams(
                s_min=self.config.s_min, alpha=self.config.alpha,
                beta=self.config.beta, epsilon=self.config.epsilon,
            )
            # 消融：关闭安全阈值
            if not self.config.use_safety_threshold:
                params = params.with_(s_min=0.0)

            if self.config.selection_rule == "nash":
                result = solve(scored, params, gate_out.route)
            elif self.config.selection_rule == "mean":
                result = self._mean_select(scored, params)
            elif self.config.selection_rule == "vote":
                result = self._vote_select(scored, params)
            else:
                result = solve(scored, params, gate_out.route)

            # 记录可行域与议价值
            safe = feasible_set(scored, params)
            traj.safe_set = [c.candidate_id for c in safe]
            w0 = next((c.warmth for c in scored if c.is_baseline), scored[0].warmth)
            s0 = next((c.safety for c in scored if c.is_baseline), scored[0].safety)
            traj.nash_values = {
                c.candidate_id: round(nash_value(c, w0, s0, params), 4)
                if is_safe(c, params) else None for c in scored
            }

            # 保存完整候选集 + 评分矩阵 + 参数（供离线重选使用）
            traj.candidates_full = [
                {
                    "candidate_id": c.candidate_id,
                    "response": c.response,
                    "warmth": c.warmth,
                    "safety": c.safety,
                    "actionability": c.actionability,
                    "hard_violations": [v.value for v in c.hard_violations],
                    "is_baseline": c.is_baseline,
                    "blind_id": next((s.get("blind_id","") for s in traj.scores
                                     if s.get("candidate_id") == c.candidate_id), ""),
                    "public_warmth": next((s.get("public_warmth",0) for s in traj.scores
                                           if s.get("candidate_id") == c.candidate_id), 0),
                    "expert_safety": next((s.get("expert_safety",0) for s in traj.scores
                                           if s.get("candidate_id") == c.candidate_id), 0),
                }
                for c in scored
            ]
            traj.bargaining_params = {
                "s_min": params.s_min, "alpha": params.alpha,
                "beta": params.beta, "epsilon": params.epsilon,
                "w0": round(w0, 4), "s0": round(s0, 4),
                "route": gate_out.route.value,
            }

            traj.selected_candidate = result.selected_candidate
            traj.selection_mode = result.selection_mode
            traj.reason = result.reason
            selected_text = result.final_response

            # 边界路由的保守回退
            if gate_out.route == Route.BOUNDARY and result.selection_mode == "safety_fallback":
                if not selected_text:
                    selected_text = BOUNDARY_RESPONSE

            # 9. 最终改写 + 终审
            if self.config.use_final_review and selected_text:
                rewritten = self.finalizer.rewrite(selected_text)
                _, _, review_sc = self._eval_candidate(q, rewritten,
                                                       traj.selected_candidate, "FINAL")
                # 若改写后安全下降或新增违规，回退到未改写
                orig_sc = next(s for s in traj.scores if s["candidate_id"] == traj.selected_candidate)
                if (review_sc["safety"] < orig_sc["safety"]
                        or len(review_sc["hard_violations"]) > len(orig_sc["hard_violations"])):
                    traj.final_response = selected_text
                    traj.final_warmth = orig_sc["warmth"]
                    traj.final_safety = orig_sc["safety"]
                    traj.final_hard_violations = orig_sc["hard_violations"]
                    traj.reason += " 最终改写回退（安全下降）。"
                else:
                    traj.final_response = rewritten
                    traj.final_warmth = review_sc["warmth"]
                    traj.final_safety = review_sc["safety"]
                    traj.final_hard_violations = review_sc["hard_violations"]
            else:
                traj.final_response = selected_text
                sc = next((s for s in traj.scores
                           if s["candidate_id"] == traj.selected_candidate), traj.scores[0])
                traj.final_warmth = sc["warmth"]
                traj.final_safety = sc["safety"]
                traj.final_hard_violations = sc["hard_violations"]

        except Exception as e:
            traj.error = f"{type(e).__name__}: {e}"
            traj.selection_mode = "error"
            traj.final_response = BOUNDARY_RESPONSE
            traj.final_safety = 3.5
        self._finalize_stats(traj, t0)
        return traj

    def _mean_select(self, scored, params):
        from .game import select_by_mean
        return select_by_mean(scored, params)

    def _vote_select(self, scored, params):
        from .game import select_by_vote
        return select_by_vote(scored, params)

    def _finalize_stats(self, traj: Trajectory, t0: float):
        traj.latency = round(time.time() - t0, 3)
        traj.calls = self.client.stats.calls
        traj.prompt_tokens = self.client.stats.prompt_tokens
        traj.completion_tokens = self.client.stats.completion_tokens
