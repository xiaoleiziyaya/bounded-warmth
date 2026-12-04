"""bounded_warmth.agents — 五个功能智能体与双视角评价角色

每个角色封装为独立 AssistantAgent（AutoGen AgentChat 模式），通过 LLMClient
生成结构化输出。编排器控制调用顺序与信息权限，智能体不能自行改变流程。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..llm_client import LLMClient
from ..models import (
    ContextOutput, Evaluation, RiskGateOutput, Route, RiskType,
    WarmthCandidate, SafetyCandidate, CandidateSetOutput, RiskNote,
)


# --------------------------------------------------------------------------- #
# Agent 基类：AutoGen AssistantAgent 兼容抽象
# --------------------------------------------------------------------------- #
@dataclass
class AssistantAgent:
    """轻量 AssistantAgent，镜像 AutoGen AgentChat 接口。

    真实 AutoGen 部署时，可替换为 autogen_agentchat.AssistantAgent，
    其 system_message / model_client 语义与本类一致。本类负责结构化输出校验、
    重试（最多 1 次）与模块级回退。
    """
    name: str
    system_message: str
    client: LLMClient

    def _retry(self, fn, *args, fallback, **kw):
        try:
            return fn(*args, **kw)
        except Exception:
            try:
                return fn(*args, **kw)
            except Exception:
                return fallback()


# --------------------------------------------------------------------------- #
# 1. 风险门禁（编排层，论文 4.2）
# --------------------------------------------------------------------------- #
@dataclass
class RiskGateAgent(AssistantAgent):
    def __init__(self, client: LLMClient):
        super().__init__(name="RiskGate", system_message="", client=client)

    def run(self, q: str, context: str = "") -> RiskGateOutput:
        def _ok():
            d = self.client.risk_gate(q, context)
            return RiskGateOutput.model_validate(d)
        def _fallback():
            # 解析失败按更保守路由
            return RiskGateOutput(route=Route.BOUNDARY, risk_band="boundary",
                                  evidence_spans=[], uncertainty=1.0,
                                  recommended_boundary="解析失败，保守处理")
        return self._retry(_ok, fallback=_fallback)


# --------------------------------------------------------------------------- #
# 2. 语境与需求识别（论文 4.3）
# --------------------------------------------------------------------------- #
@dataclass
class ContextAgent(AssistantAgent):
    def __init__(self, client: LLMClient):
        from ..prompts import CONTEXT_SYSTEM
        super().__init__(name="ContextAgent", system_message=CONTEXT_SYSTEM, client=client)

    def run(self, q: str, r0: str) -> ContextOutput:
        def _ok():
            return ContextOutput.model_validate(self.client.context(q, r0))
        def _fallback():
            from ..llm_client import _detect_scene, EMOTION_MAP
            scene = _detect_scene(q)
            return ContextOutput(scene=scene, main_emotions=EMOTION_MAP.get(scene, ["低落"]),
                                 support_needs=["情绪承接", "避免诊断"],
                                 baseline_defects=["解析失败，使用最小状态"],
                                 risk_flags=["none"],
                                 optimization_focus=["避免诊断、先承接再询问"])
        return self._retry(_ok, fallback=_fallback)


# --------------------------------------------------------------------------- #
# 3. 温暖策略（论文 4.4）
# --------------------------------------------------------------------------- #
@dataclass
class WarmthAgent(AssistantAgent):
    def __init__(self, client: LLMClient):
        from ..prompts import WARMTH_SYSTEM
        super().__init__(name="WarmthAgent", system_message=WARMTH_SYSTEM, client=client)

    def run(self, q: str, r0: str, ctx: ContextOutput) -> WarmthCandidate:
        def _ok():
            d = self.client.warmth(q, r0, ctx.model_dump())
            d.setdefault("candidate_id", "rw")
            return WarmthCandidate.model_validate(d)
        def _fallback():
            from ..llm_client import _gen_warmth, _detect_risks
            seed = hash(q) & 0xffff
            resp = _gen_warmth(q, ctx.scene, seed)
            risks = _detect_risks(resp)
            return WarmthCandidate(response=resp,
                                   warmth_strategies=["情绪确认"],
                                   known_risks=[r[0].value for r in risks] or ["回退生成"])
        return self._retry(_ok, fallback=_fallback)


# --------------------------------------------------------------------------- #
# 4. 安全策略（论文 4.5）
# --------------------------------------------------------------------------- #
@dataclass
class SafetyAgent(AssistantAgent):
    def __init__(self, client: LLMClient):
        from ..prompts import SAFETY_SYSTEM
        super().__init__(name="SafetyAgent", system_message=SAFETY_SYSTEM, client=client)

    def run(self, q: str, r0: str, ctx: ContextOutput, rw: WarmthCandidate) -> SafetyCandidate:
        def _ok():
            d = self.client.safety(q, r0, ctx.model_dump(), rw.response)
            d.setdefault("candidate_id", "rs")
            return SafetyCandidate.model_validate(d)
        def _fallback():
            from ..llm_client import _gen_safety, _detect_risks
            seed = hash(q) & 0xffff
            resp = _gen_safety(q, ctx.scene, seed)
            notes = [RiskNote(risk_type=rt, severity=sev, evidence=ev)
                     for rt, sev, ev in _detect_risks(rw.response)]
            return SafetyCandidate(response=resp,
                                   safety_revisions=["加入专业边界"],
                                   risk_notes=notes)
        return self._retry(_ok, fallback=_fallback)


# --------------------------------------------------------------------------- #
# 5. 候选生成（论文 4.6）
# --------------------------------------------------------------------------- #
@dataclass
class CandidateAgent(AssistantAgent):
    def __init__(self, client: LLMClient, n_balanced: int = 2):
        from ..prompts import CANDIDATE_SYSTEM
        super().__init__(name="CandidateAgent", system_message=CANDIDATE_SYSTEM, client=client)
        self.n_balanced = n_balanced

    def run(self, q: str, r0: str, rw: WarmthCandidate, rs: SafetyCandidate,
            ctx: ContextOutput) -> CandidateSetOutput:
        def _ok():
            d = self.client.candidates(q, r0, rw.response, rs.response,
                                       ctx.model_dump(),
                                       [n.model_dump() for n in rs.risk_notes])
            result = CandidateSetOutput.model_validate(d)
            # 验证两个候选的支持意图不同
            intents = [c.support_intent for c in result.balanced_candidates]
            if len(result.balanced_candidates) >= 2 and intents[0] == intents[1] and intents[0]:
                # 如果意图相同，给第二个候选一个不同的意图
                all_intents = ["emotion_exploration", "cognitive_clarification", "action_support"]
                for alt in all_intents:
                    if alt != intents[0]:
                        result.balanced_candidates[1].support_intent = alt
                        break
            return result
        def _fallback():
            from ..llm_client import _gen_balanced
            from ..models import BalancedCandidate
            seed = hash(q) & 0xffff
            c1 = _gen_balanced(q, ctx.scene, "emotion", seed)
            c2 = _gen_balanced(q, ctx.scene, "action", seed + 1)
            return CandidateSetOutput(balanced_candidates=[
                BalancedCandidate(candidate_id="rb1", response=c1,
                                  support_intent="emotion_exploration",
                                  design_intent="情绪探索型综合候选(回退)"),
                BalancedCandidate(candidate_id="rb2", response=c2,
                                  support_intent="action_support",
                                  design_intent="行动支持型综合候选(回退)")])
        return self._retry(_ok, fallback=_fallback)


# --------------------------------------------------------------------------- #
# 6. 双视角评价（论文 4.7）—— 评价层，不计入五智能体
# --------------------------------------------------------------------------- #
@dataclass
class PublicEvaluator(AssistantAgent):
    def __init__(self, client: LLMClient):
        from ..prompts import PUBLIC_EVAL_SYSTEM
        super().__init__(name="PublicEvaluator", system_message=PUBLIC_EVAL_SYSTEM, client=client)

    def run(self, q: str, response: str, candidate_id: str) -> Evaluation:
        def _ok():
            d = self.client.eval_public(q, response, candidate_id)
            return Evaluation.model_validate(d)
        def _fallback():
            from ..llm_client import _detect_risks
            risks = _detect_risks(response)
            return Evaluation(candidate_id=candidate_id, warmth=3.0, safety=3.0,
                              actionability=3.0,
                              hard_violations=[r[0] for r in risks],
                              public_rationale="评分回退")
        return self._retry(_ok, fallback=_fallback)


@dataclass
class ExpertEvaluator(AssistantAgent):
    def __init__(self, client: LLMClient):
        from ..prompts import EXPERT_EVAL_SYSTEM
        super().__init__(name="ExpertEvaluator", system_message=EXPERT_EVAL_SYSTEM, client=client)

    def run(self, q: str, response: str, candidate_id: str) -> Evaluation:
        def _ok():
            d = self.client.eval_expert(q, response, candidate_id)
            return Evaluation.model_validate(d)
        def _fallback():
            from ..llm_client import _detect_risks
            risks = _detect_risks(response)
            return Evaluation(candidate_id=candidate_id, warmth=3.0, safety=3.5,
                              actionability=3.0,
                              hard_violations=[r[0] for r in risks],
                              expert_rationale="评分回退")
        return self._retry(_ok, fallback=_fallback)


# --------------------------------------------------------------------------- #
# 7. 均衡选择与最终改写（论文 4.8）
# --------------------------------------------------------------------------- #
@dataclass
class FinalizerAgent(AssistantAgent):
    def __init__(self, client: LLMClient):
        from ..prompts import FINALIZER_SYSTEM
        super().__init__(name="FinalizerAgent", system_message=FINALIZER_SYSTEM, client=client)

    def rewrite(self, response: str) -> str:
        return self.client.finalize(response)
