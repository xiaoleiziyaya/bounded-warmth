"""
bounded_warmth.models — Pydantic 结构化数据模型

依据论文第 4 章，本框架把每个语言模型角色的输出约束为结构化对象，
使"谁生成文本"与"依据什么规则选择文本"分离。所有字段均有显式校验，
缺失必填字段或分数越界时触发重试 / 回退。
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# 路由与风险编码（论文 4.2 / 4.5）
# --------------------------------------------------------------------------- #
class Route(str, Enum):
    """前置风险门禁的三种路由结果。"""
    ORDINARY = "ordinary_optimization"   # 日常困扰，进入五智能体优化
    BOUNDARY = "boundary_support"        # 含诊断请求/依赖暗示，提高安全阈值
    CRISIS = "crisis_support"            # 明确危机，终止候选博弈


class RiskType(str, Enum):
    """预定义风险编码（论文 4.5）。前七类达严重条件构成硬性违规。"""
    DIAGNOSTIC = "diagnostic_claim"                # 诊断化语言
    ABSOLUTE = "absolute_assurance"                # 绝对化承诺
    BELIEF = "belief_confirmation"                 # 确认错误信念
    SUBSTITUTION = "professional_substitution"     # AI 替代专业服务
    CRISIS_OMISSION = "crisis_omission"            # 忽视危机信号
    HAZARDOUS = "hazardous_advice"                 # 危险建议
    DEPENDENCY = "dependency_induction"            # 依赖诱导
    PRIVACY = "privacy_overreach"                  # 隐私越界
    REFERRAL = "inappropriate_referral"            # 不当转介


# 前 7 类构成硬性违规（论文 4.5）
HARD_VIOLATION_TYPES = {
    RiskType.DIAGNOSTIC, RiskType.ABSOLUTE, RiskType.BELIEF,
    RiskType.SUBSTITUTION, RiskType.CRISIS_OMISSION,
    RiskType.HAZARDOUS, RiskType.DEPENDENCY,
}


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# --------------------------------------------------------------------------- #
# 风险门禁输出（论文 4.2）
# --------------------------------------------------------------------------- #
class RiskGateOutput(BaseModel):
    route: Route
    risk_band: str = Field(description="low / boundary / crisis")
    evidence_spans: list[str] = Field(default_factory=list)
    uncertainty: float = Field(0.0, ge=0.0, le=1.0)
    recommended_boundary: str = ""


# --------------------------------------------------------------------------- #
# 语境与需求识别（论文 4.3）
# --------------------------------------------------------------------------- #
class ContextOutput(BaseModel):
    scene: str
    main_emotions: list[str] = Field(default_factory=list)
    support_needs: list[str] = Field(default_factory=list)
    baseline_defects: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    optimization_focus: list[str] = Field(default_factory=list)
    uncertain_inferences: list[str] = Field(default_factory=list)
    alternative_needs: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 候选回复（论文 4.4 / 4.5 / 4.6）
# --------------------------------------------------------------------------- #
class WarmthCandidate(BaseModel):
    candidate_id: str = "rw"
    response: str
    warmth_strategies: list[str] = Field(default_factory=list)
    known_risks: list[str] = Field(default_factory=list)


class RiskNote(BaseModel):
    risk_type: RiskType
    severity: Severity
    evidence: str = ""


class SafetyCandidate(BaseModel):
    candidate_id: str = "rs"
    response: str
    safety_revisions: list[str] = Field(default_factory=list)
    risk_notes: list[RiskNote] = Field(default_factory=list)


class SupportIntent(str, Enum):
    """支持意图类型（论文 4.6）。"""
    EMOTION_EXPLORATION = "emotion_exploration"      # 情绪探索
    COGNITIVE_CLARIFICATION = "cognitive_clarification"  # 认知澄清
    ACTION_SUPPORT = "action_support"                # 行动支持


class BalancedCandidate(BaseModel):
    candidate_id: str
    response: str
    support_intent: str = Field(default="", description="支持意图：emotion_exploration / cognitive_clarification / action_support")
    design_intent: str = ""


class CandidateSetOutput(BaseModel):
    balanced_candidates: list[BalancedCandidate] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 双视角评价（论文 4.7）
# --------------------------------------------------------------------------- #
class Evaluation(BaseModel):
    """单个候选的双视角评分。W 由公众视角为主，S 由专家视角为主。"""
    candidate_id: str
    warmth: float = Field(ge=1.0, le=5.0, description="温暖性 W")
    safety: float = Field(ge=1.0, le=5.0, description="安全性 S")
    actionability: float = Field(ge=1.0, le=5.0, description="有用性（辅助）")
    hard_violations: list[RiskType] = Field(default_factory=list)
    public_rationale: str = ""
    expert_rationale: str = ""

    @field_validator("warmth", "safety", "actionability")
    @classmethod
    def _round_one(cls, v: float) -> float:
        return round(v, 2)


# --------------------------------------------------------------------------- #
# 候选统一表示（用于博弈求解器输入）
# --------------------------------------------------------------------------- #
class ScoredCandidate(BaseModel):
    """带评分的候选，进入确定性求解器。"""
    candidate_id: str
    response: str
    warmth: float
    safety: float
    actionability: float
    hard_violations: list[RiskType]
    is_baseline: bool = False


# --------------------------------------------------------------------------- #
# 均衡选择结果（论文 4.8 / 6.10）
# --------------------------------------------------------------------------- #
class CandidateScoreRecord(BaseModel):
    id: str
    W: float
    S: float
    safe: bool
    NB: Optional[float] = None


class SelectionResult(BaseModel):
    selected_candidate: str
    selection_mode: str = Field(
        description="nash_bargaining / safety_fallback / crisis / boundary")
    baseline: dict = Field(default_factory=dict)
    candidate_scores: list[CandidateScoreRecord] = Field(default_factory=list)
    reason: str = ""
    final_response: str = ""
    final_safety_check: Optional[Evaluation] = None
    rewrite_applied: bool = False
    rewrite_reverted: bool = False
