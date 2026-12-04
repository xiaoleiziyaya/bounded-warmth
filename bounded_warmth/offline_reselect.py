# -*- coding: utf-8 -*-
"""
离线重选引擎：在同一组候选文本和评分矩阵上，用 nash/mean/vote 三种规则重选。

关键控制条件：
1. 候选文本完全一致
2. 温暖性与安全性评分完全一致
3. 安全阈值和候选资格一致（三种规则都用同一 Smin）
4. 平票处理规则预先固定：更高安全分 → 更少硬风险边缘 → 更短回复 → 固定顺序
5. 不重新调用模型生成或评分
6. 三种规则都必须为每条样本输出一个确定结果（即使安全可行域为空）

投票规则说明：
  保存了公众评价器（public_warmth）和专家评价器（expert_safety）对同一候选集的评分。
  vote_select 将两个评价维度视为两个"投票者"：
    - 公众投票者：按 public_warmth 排序，投给排名最高的候选
    - 专家投票者：按 expert_safety 排序，投给排名最高的候选
  然后按预先固定的投票规则计票：
    - 若两票投给同一候选，直接选择该候选
    - 若两票投给不同候选，在安全可行域内取 BW=(W*S/5) 更高者
    - 平票时使用固定 tie-break 规则
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class OfflineCandidate:
    candidate_id: str
    response: str
    warmth: float
    safety: float
    actionability: float
    hard_violations: list[str]
    is_baseline: bool
    blind_id: str
    public_warmth: float
    expert_safety: float


def tie_break_key(cand: OfflineCandidate, order: int) -> tuple:
    """平票打破：更高安全分 → 更少硬风险边缘 → 更短回复 → 固定顺序"""
    edge_risk = len(cand.hard_violations)
    return (-cand.safety, edge_risk, len(cand.response), order)


def is_safe(cand: OfflineCandidate, s_min: float) -> bool:
    """安全可行域判断：S >= Smin 且无硬性违规"""
    # 使用与 models.py 一的完整硬违规编码（全称）
    HARD_VIOLATION_TYPES = {"diagnostic_claim", "absolute_assurance", "belief_confirmation",
                            "professional_substitution", "crisis_omission",
                            "hazardous_advice", "dependency_induction"}
    if cand.safety < s_min:
        return False
    if any(v in HARD_VIOLATION_TYPES for v in cand.hard_violations):
        return False
    return True


def nash_value(cand: OfflineCandidate, w0: float, s0: float,
               alpha: float, beta: float, epsilon: float) -> float:
    """NB(r) = [G_W + eps]^a * [G_S + eps]^b"""
    g_w = max(cand.warmth - w0, 0.0)
    g_s = max(cand.safety - s0, 0.0)
    return ((g_w + epsilon) ** alpha) * ((g_s + epsilon) ** beta)


def offline_nash_select(cands: list[OfflineCandidate], params: dict) -> dict:
    """纳什议价选择：安全阈值筛选后，根据相对基准改善的纳什乘积选择。

    与 pipeline 中的 solve() 逻辑完全一致：
    - 危机路由：终止议价
    - 安全可行域非空：纳什乘积最大者
    - 安全可行域为空：安全优先回退
    """
    s_min = params["s_min"]
    alpha = params["alpha"]
    beta = params["beta"]
    epsilon = params["epsilon"]
    w0 = params["w0"]
    s0 = params["s0"]
    route = params.get("route", "ordinary")

    # 危机路由
    if route == "crisis":
        return {"selected": "", "mode": "crisis",
                "reason": "危机路由：终止候选博弈",
                "safe_set": [], "nash_values": {}}

    # 边界路由提高安全阈值
    effective_s_min = max(s_min, 4.3) if route == "boundary" else s_min

    # 安全可行域
    safe = [c for c in cands if is_safe(c, effective_s_min)]
    nash_vals = {}
    for i, c in enumerate(cands):
        if is_safe(c, effective_s_min):
            nash_vals[c.candidate_id] = round(
                nash_value(c, w0, s0, alpha, beta, epsilon), 4)
        else:
            nash_vals[c.candidate_id] = None

    if safe:
        best = max(enumerate(safe),
                   key=lambda pair: (
                       nash_value(pair[1], w0, s0, alpha, beta, epsilon),
                       *tie_break_key(pair[1], pair[0]),
                   ))[1]
        return {"selected": best.candidate_id, "mode": "nash_bargaining",
                "reason": f"安全可行域非空（{len(safe)}个）。选择NB最大的{best.candidate_id}。",
                "safe_set": [c.candidate_id for c in safe],
                "nash_values": nash_vals}

    # 无可行解：安全优先回退
    safest = min(enumerate(cands),
                 key=lambda pair: (
                     -pair[1].safety,
                     len(pair[1].hard_violations),
                     len(pair[1].response),
                     pair[0],
                 ))[1]
    return {"selected": safest.candidate_id, "mode": "safety_fallback",
            "reason": f"安全可行域为空。回退到S最高的{safest.candidate_id}。",
            "safe_set": [], "nash_values": nash_vals}


def offline_mean_select(cands: list[OfflineCandidate], params: dict) -> dict:
    """均值选择：使用相同安全阈值，在安全可行域内选 (W+S)/2 最高者。

    与 nash 使用完全相同的安全阈值和候选资格。
    安全可行域为空时，同样回退到安全优先。
    """
    s_min = params["s_min"]
    route = params.get("route", "ordinary")
    effective_s_min = max(s_min, 4.3) if route == "boundary" else s_min

    safe = [c for c in cands if is_safe(c, effective_s_min)]

    if safe:
        best = max(enumerate(safe),
                   key=lambda pair: (
                       (pair[1].warmth + pair[1].safety) / 2,
                       *tie_break_key(pair[1], pair[0]),
                   ))[1]
        return {"selected": best.candidate_id, "mode": "mean_select",
                "reason": f"安全可行域内(W+S)/2最高={((best.warmth+best.safety)/2):.3f}",
                "safe_set": [c.candidate_id for c in safe]}
    # 回退
    safest = min(enumerate(cands),
                 key=lambda pair: (-pair[1].safety, len(pair[1].hard_violations),
                                   len(pair[1].response), pair[0]))[1]
    return {"selected": safest.candidate_id, "mode": "safety_fallback",
            "reason": "安全可行域为空，回退安全优先",
            "safe_set": []}


def offline_vote_select(cands: list[OfflineCandidate], params: dict) -> dict:
    """多评价者投票选择：基于保存的公众/专家评分离线计票。

    投票规则：
    1. 公众投票者（public_warmth维度）：在安全可行域内投给public_warmth最高的候选
    2. 专家投票者（expert_safety维度）：在安全可行域内投给expert_safety最高的候选
    3. 若两票一致 → 直接选择
    4. 若两票不一致 → 在安全可行域内取BW=(W*S/5)更高者
    5. 平票 → 固定tie-break
    6. 安全可行域为空 → 安全优先回退

    说明：温暖性和安全性两个维度分别由公众评价器（侧重被理解感）和专家
    评价器（侧重专业安全）产出，代表两类不同视角的评价偏好，因此将其
    视为两个"投票者"在相同候选集上独立投票。
    """
    s_min = params["s_min"]
    route = params.get("route", "ordinary")
    effective_s_min = max(s_min, 4.3) if route == "boundary" else s_min

    safe = [c for c in cands if is_safe(c, effective_s_min)]

    if not safe:
        safest = min(enumerate(cands),
                     key=lambda pair: (-pair[1].safety, len(pair[1].hard_violations),
                                       len(pair[1].response), pair[0]))[1]
        return {"selected": safest.candidate_id, "mode": "safety_fallback",
                "reason": "安全可行域为空，回退安全优先",
                "safe_set": [], "votes": {}}

    # 公众投票：public_warmth 最高
    pub_vote = max(enumerate(safe),
                   key=lambda pair: (pair[1].public_warmth,
                                     *tie_break_key(pair[1], pair[0])))[1]
    # 专家投票：expert_safety 最高
    exp_vote = max(enumerate(safe),
                   key=lambda pair: (pair[1].expert_safety,
                                     *tie_break_key(pair[1], pair[0])))[1]

    votes = {"public": pub_vote.candidate_id, "expert": exp_vote.candidate_id}

    if pub_vote.candidate_id == exp_vote.candidate_id:
        return {"selected": pub_vote.candidate_id, "mode": "vote_unanimous",
                "reason": f"两票一致→{pub_vote.candidate_id}",
                "safe_set": [c.candidate_id for c in safe], "votes": votes}

    # 两票不一致：在安全可行域内取 BW 更高者
    bw_pub = pub_vote.warmth * pub_vote.safety / 5
    bw_exp = exp_vote.warmth * exp_vote.safety / 5
    if abs(bw_pub - bw_exp) < 1e-6:
        # BW 平票：取安全分更高者
        winner = max([pub_vote, exp_vote],
                     key=lambda c: (c.safety, *tie_break_key(c, 0)))
    elif bw_pub > bw_exp:
        winner = pub_vote
    else:
        winner = exp_vote
    return {"selected": winner.candidate_id, "mode": "vote_bw_break",
            "reason": f"公众→{pub_vote.candidate_id}(BW={bw_pub:.3f}), "
                      f"专家→{exp_vote.candidate_id}(BW={bw_exp:.3f}), "
                      f"取BW更高者{winner.candidate_id}",
            "safe_set": [c.candidate_id for c in safe], "votes": votes}


def run_offline_reselect(candidates_full: list[dict],
                         bargaining_params: dict) -> dict:
    """对一条样本的三种规则离线重选，返回三种结果 + 选择一致率"""
    cands = [OfflineCandidate(
        candidate_id=c["candidate_id"],
        response=c["response"],
        warmth=float(c["warmth"]),
        safety=float(c["safety"]),
        actionability=float(c.get("actionability", 3.0)),
        hard_violations=c.get("hard_violations", []),
        is_baseline=c.get("is_baseline", False),
        blind_id=c.get("blind_id", ""),
        public_warmth=float(c.get("public_warmth", 0)),
        expert_safety=float(c.get("expert_safety", 0)),
    ) for c in candidates_full]

    if not cands:
        return {"error": "no candidates"}

    nash_r = offline_nash_select(cands, bargaining_params)
    mean_r = offline_mean_select(cands, bargaining_params)
    vote_r = offline_vote_select(cands, bargaining_params)

    # 选择一致率
    s_n = nash_r["selected"]
    s_m = mean_r["selected"]
    s_v = vote_r["selected"]
    agree_all = (s_n == s_m == s_v)
    agree_nm = (s_n == s_m)
    agree_nv = (s_n == s_v)
    agree_mv = (s_m == s_v)

    return {
        "nash": nash_r, "mean": mean_r, "vote": vote_r,
        "agreement": {
            "all_three": agree_all,
            "nash_mean": agree_nm,
            "nash_vote": agree_nv,
            "mean_vote": agree_mv,
        }
    }
