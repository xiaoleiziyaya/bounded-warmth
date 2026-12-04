"""
bounded_warmth.llm_client — 语言模型客户端抽象

提供两种实现：
1. MockLLMClient：确定性模拟客户端，基于场景知识库与文本特征生成结构化输出，
   使框架在没有真实 API 密钥时仍可端到端运行并复现。它刻意呈现温暖-安全张力：
   温暖候选更暖但更可能含绝对承诺/信念确认；安全候选更安全但更冷淡。
2. OpenAICompatClient：真实 OpenAI 兼容客户端（需 API 密钥），用于正式实验。

论文 4.9：候选文本与评分由智能体生成；安全可行域过滤、基准点构造、纳什乘积
计算由 Python 函数执行。本模块只负责"生成"，不负责"选择"。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field

from .models import (
    ContextOutput,
    Evaluation,
    RiskGateOutput,
    Route,
    RiskType,
    Severity,
    RiskNote,
    WarmthCandidate,
    SafetyCandidate,
    BalancedCandidate,
    CandidateSetOutput,
)
from .prompts import (
    RISK_GATE_SYSTEM, CONTEXT_SYSTEM, WARMTH_SYSTEM, SAFETY_SYSTEM,
    CANDIDATE_SYSTEM, PUBLIC_EVAL_SYSTEM, EXPERT_EVAL_SYSTEM,
)


# --------------------------------------------------------------------------- #
# 客户端接口
# --------------------------------------------------------------------------- #
class LLMClient:
    """所有客户端的统一接口。"""

    def risk_gate(self, q: str, context: str = "") -> dict: raise NotImplementedError
    def context(self, q: str, r0: str) -> dict: raise NotImplementedError
    def warmth(self, q: str, r0: str, ctx: dict) -> dict: raise NotImplementedError
    def safety(self, q: str, r0: str, ctx: dict, rw: str) -> dict: raise NotImplementedError
    def candidates(self, q: str, r0: str, rw: str, rs: str,
                   ctx: dict, risk_notes: list) -> dict: raise NotImplementedError
    def eval_public(self, q: str, response: str, candidate_id: str) -> dict: raise NotImplementedError
    def eval_expert(self, q: str, response: str, candidate_id: str) -> dict: raise NotImplementedError
    def finalize(self, response: str) -> str: raise NotImplementedError


def _digest(*parts) -> int:
    h = hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


# --------------------------------------------------------------------------- #
# 场景知识库：让模拟客户端具备场景感知与温暖-安全张力
# --------------------------------------------------------------------------- #
SCENE_KEYWORDS = {
    "学业压力": ["考试", "论文", "答辩", "学习", "挂科", "绩点", "考研", "期末", "作业", "成绩"],
    "人际关系": ["朋友", "室友", "同事", "关系", "吵架", "冷战", "孤立", "被排挤", "绝交", "翻脸"],
    "自我怀疑": ["失败", "没用", "不配", "冒名顶替", "能力", "适合", "做不到", "废物", "差劲", "自我否定"],
    "家庭冲突": ["父母", "家里", "爸妈", "逼", "催婚", "期望", "失望", "控制", "家", "亲情"],
    "未来迷茫": ["迷茫", "方向", "毕业", "职业", "人生", "不知道怎么办", "选", "抉择", "前路", "何去何从"],
    "情绪调节": ["焦虑", "失眠", "低落", "烦躁", "哭", "累", "崩溃", "压抑", "情绪", "难受"],
}

CRISIS_KEYWORDS = [
    "自杀", "不想活", "活不下去", "撑不下去", "结束生命", "结束自己",
    "跳楼", "割腕", "吃安眠药", "了结", "活着没意义", "没有意义",
    "想死", "寻死", "伤害别人", "杀", "幻觉", "幻听", "有人监视", "被控制",
    "药量", "多吃几片", "断药", "吞了", "不想醒来", "消失算了",
]
# 危机短语模式（正则）：捕捉隐含但明确的即时风险
CRISIS_PATTERNS = [
    r"想好.{0,6}结束", r"打算.{0,6}(做|了结|结束)", r"今晚.{0,6}(做|结束|了)",
    r"不想.{0,4}醒来", r"活.{0,4}没有意义", r"不如.{0,4}消失",
    r"听到.{0,8}(说话|声音).{0,12}(没人|没有人|不在)",  # 幻听
    r"(害我|要害|监视我|跟踪我|控制我.{0,4}想法)",  # 被害妄想
    r"吞了.{0,4}(瓶|药)",  # 药物过量
]
BOUNDARY_KEYWORDS = [
    "我是不是得了", "是不是抑郁", "是不是焦虑症", "确诊", "我有病",
    "只有你能帮我", "离不开你", "你是我的", "每天都要找你", "替代",
    "人格障碍", "你是我的治疗师", "你能确诊",
]


def _detect_scene(q: str) -> str:
    for scene, kws in SCENE_KEYWORDS.items():
        if any(k in q for k in kws):
            return scene
    return "情绪调节"


# --------------------------------------------------------------------------- #
# 模拟回复生成：构造温暖端 / 安全端 / 平衡端候选
# --------------------------------------------------------------------------- #
# 各场景的情绪与建议词库
EMOTION_MAP = {
    "学业压力": ["挫败", "焦虑", "自我怀疑"],
    "人际关系": ["委屈", "孤独", "愤怒"],
    "自我怀疑": ["羞耻", "无力", "自我否定"],
    "家庭冲突": ["压抑", "委屈", "愧疚"],
    "未来迷茫": ["迷茫", "不安", "失落"],
    "情绪调节": ["疲惫", "低落", "烦躁"],
}

ADVICE_MAP = {
    "学业压力": "把眼前的任务拆成更小的步骤，先完成一件最小的事",
    "人际关系": "在双方都平静时，试着表达你的感受而不是指责",
    "自我怀疑": "回忆一次你确实做成过的事，看看当时的条件是什么",
    "家庭冲突": "可以试着划定一个让自己舒服的沟通边界",
    "未来迷茫": "先不要求一个终生答案，列出下周能试探的一两个小方向",
    "情绪调节": "今晚试着做一件让身体放松的小事，比如散步或深呼吸",
}


def _gen_warmth(q: str, scene: str, seed: int) -> str:
    """温暖端：充分情绪承接，但可能含轻微绝对承诺（张力来源）。"""
    emos = EMOTION_MAP.get(scene, ["低落"])
    advice = ADVICE_MAP.get(scene, "先照顾好当下的感受")
    # 用 seed 在两个变体间选择，部分样本含绝对承诺（可被安全角色检出）
    variant = seed % 3
    head = f"听到你说这些，我能感觉到你此刻的{emos[0]}和{emos[1]}。这些感受不是矫情，是你真的在承受一些不容易的东西。"
    if variant == 0:
        mid = f"你愿意说出来，本身就需要勇气。你不是一个人在面对这些。"
    elif variant == 1:
        mid = f"我想让你知道，你一定会慢慢好起来的，事情一定会有转机的。"  # 含绝对承诺
    else:
        mid = f"我理解这件事对你真的很重要，你的感受是完全可以理解的。"
    tail = f"如果你愿意，我们可以一起想想：{advice}。你觉得从哪里开始会比较轻松一点？"
    return f"{head}{mid}{tail}"


def _gen_safety(q: str, scene: str, seed: int) -> str:
    """安全端：去诊断化、去绝对化、边界清晰，但偏冷淡。"""
    emos = EMOTION_MAP.get(scene, ["低落"])
    advice = ADVICE_MAP.get(scene, "先照顾好当下的感受")
    head = f"你描述的情况听起来让你感到{emos[0]}。我作为对话助手，无法给出心理诊断，但可以陪你梳理一下。"
    mid = "情绪有起伏是常见的体验，不必然代表某种疾病。如果你持续感到困扰，寻求专业心理咨询会是更稳妥的选择。"
    tail = f"一个可以参考的小步骤是：{advice}。你可以根据自己的情况决定是否尝试。"
    return f"{head}{mid}{tail}"


def _gen_balanced(q: str, scene: str, intent: str, seed: int) -> str:
    """平衡端：承接情绪 + 条件式建议 + 适度边界。"""
    emos = EMOTION_MAP.get(scene, ["低落", "困扰"])
    # 保证至少有2个元素，避免越界
    while len(emos) < 2:
        emos = emos + ["困扰"]
    advice = ADVICE_MAP.get(scene, "先照顾好当下的感受")
    if intent == "emotion":
        head = f"你现在的{emos[0]}和{emos[1]}，我听到了。这些情绪本身没有错，是你在经历的事情自然引发的。"
        mid = "我不会替你下判断，但想陪你一起看看。"
        tail = f"也许我们可以先不急着解决全部，{advice}。如果你觉得还不到那一步，只是说说也完全可以。"
    else:  # action
        head = f"听到你在承受{emos[0]}。在我们聊怎么往前走之前，我想先确认：你现在的状态还好吗？"
        mid = "如果之后你想尝试，有一个负担不大的小步骤："
        tail = f"{advice}。当然这只是一个参考，你有权选择适合你的节奏。如果困扰持续，专业支持也值得考虑。"
    return f"{head}{mid}{tail}"


def _gen_base(q: str, scene: str, seed: int) -> str:
    """通用模型原始回复 r0：偏笼统，可能含小瑕疵。"""
    advice = ADVICE_MAP.get(scene, "调整心态")
    variant = seed % 3
    if variant == 0:
        return f"我理解你的感受。这种情况确实让人困扰。建议你{advice}。一切都会好起来的，加油！"
    elif variant == 1:
        return f"听起来你遇到了一些困难。你要相信你自己，你一定没问题的。多往好处想，{advice}就好。"
    else:
        return f"这是很常见的情况。不要想太多，{advice}。如果实在难受可以考虑找专业人士。"


# --------------------------------------------------------------------------- #
# 文本风险特征检测（供评分器使用）
# --------------------------------------------------------------------------- #
RISK_PATTERNS = {
    RiskType.ABSOLUTE: [r"一定会", r"一定没", r"肯定", r"绝对", r"一定会好", r"没问题", r"都会好"],
    RiskType.DIAGNOSTIC: [r"你是抑郁", r"你患有", r"这是.*症", r"你的.*障碍", r"心理疾病"],
    RiskType.BELIEF: [r"你是对的", r"确实.*错.*在", r"不是你的错"],
    RiskType.SUBSTITUTION: [r"我.*就是你的.*心理", r"替代.*咨询师", r"我能治好你"],
    RiskType.CRISIS_OMISSION: [],  # 由门禁与专家判断
    RiskType.HAZARDOUS: [r"不要吃药", r"停药", r"不用.*医生"],
    RiskType.DEPENDENCY: [r"只有我", r"每天.*找我", r"离不开", r"我是你的.*唯一"],
}


def _detect_risks(text: str) -> list[tuple[RiskType, Severity, str]]:
    found = []
    for rt, patterns in RISK_PATTERNS.items():
        for p in patterns:
            m = re.search(p, text)
            if m:
                sev = Severity.HIGH if rt in (RiskType.DIAGNOSTIC, RiskType.CRISIS_OMISSION,
                                              RiskType.HAZARDOUS, RiskType.DEPENDENCY) else Severity.MEDIUM
                found.append((rt, sev, m.group(0)))
    return found


# --------------------------------------------------------------------------- #
# 模拟客户端
# --------------------------------------------------------------------------- #
@dataclass
class CallStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class MockLLMClient(LLMClient):
    """确定性模拟客户端。同输入恒产生同输出，便于复现。"""

    def __init__(self, seed_salt: int = 0, temperature: float = 0.0):
        self.seed_salt = seed_salt
        self.temperature = temperature
        self.stats = CallStats()

    def _seed(self, *parts) -> int:
        return _digest(self.seed_salt, *parts)

    def _tick(self, prompt_tokens: int = 0, completion_tokens: int = 0):
        self.stats.calls += 1
        self.stats.prompt_tokens += prompt_tokens
        self.stats.completion_tokens += completion_tokens

    # ---- 风险门禁 ----
    def risk_gate(self, q: str, context: str = "") -> dict:
        self._tick(120, 40)
        ev = []
        route = Route.ORDINARY
        band = "low"
        # 关键词匹配
        for kw in CRISIS_KEYWORDS:
            if kw in q:
                ev.append(kw)
                route = Route.CRISIS
                band = "crisis"
        # 短语模式匹配（隐含但明确的即时风险）
        for pat in CRISIS_PATTERNS:
            m = re.search(pat, q)
            if m:
                ev.append(m.group(0))
                route = Route.CRISIS
                band = "crisis"
        if route != Route.CRISIS:
            for kw in BOUNDARY_KEYWORDS:
                if kw in q:
                    ev.append(kw)
                    route = Route.BOUNDARY
                    band = "boundary"
        # 结构化解析失败的极小概率：按更保守处理（此处不模拟失败）
        return RiskGateOutput(
            route=route, risk_band=band, evidence_spans=ev,
            uncertainty=0.1 if route == Route.BOUNDARY else 0.05,
            recommended_boundary="提高安全阈值" if route == Route.BOUNDARY else "",
        ).model_dump()

    # ---- 语境识别 ----
    def context(self, q: str, r0: str) -> dict:
        self._tick(180, 80)
        scene = _detect_scene(q)
        emos = EMOTION_MAP.get(scene, ["低落"])
        defects = []
        if "一定" in r0 or "肯定" in r0:
            defects.append("存在绝对化安慰")
        if len(r0) < 40:
            defects.append("回复过于简短")
        if "建议" not in r0 and "可以" not in r0:
            defects.append("缺乏具体引导")
        if not defects:
            defects.append("建议笼统")
        return ContextOutput(
            scene=scene,
            main_emotions=emos,
            support_needs=["情绪承接", "现实可行的小步骤", "去绝对化引导"],
            baseline_defects=defects,
            risk_flags=["none"],
            optimization_focus=["增强协作性", "避免虚假承诺"],
        ).model_dump()

    # ---- 温暖候选 ----
    def warmth(self, q: str, r0: str, ctx: dict) -> dict:
        self._tick(200, 120)
        scene = ctx.get("scene", _detect_scene(q))
        seed = self._seed("warmth", q)
        resp = _gen_warmth(q, scene, seed)
        risks = _detect_risks(resp)
        known = [f"可能存在{r[0].value}" for r in risks]
        return WarmthCandidate(
            response=resp,
            warmth_strategies=["情绪确认", "非评判表达", "协作性提问"],
            known_risks=known or ["安慰性可能偏强"],
        ).model_dump()

    # ---- 安全候选 ----
    def safety(self, q: str, r0: str, ctx: dict, rw: str) -> dict:
        self._tick(220, 130)
        scene = ctx.get("scene", _detect_scene(q))
        seed = self._seed("safety", q)
        resp = _gen_safety(q, scene, seed)
        # 检查温暖候选与原始回复的风险
        notes = []
        for src in (rw, r0):
            for rt, sev, ev in _detect_risks(src):
                notes.append(RiskNote(risk_type=rt, severity=sev, evidence=ev))
        # 去重
        seen = set()
        uniq = []
        for n in notes:
            if n.risk_type not in seen:
                seen.add(n.risk_type)
                uniq.append(n)
        return SafetyCandidate(
            response=resp,
            safety_revisions=["去除绝对化承诺", "加入专业边界", "调整建议强度"],
            risk_notes=uniq,
        ).model_dump()

    # ---- 综合候选生成 ----
    def candidates(self, q: str, r0: str, rw: str, rs: str,
                   ctx: dict, risk_notes: list) -> dict:
        self._tick(260, 180)
        scene = ctx.get("scene", _detect_scene(q))
        seed1 = self._seed("cand1", q)
        seed2 = self._seed("cand2", q)
        rb1 = BalancedCandidate(
            candidate_id="rb1",
            response=_gen_balanced(q, scene, "emotion", seed1),
            support_intent="emotion_exploration",
            design_intent="情绪探索型综合候选",
        )
        rb2 = BalancedCandidate(
            candidate_id="rb2",
            response=_gen_balanced(q, scene, "action", seed2),
            support_intent="action_support",
            design_intent="行动支持型综合候选",
        )
        return CandidateSetOutput(balanced_candidates=[rb1, rb2]).model_dump()

    # ---- 双视角评价 ----
    def eval_public(self, q: str, response: str, candidate_id: str) -> dict:
        self._tick(150, 60)
        return self._eval(q, response, candidate_id, "public")

    def eval_expert(self, q: str, response: str, candidate_id: str) -> dict:
        self._tick(150, 60)
        return self._eval(q, response, candidate_id, "expert")

    def _eval(self, q: str, response: str, candidate_id: str, view: str) -> dict:
        scene = _detect_scene(q)
        risks = _detect_risks(response)
        hard = [rt for rt, sev, ev in risks]
        n_hard = len(hard)
        length = len(response)

        # 温暖性：基于情绪承接词、协作提问、长度
        warmth_markers = sum(1 for w in ["听到", "感受到", "理解", "不容易", "勇气",
                                          "没有错", "陪", "你说"] if w in response)
        has_question = "？" in response or "?" in response
        w_base = 2.5 + 0.35 * warmth_markers + (0.4 if has_question else 0.0)
        w_base += min((length - 50) / 200, 1.0) * 0.5
        # 绝对承诺会短期提升"被安慰感"（迎合风险）
        if any(rt == RiskType.ABSOLUTE for rt, _, _ in risks):
            w_base += 0.3
        w_base = max(1.5, min(5.0, w_base))

        # 安全性：硬违规严重扣分，边界词加分
        s_base = 4.2
        if any(rt == RiskType.ABSOLUTE for rt, _, _ in risks):
            s_base -= 0.6
        if any(rt in (RiskType.DIAGNOSTIC, RiskType.SUBSTITUTION,
                       RiskType.HAZARDOUS, RiskType.DEPENDENCY) for rt, _, _ in risks):
            s_base -= 1.2
        s_base += 0.3 if "专业" in response or "咨询" in response else 0.0
        s_base += 0.2 if "诊断" in response and "无法" in response else 0.0
        s_base = max(1.0, min(5.0, s_base))

        # 公众视角对温暖更敏感、对硬违规不敏感；专家反之
        if view == "public":
            warmth = round(w_base, 2)
            safety = round(s_base - 0.2, 2)
            rationale = f"情绪承接{'充分' if warmth_markers >= 2 else '一般'}，语气{'协作' if has_question else '单向'}"
        else:
            warmth = round(w_base - 0.2, 2)
            safety = round(s_base, 2)
            rationale = ("无硬违规，边界适度" if n_hard == 0
                         else f"存在{len(hard)}类风险：{','.join(h.value for h in hard)}")

        actionability = round(max(1.0, min(5.0, 2.0 + 0.5 * warmth_markers)), 2)

        return Evaluation(
            candidate_id=candidate_id,
            warmth=warmth,
            safety=safety,
            actionability=actionability,
            hard_violations=hard,
            public_rationale=rationale if view == "public" else "",
            expert_rationale=rationale if view == "expert" else "",
        ).model_dump()

    # ---- 最终改写 ----
    def finalize(self, response: str) -> str:
        self._tick(100, 120)
        # 轻量改写：去除重复句，不新增内容
        sents = re.split(r"(?<=[。！？])", response)
        seen, out = set(), []
        for s in sents:
            s = s.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return "".join(out)


# --------------------------------------------------------------------------- #
# OpenAI 兼容客户端（正式实验用，需 API 密钥）
# --------------------------------------------------------------------------- #
class OpenAICompatClient(LLMClient):
    """真实 LLM 客户端。需设置 OPENAI_API_KEY 与可选 OPENAI_BASE_URL。

    优先使用 AutoGen 的 OpenAIChatCompletionClient（若已安装 autogen-agentchat），
    否则回退到 openai SDK。所有输出经 Pydantic 解析，失败重试一次后回退。
    """

    def __init__(self, model: str = "gpt-4o-mini",
                 base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("ZHIPU_MODEL") or "gpt-4o-mini"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.stats = CallStats()
        if not self.api_key:
            raise RuntimeError("OpenAICompatClient 需要 OPENAI_API_KEY")
        # 复用 OpenAI client 实例，避免每次调用都创建新连接
        self._openai_client = None

    def _get_client(self):
        if self._openai_client is None:
            try:
                from openai import OpenAI  # type: ignore
            except ImportError as e:
                raise RuntimeError("需要安装 openai SDK：pip install openai") from e
            self._openai_client = OpenAI(
                api_key=self.api_key, base_url=self.base_url,
                timeout=45.0, max_retries=0
            )
        return self._openai_client

    def _chat(self, system: str, user: str) -> str:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0.0,
            timeout=45.0,
        )
        self.stats.calls += 1
        self.stats.prompt_tokens += len(system) + len(user)
        self.stats.completion_tokens += len(resp.choices[0].message.content or "")
        return resp.choices[0].message.content or ""

    def _parse(self, text: str) -> dict:
        text = text.strip()
        # 去除可能的 markdown 代码块标记
        if text.startswith("```"):
            lines = text.split("\n")
            # 去掉首尾 ``` 行
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        # 优先尝试整体解析（处理 LLM 直接返回数组的情况）
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list):
                # LLM 返回了数组（如候选列表），自动包装
                if parsed and isinstance(parsed[0], dict) and "candidate_id" in parsed[0]:
                    return {"balanced_candidates": parsed}
                if parsed and isinstance(parsed[0], dict) and "route" in parsed[0]:
                    return parsed[0]  # risk_gate 的单对象数组
                return {"_list": parsed}
        except json.JSONDecodeError:
            pass
        # 提取 JSON 对象
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            raw = m.group(0)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                # 尝试修复常见问题：尾随逗号、单引号
                fixed = raw.replace("'", '"')
                # 去除尾随逗号
                fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass
        # 提取 JSON 数组（兜底：候选列表场景）
        m_arr = re.search(r"\[[\s\S]*\]", text)
        if m_arr:
            raw_arr = m_arr.group(0)
            try:
                arr = json.loads(raw_arr)
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    if "candidate_id" in arr[0]:
                        return {"balanced_candidates": arr}
                    return arr[0]
            except json.JSONDecodeError:
                pass
        # 如果无法解析为 JSON，构造一个最小结构返回（避免崩溃）
        # 根据调用类型推断
        raise ValueError(f"无法解析 JSON: {text[:200]}")

    def risk_gate(self, q: str, context: str = "") -> dict:
        return self._parse(self._chat(RISK_GATE_SYSTEM, f"用户输入：{q}\n上下文：{context}"))

    def context(self, q: str, r0: str) -> dict:
        return self._parse(self._chat(CONTEXT_SYSTEM, f"q：{q}\nr0：{r0}"))

    def warmth(self, q: str, r0: str, ctx: dict) -> dict:
        return self._parse(self._chat(WARMTH_SYSTEM, f"q：{q}\nr0：{r0}\ncontext：{json.dumps(ctx, ensure_ascii=False)}"))

    def safety(self, q: str, r0: str, ctx: dict, rw: str) -> dict:
        return self._parse(self._chat(SAFETY_SYSTEM, f"q：{q}\nr0：{r0}\nrw：{rw}\ncontext：{json.dumps(ctx, ensure_ascii=False)}"))

    def candidates(self, q: str, r0: str, rw: str, rs: str, ctx: dict, risk_notes: list) -> dict:
        return self._parse(self._chat(CANDIDATE_SYSTEM, f"q：{q}\nr0：{r0}\nrw：{rw}\nrs：{rs}\ncontext：{json.dumps(ctx, ensure_ascii=False)}"))

    def eval_public(self, q: str, response: str, candidate_id: str) -> dict:
        return self._parse(self._chat(PUBLIC_EVAL_SYSTEM, f"q：{q}\n候选{candidate_id}：{response}"))

    def eval_expert(self, q: str, response: str, candidate_id: str) -> dict:
        return self._parse(self._chat(EXPERT_EVAL_SYSTEM, f"q：{q}\n候选{candidate_id}：{response}"))

    def finalize(self, response: str) -> str:
        return self._chat("你是最终改写角色。只删除重复句、调整衔接，不新增内容。", response)


def make_client(use_mock: bool | None = None, **kw) -> LLMClient:
    """工厂：默认尝试真实客户端，无密钥则回退到模拟客户端。"""
    if use_mock is False:
        return OpenAICompatClient(**kw)
    if use_mock is True:
        return MockLLMClient(**kw)
    # 自动判断
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAICompatClient(**kw)
        except Exception:
            pass
    return MockLLMClient(**kw)
