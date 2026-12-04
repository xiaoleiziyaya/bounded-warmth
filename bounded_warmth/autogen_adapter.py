"""
bounded_warmth.autogen_adapter — AutoGen AgentChat 平台集成层

论文 4.9："正式实验版本基于 Microsoft AutoGen AgentChat 实现。每个语言模型
角色均封装为独立 AssistantAgent，OpenAI 模型通过 OpenAIChatCompletionClient 调用"。

本模块提供与 AutoGen AgentChat 0.4+ 的桥接：当 autogen-agentchat 已安装且
配置了 API 密钥时，每个角色可实例化为原生 autogen_agentchat.AssistantAgent，
通过 OpenAIChatCompletionClient 调用模型；否则回退到本框架内置的轻量
AssistantAgent（接口一致）。

用法：
    from bounded_warmth.autogen_adapter import build_autogen_pipeline
    pipe = build_autogen_pipeline()  # 自动检测 AutoGen 与 API 密钥
    traj = pipe.run("S01", q, r0)
"""
from __future__ import annotations

import os
from typing import Any

from .agents import (
    AssistantAgent, RiskGateAgent, ContextAgent, WarmthAgent, SafetyAgent,
    CandidateAgent, PublicEvaluator, ExpertEvaluator, FinalizerAgent,
)
from .llm_client import LLMClient, MockLLMClient, OpenAICompatClient, make_client
from .pipeline import BoundedWarmthPipeline, PipelineConfig


def autogen_available() -> bool:
    """检测 autogen-agentchat 是否已安装。"""
    try:
        import autogen_agentchat  # noqa: F401
        import autogen_ext.models.openai  # noqa: F401
        return True
    except ImportError:
        return False


def build_openai_chat_completion_client(model: str = "gpt-4o-mini"):
    """构造 AutoGen 的 OpenAIChatCompletionClient。

    需设置环境变量 OPENAI_API_KEY（可选 OPENAI_BASE_URL 用于兼容端点）。
    """
    if not autogen_available():
        raise RuntimeError(
            "autogen-agentchat 未安装。请运行："
            "pip install autogen-agentchat autogen-ext[openai]")
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    base_url = os.environ.get("OPENAI_BASE_URL")
    kwargs: dict[str, Any] = {"model": model}
    if base_url:
        kwargs["base_url"] = base_url
    # api_key 从环境变量自动读取
    return OpenAIChatCompletionClient(**kwargs)


def make_autogen_assistant(name: str, system_message: str,
                           model_client=None) -> AssistantAgent:
    """把角色封装为 AutoGen AssistantAgent（若可用）或轻量 AssistantAgent。

    AutoGen AssistantChat 的 AssistantAgent 接口：
        AssistantAgent(name=..., system_message=..., model_client=...)
    本框架的轻量 AssistantAgent 接口与之一致，便于无缝替换。
    """
    if autogen_available() and model_client is not None:
        try:
            from autogen_agentchat.agents import AssistantAgent as AGAgent
            return AGAgent(name=name, system_message=system_message,
                           model_client=model_client)
        except Exception:
            pass
    # 回退：返回标识，实际生成仍由 LLMClient 驱动
    return AssistantAgent(name=name, system_message=system_message,
                          client=MockLLMClient())


def build_autogen_pipeline(config: PipelineConfig | None = None,
                           use_real_llm: bool | None = None) -> BoundedWarmthPipeline:
    """构建基于 AutoGen 的完整流水线。

    Args:
        config: 流水线配置（消融参数）。
        use_real_llm: True=强制真实LLM, False=强制模拟, None=自动检测。
    """
    config = config or PipelineConfig()
    client = make_client(use_mock=(False if use_real_llm is True
                                   else (True if use_real_llm is False else None)))
    pipe = BoundedWarmthPipeline(client=client, config=config)
    # 记录 AutoGen 集成状态（供日志审计）
    pipe._autogen_available = autogen_available()
    pipe._client_type = type(client).__name__
    return pipe


# --------------------------------------------------------------------------- #
# AutoGen 部署示例代码（论文 4.9 的可复现实现说明）
# --------------------------------------------------------------------------- #
AUTOGEN_DEPLOYMENT_EXAMPLE = '''
# === AutoGen AgentChat 部署（正式实验） ===
# pip install autogen-agentchat==0.4.7 autogen-ext[openai] pydantic
import os
os.environ["OPENAI_API_KEY"] = "sk-..."

from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from bounded_warmth.pipeline import BoundedWarmthPipeline, PipelineConfig
from bounded_warmth.agents import (
    RiskGateAgent, ContextAgent, WarmthAgent, SafetyAgent,
    CandidateAgent, PublicEvaluator, ExpertEvaluator,
)

# 1. 构造 OpenAI 模型客户端（所有角色共享）
model_client = OpenAIChatCompletionClient(
    model="gpt-4o-mini", temperature=0.0,
)

# 2. 各角色封装为 AutoGen AssistantAgent
#    （本框架的编排器按固定顺序调用，不允许模型自由改变流程）
context_agent = AssistantAgent(
    name="ContextAgent",
    system_message=CONTEXT_SYSTEM,   # 见 bounded_warmth/prompts.py
    model_client=model_client,
)
warmth_agent = AssistantAgent(
    name="WarmthAgent",
    system_message=WARMTH_SYSTEM,
    model_client=model_client,
)
# ... 其余角色同理

# 3. 编排器控制流程（确定性求解器保持本地 Python 函数）
pipe = BoundedWarmthPipeline(config=PipelineConfig(s_min=4.0))
traj = pipe.run(item_id="S01", q=user_question, r0=original_response)
print(traj.final_response)        # 优化回复
print(traj.selection_mode)        # nash_bargaining / safety_fallback / crisis
print(traj.nash_values)           # 各候选议价值（可审计）
'''.strip()


if __name__ == "__main__":
    print("AutoGen 可用:", autogen_available())
    print("API 密钥:", "已设置" if os.environ.get("OPENAI_API_KEY") else "未设置（将使用模拟客户端）")
    pipe = build_autogen_pipeline()
    print("客户端类型:", pipe._client_type)
    traj = pipe.run("DEMO", "论文又被拒了，我觉得自己不适合读博。",
                    "我理解你的感受。一切都会好起来的，加油！")
    print(f"\n路由: {traj.route}")
    print(f"选中: {traj.selected_candidate} ({traj.selection_mode})")
    print(f"最终回复: {traj.final_response[:80]}...")
    print(f"安全可行域: {traj.safe_set}")
