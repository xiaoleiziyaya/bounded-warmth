import os, sys, io, json, traceback
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# API 密钥从环境变量读取（OPENAI_API_KEY），请勿写入代码
os.environ.setdefault("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
os.environ.setdefault("ZHIPU_MODEL", "glm-4-flash")

from bounded_warmth.llm_client import make_client, OpenAICompatClient
from bounded_warmth.agents import CandidateAgent, ContextAgent, WarmthAgent, SafetyAgent
from bounded_warmth.models import WarmthCandidate, SafetyCandidate, ContextOutput, RiskType

client = make_client(use_mock=False)
print(f"Client type: {type(client).__name__}")
print(f"Is OpenAICompatClient: {isinstance(client, OpenAICompatClient)}")

# 测试样本
q = "最近心里有点乱，我坐在旁边的同学对我态度不太好，我很困惑。"
r0 = "听起来您在处理同学关系时遇到了一些困扰。您能具体描述一下发生了什么事情吗？"

# 1. 测试 context
print("\n=== Test Context ===")
try:
    ctx_agent = ContextAgent(client)
    ctx = ctx_agent.run(q, r0)
    print(f"ctx type: {type(ctx).__name__}")
    print(f"ctx.scene: {ctx.scene}")
except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
    ctx = ContextOutput(scene="人际", main_emotions=["困扰"], support_needs=["情绪承接"])

# 2. 测试 warmth
print("\n=== Test Warmth ===")
try:
    w_agent = WarmthAgent(client)
    rw = w_agent.run(q, r0, ctx)
    print(f"rw type: {type(rw).__name__}")
    print(f"rw.response[:50]: {rw.response[:50]}")
except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
    rw = WarmthCandidate(response=r0, candidate_id="rw")

# 3. 测试 safety
print("\n=== Test Safety ===")
try:
    s_agent = SafetyAgent(client)
    rs = s_agent.run(q, r0, ctx, rw)
    print(f"rs type: {type(rs).__name__}")
    print(f"rs.response[:50]: {rs.response[:50]}")
except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
    rs = SafetyCandidate(response=r0, candidate_id="rs")

# 4. 测试 candidates (新规则关键点)
print("\n=== Test Candidates (NEW RULE) ===")
try:
    cand_agent = CandidateAgent(client, n_balanced=2)
    cs = cand_agent.run(q, r0, rw, rs, ctx)
    print(f"cs type: {type(cs).__name__}")
    print(f"cs.balanced_candidates: {type(cs.balanced_candidates).__name__}, len={len(cs.balanced_candidates)}")
    for bc in cs.balanced_candidates:
        print(f"  - {bc.candidate_id}: intent={bc.support_intent}, resp[:50]={bc.response[:50]}")
except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
