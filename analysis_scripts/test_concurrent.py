import os, sys, io, json, traceback, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
from concurrent.futures import ThreadPoolExecutor, as_completed

# 加载.env
with open(".env", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip()

sys.path.insert(0, ".")
from bounded_warmth.llm_client import OpenAICompatClient
from bounded_warmth.agents import (
    RiskGateAgent, ContextAgent, WarmthAgent, SafetyAgent,
    CandidateAgent, PublicEvaluator, ExpertEvaluator
)
from bounded_warmth.models import WarmthCandidate, SafetyCandidate, ContextOutput

samples = [
    ("最近心里有点乱，我坐在旁边的同学对我态度不太好，我很困惑。", "听起来您在处理同学关系时遇到了一些困扰。您能具体描述一下发生了什么事情吗？"),
    ("工作压力大，每天加班到很晚，感觉快撑不住了。", "听起来您的工作强度很大。这种状态持续多久了？"),
    ("和男朋友吵架了，他不愿意沟通，我很伤心。", "情侣之间的沟通问题确实让人困扰。您能说说具体的争执点吗？"),
    ("考试失败了，觉得自己什么都不是。", "考试失利确实会让人感到挫败。一次考试不能定义您的全部。"),
    ("最近总是失眠，躺在床上胡思乱想。", "失眠确实很痛苦。您能描述一下入睡时主要在想什么吗？"),
]

def run_one(idx_q_r0):
    idx, q, r0 = idx_q_r0
    try:
        client = OpenAICompatClient(model="glm-4-flash")
        ctx = ContextAgent(client).run(q, r0)
        rw = WarmthAgent(client).run(q, r0, ctx)
        rs = SafetyAgent(client).run(q, r0, ctx, rw)
        cs = CandidateAgent(client, 2).run(q, r0, rw, rs, ctx)
        # 关键检查
        if not hasattr(cs, 'balanced_candidates'):
            return (idx, f"FAIL: cs type={type(cs).__name__}, no balanced_candidates attr")
        return (idx, f"OK: type={type(cs).__name__}, len={len(cs.balanced_candidates)}, intents={[bc.support_intent for bc in cs.balanced_candidates]}")
    except Exception as e:
        return (idx, f"EXC: {type(e).__name__}: {e}")

print("=== Concurrent test (5 workers, 5 samples, 3 rounds) ===")
for round_n in range(1, 4):
    print(f"\n--- Round {round_n} ---")
    t0 = time.time()
    tasks = [(i, q, r0) for i, (q, r0) in enumerate(samples)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            idx, msg = fut.result()
            print(f"  [{idx}] {msg}")
    print(f"  Round {round_n} elapsed: {time.time()-t0:.1f}s")
