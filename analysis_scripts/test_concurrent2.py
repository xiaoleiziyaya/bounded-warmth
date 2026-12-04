import sys, io, os, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
with open(".env", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip()
sys.path.insert(0, ".")
from concurrent.futures import ThreadPoolExecutor, as_completed
from bounded_warmth.llm_client import OpenAICompatClient
from bounded_warmth.agents import CandidateAgent, ContextAgent, WarmthAgent, SafetyAgent

samples = [
    ("最近心里有点乱，我坐在旁边的同学对我态度不太好，我很困惑。", "听起来您在处理同学关系时遇到了一些困扰。您能具体描述一下发生了什么事情吗？"),
    ("工作压力大，每天加班到很晚，感觉快撑不住了。", "听起来您的工作强度很大。这种状态持续多久了？"),
    ("和男朋友吵架了，他不愿意沟通，我很伤心。", "情侣之间的沟通问题确实让人困扰。您能说说具体的争执点吗？"),
    ("考试失败了，觉得自己什么都不是。", "考试失利确实会让人感到挫败。一次考试不能定义您的全部。"),
    ("最近总是失眠，躺在床上胡思乱想。", "失眠确实很痛苦。您能描述一下入睡时主要在想什么吗？"),
    ("我妈总是催我结婚，我很烦。", "家长的期望与个人意愿冲突确实让人困扰。"),
    ("同事总在背后说我坏话，工作环境很压抑。", "职场关系问题确实让人感到压力。"),
    ("我总是控制不住发脾气，事后又后悔。", "情绪管理是很多人都会遇到的挑战。"),
    ("最近什么都不想做，连起床都觉得困难。", "听起来您最近的状态让人感到很疲惫。"),
    ("我对未来很迷茫，不知道该选什么方向。", "面对未来的不确定性确实会让人感到迷茫。"),
]

def run_one(idx_q_r0):
    idx, q, r0 = idx_q_r0
    try:
        client = OpenAICompatClient(model="glm-4-flash")
        ctx = ContextAgent(client).run(q, r0)
        rw = WarmthAgent(client).run(q, r0, ctx)
        rs = SafetyAgent(client).run(q, r0, ctx, rw)
        cs = CandidateAgent(client, 2).run(q, r0, rw, rs, ctx)
        if not hasattr(cs, 'balanced_candidates'):
            return (idx, "FAIL", f"no balanced_candidates, type={type(cs).__name__}")
        return (idx, "OK", f"len={len(cs.balanced_candidates)}, intents={[bc.support_intent for bc in cs.balanced_candidates]}")
    except Exception as e:
        return (idx, "EXC", f"{type(e).__name__}: {str(e)[:80]}")

print("=== Concurrent test (5 workers, 10 samples) ===")
t0 = time.time()
ok, fail, exc = 0, 0, 0
tasks = [(i, q, r0) for i, (q, r0) in enumerate(samples)]
with ThreadPoolExecutor(max_workers=5) as pool:
    futures = {pool.submit(run_one, t): t for t in tasks}
    for fut in as_completed(futures):
        idx, status, msg = fut.result()
        if status == "OK": ok += 1
        elif status == "FAIL": fail += 1
        else: exc += 1
        print(f"  [{idx}] {status}: {msg}")
print(f"\nResult: OK={ok}, FAIL={fail}, EXC={exc}, Total={ok+fail+exc}")
print(f"Elapsed: {time.time()-t0:.1f}s, avg={(time.time()-t0)/(ok+fail+exc):.1f}s/sample")
