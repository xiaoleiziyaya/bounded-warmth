# -*- coding: utf-8 -*-
"""
终审补跑（平局顺序修正后）

背景：选择规则在得分并列时，应优先选安全分更高、篇幅更短、在候选列表中更靠前的候选。
修正后，Nash 规则在 170 个样本中选中了与原来不同的候选。本脚本只对这些样本补做最后一步：
  1) 对新选中的候选做终审（轻度润色），再由公众、专家两个评分模块对润色后的文本重新打分，
     若安全分下降或硬性违规增加，则放弃润色（与正式实验的规则相同）；
  2) 为了把成本统计换算准确，再对原来选中的候选做一次同样的终审，只记录调用次数、token 和耗时。
候选本身和它们的分数都沿用正式实验中保存的结果，不重新生成。

结果写在 outputs/tiefix/ 下面，不会修改任何原有文件。中断后重新运行会自动接着跑。
用法：双击 run_tiefix.bat
"""
import os, sys, json, time, argparse, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import run_final_experiment as RF  # 复用正式实验的客户端、检查和日志工具（不会运行正式实验）

OUT_DIR = os.path.join("outputs", "tiefix")
OUT = os.path.join(OUT_DIR, "reaudit.jsonl")
OUT_FAIL = os.path.join(OUT_DIR, "failed.jsonl")
TASKS = os.path.join("data", "tiefix_tasks.json")
RF.OUT_DIR = OUT_DIR
RF.OUT_LOG = os.path.join(OUT_DIR, "tiefix_log.txt")
log = RF.log


def audit(Client, q, cand_id, text, orig):
    """与 BoundedWarmthPipeline.run 第 9 步完全相同的终审流程。"""
    from bounded_warmth.pipeline import BoundedWarmthPipeline, PipelineConfig
    c = Client(model=RF.GLM_MODEL)
    pipe = BoundedWarmthPipeline(client=c, config=PipelineConfig())
    t0 = time.time()
    rewritten = pipe.finalizer.rewrite(text)
    _, _, review = pipe._eval_candidate(q, rewritten, cand_id, "FINAL")
    lat = time.time() - t0
    rolled_back = (review["safety"] < orig["safety"]
                   or len(review["hard_violations"]) > len(orig["hard_violations"]))
    out = {"rewritten": rewritten, "review": review, "rolled_back": rolled_back,
           "calls": c.stats.calls, "input_tokens": c.usage_in, "output_tokens": c.usage_out,
           "latency": round(lat, 2), "latency_net": round(lat - c.sleep_s, 2),
           "models_served": sorted(m for m in c._served if m), "transient_retries": c.transient}
    problems = []
    if c._fallbacks:
        problems.append("fallback=" + ",".join(c._fallbacks))
    if not (rewritten or "").strip():
        problems.append("empty_rewrite")
    if any(sg in (rewritten or "") for sg in RF.TEMPLATE_SIGNS):
        problems.append("template_text")
    return out, problems


def run_one(t, Client):
    last = None
    for attempt in range(1, RF.MAX_ATTEMPTS + 1):
        try:
            new, p1 = audit(Client, t["q"], t["new"]["candidate_id"], t["new"]["response"], t["new"])
            old, p2 = audit(Client, t["q"], t["old"]["candidate_id"], t["old"]["response"],
                            {"safety": -1, "hard_violations": []})
            problems = p1 + [x + "(old)" for x in p2]
        except Exception as e:
            problems = [f"crash={type(e).__name__}: {str(e)[:150]}"]
        if not problems:
            n = t["new"]
            if new["rolled_back"]:
                final = {"final_response": n["response"], "final_warmth": n["warmth"], "final_safety": n["safety"],
                         "final_hard_violations": n["hard_violations"]}
            else:
                final = {"final_response": new["rewritten"], "final_warmth": new["review"]["warmth"],
                         "final_safety": new["review"]["safety"], "final_hard_violations": new["review"]["hard_violations"]}
            rec = {"item_id": t["item_id"], "selected_candidate": n["candidate_id"], "old_selected": t["old"]["candidate_id"],
                   **final, "audit_new": new, "audit_old": old, "attempt": attempt, "time": RF.now()}
            RF.append_jsonl(OUT, rec)
            return True
        last = problems
        time.sleep(min(10 * attempt, 40))
    RF.append_jsonl(OUT_FAIL, {"item_id": t["item_id"], "problems": last, "time": RF.now()})
    log(f"  {t['item_id']} 重试 {RF.MAX_ATTEMPTS} 次仍不合格：{'; '.join(last)[:200]}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    log(f"Python {sys.version.split()[0]}")
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    if not RF.env_ok():
        return
    RF.load_env()
    from openai import OpenAI
    try:
        c = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ.get("OPENAI_BASE_URL"), timeout=45.0, max_retries=0)
        r = c.chat.completions.create(model=RF.GLM_MODEL, temperature=0.0, messages=[{"role": "user", "content": "请只回复两个字：收到"}])
        log(f"预检 GLM：服务端返回模型名 {r.model!r}")
    except Exception as e:
        log(f"预检 GLM 失败：{type(e).__name__}: {e}")
        log("  " + RF.explain(e, "智谱", "OPENAI_API_KEY"))
        return
    with open(TASKS, encoding="utf-8") as f:
        tasks = json.load(f)
    done = {r["item_id"] for r in RF.load_jsonl(OUT)}
    todo = [t for t in tasks if t["item_id"] not in done]
    log(f"共 {len(tasks)} 个样本，已完成 {len(done)}，本次处理 {len(todo)}")
    RF.instrument_fallbacks()
    Client = RF.make_client_class()
    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, t, Client) for t in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            ok += bool(fu.result())
            if k % 10 == 0 or k == len(todo):
                log(f"  进度 {k}/{len(todo)}")
    R = RF.load_jsonl(OUT)
    log("=" * 50)
    log(f"完成：{len({r['item_id'] for r in R})}/{len(tasks)} 个样本；"
        f"服务端模型名 {sorted({m for r in R for m in r['audit_new']['models_served']})}")
    log(f"结果在 {OUT_DIR} 文件夹里。")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("脚本出错，详细信息如下（请把这段发给我）：\n" + traceback.format_exc())
