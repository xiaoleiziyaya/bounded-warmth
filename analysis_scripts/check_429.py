import sys, io, os, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from collections import defaultdict

def load_jsonl(path):
    recs = []
    if not os.path.exists(path): return recs
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'latin-1']:
        try:
            with open(path, 'r', encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try: recs.append(json.loads(line))
                        except: pass
            if recs: return recs
        except UnicodeDecodeError: continue
    return recs

# 检查最近修改的消融文件中的error类型
import time
now = time.time()
err_types = defaultdict(int)
recent_files = []
for dir_path in ["outputs/psyqa_experiment", "outputs/psydt_experiment"]:
    for abl in ["full","no_safety_threshold","no_warmth_agent","no_safety_agent","no_balanced",
                 "mean_select","vote_select","no_final_review","alpha_heavy","beta_heavy","smin_low","smin_high"]:
        path = os.path.join(dir_path, f"results_abl_{abl}.jsonl")
        if os.path.exists(path):
            mtime = os.path.getmtime(path)
            if now - mtime < 600:  # 10分钟内修改的
                recent_files.append((path, mtime))
            recs = load_jsonl(path)
            for r in recs:
                if r.get('error'):
                    err = r['error'][:40]
                    err_types[err] += 1

print("=== 最近修改的文件 ===")
for path, mtime in sorted(recent_files, key=lambda x: -x[1])[:10]:
    print(f"  {time.strftime('%H:%M:%S', time.localtime(mtime))} {path}")

print(f"\n=== 错误类型分布 (top 10) ===")
for err, cnt in sorted(err_types.items(), key=lambda x: -x[1])[:10]:
    print(f"  [{cnt:>4}] {err}")
