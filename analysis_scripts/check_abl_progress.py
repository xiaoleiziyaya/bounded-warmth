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

def is_ok(r):
    return not r.get('error') and (r.get('final_response') or r.get('response'))

ABL_NAMES = ["full","no_safety_threshold","no_warmth_agent","no_safety_agent","no_balanced",
             "mean_select","vote_select","no_final_review","alpha_heavy","beta_heavy","smin_low","smin_high"]

for label, dir_path, expected in [("PsyQA 100", "outputs/psyqa_experiment", 100), 
                                    ("PsyDT 200", "outputs/psydt_experiment", 200)]:
    print(f"\n[{label}]")
    total_ok, total_err = 0, 0
    for abl in ABL_NAMES:
        abl_path = os.path.join(dir_path, f"results_abl_{abl}.jsonl")
        if os.path.exists(abl_path):
            recs = load_jsonl(abl_path)
            # 去重
            by_id = {}
            for r in recs:
                iid = r.get('item_id', '')
                if iid not in by_id:
                    by_id[iid] = r
                elif is_ok(r) and not is_ok(by_id[iid]):
                    by_id[iid] = r
            ok = sum(1 for r in by_id.values() if is_ok(r))
            err = len(by_id) - ok
            total_ok += ok
            total_err += err
            status = "✓" if err == 0 else f"err={err}"
            print(f"  {abl:<22} {ok:>4}/{expected} {status}")
    print(f"  TOTAL: {total_ok} ok + {total_err} err = {total_ok+total_err}")
