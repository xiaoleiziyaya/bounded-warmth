import sys, io, os, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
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

print("="*70)
print("EXPERIMENT PROGRESS (after fix)")
print("="*70)

for label, dir_path in [("PsyQA 100", "outputs/psyqa_experiment"), ("PsyDT 200", "outputs/psydt_experiment")]:
    print(f"\n[{label}]")
    # 对照实验
    comp_path = os.path.join(dir_path, "results_comparison.jsonl")
    if os.path.exists(comp_path):
        recs = load_jsonl(comp_path)
        by_sys = defaultdict(lambda: {'ok':0, 'err':0})
        for r in recs:
            s = r.get('system', 'Unknown')
            if r.get('error') or not (r.get('final_response') or r.get('response')):
                by_sys[s]['err'] += 1
            else:
                by_sys[s]['ok'] += 1
        total_ok = sum(v['ok'] for v in by_sys.values())
        total_err = sum(v['err'] for v in by_sys.values())
        print(f"  Comparison: {total_ok} ok + {total_err} err = {total_ok+total_err} total")
        for s in sorted(by_sys.keys()):
            v = by_sys[s]
            print(f"    {s:<22} ok={v['ok']:>4}, err={v['err']:>4}")
    
    # 消融实验
    abl_total_ok, abl_total_err = 0, 0
    for abl in ["full","no_safety_threshold","no_warmth_agent","no_safety_agent","no_balanced",
                 "mean_select","vote_select","no_final_review","alpha_heavy","beta_heavy","smin_low","smin_high"]:
        abl_path = os.path.join(dir_path, f"results_abl_{abl}.jsonl")
        if os.path.exists(abl_path):
            recs = load_jsonl(abl_path)
            ok = sum(1 for r in recs if not r.get('error') and (r.get('final_response') or r.get('response')))
            err = len(recs) - ok
            abl_total_ok += ok
            abl_total_err += err
    print(f"  Ablation:   {abl_total_ok} ok + {abl_total_err} err = {abl_total_ok+abl_total_err} total")

print("\n" + "="*70)
print("CONCLUSION: All error records need re-running with the fix")
print("="*70)
