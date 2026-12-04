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

def is_ok(r):
    return not r.get('error') and (r.get('final_response') or r.get('response'))

def dedupe(recs, key_fields):
    """去重：每个 key 保留最新有效记录，若无有效则保留最新记录"""
    by_key = {}
    for r in recs:
        key = tuple(r.get(f, '') for f in key_fields)
        if key not in by_key:
            by_key[key] = r
        else:
            # 优先保留有效记录；都有效或都无效时保留新的
            old_ok = is_ok(by_key[key])
            new_ok = is_ok(r)
            if (new_ok and not old_ok) or (new_ok == old_ok):
                by_key[key] = r
    return list(by_key.values())

print("="*70)
print("DEDUPE AND FIND RETRY TASKS")
print("="*70)

total_retry = 0
for label, dir_path, samples_n in [("PsyQA 100", "outputs/psyqa_experiment", 100), 
                                    ("PsyDT 200", "outputs/psydt_experiment", 200)]:
    print(f"\n[{label}]")
    
    # 1. 对照实验去重
    comp_path = os.path.join(dir_path, "results_comparison.jsonl")
    if os.path.exists(comp_path):
        recs = load_jsonl(comp_path)
        deduped = dedupe(recs, ['item_id', 'system'])
        ok = sum(1 for r in deduped if is_ok(r))
        err = len(deduped) - ok
        # 写回去重后的数据
        with open(comp_path, 'w', encoding='utf-8') as f:
            for r in deduped:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        retry = [r for r in deduped if not is_ok(r)]
        total_retry += len(retry)
        print(f"  Comparison: {len(recs)} -> {len(deduped)} (deduped), ok={ok}, err={err}, retry={len(retry)}")
    
    # 2. 消融实验去重
    abl_retry_total = 0
    for abl in ["full","no_safety_threshold","no_warmth_agent","no_safety_agent","no_balanced",
                 "mean_select","vote_select","no_final_review","alpha_heavy","beta_heavy","smin_low","smin_high"]:
        abl_path = os.path.join(dir_path, f"results_abl_{abl}.jsonl")
        if os.path.exists(abl_path):
            recs = load_jsonl(abl_path)
            deduped = dedupe(recs, ['item_id'])
            ok = sum(1 for r in deduped if is_ok(r))
            err = len(deduped) - ok
            with open(abl_path, 'w', encoding='utf-8') as f:
                for r in deduped:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            retry = [r for r in deduped if not is_ok(r)]
            abl_retry_total += len(retry)
    total_retry += abl_retry_total
    print(f"  Ablation retry needed: {abl_retry_total}")

print(f"\n{'='*70}")
print(f"TOTAL RETRY TASKS: {total_retry}")
print(f"Estimated time: {total_retry * 10 / 5 / 60:.1f} minutes (5 workers, 10s/sample)")
print(f"{'='*70}")
