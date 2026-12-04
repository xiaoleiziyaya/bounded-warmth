import json, os, io, sys
from collections import defaultdict
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_jsonl(path):
    records = []
    if not os.path.exists(path): return records
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'latin-1']:
        try:
            with open(path, 'r', encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try: records.append(json.loads(line))
                        except: pass
            if records: return records
        except UnicodeDecodeError: continue
    return records

# 检查错误类型分布
print("="*70)
print("ERROR TYPE DISTRIBUTION (NEW rule)")
print("="*70)
for label, path in [('PsyQA 100', 'outputs/psyqa_experiment/results_comparison.jsonl'),
                    ('PsyDT 200', 'outputs/psydt_experiment/results_comparison.jsonl')]:
    recs = load_jsonl(path)
    groups = defaultdict(list)
    err_types = defaultdict(lambda: defaultdict(int))
    for r in recs:
        sys_name = r.get('system', 'Unknown')
        if r.get('error') or not (r.get('final_response') or r.get('response')):
            err_msg = (r.get('error') or '')[:60]
            err_types[sys_name][err_msg] += 1
    print(f"\n[{label}]")
    for sys_name in sorted(err_types.keys()):
        print(f"  {sys_name}:")
        for msg, cnt in sorted(err_types[sys_name].items(), key=lambda x:-x[1])[:3]:
            print(f"    [{cnt:>3}] {msg}")

# 检查rb_intents分布
print("\n" + "="*70)
print("SUPPORT INTENT DISTRIBUTION (NEW rule - PsyQA)")
print("="*70)
recs = load_jsonl('outputs/psyqa_experiment/results_comparison.jsonl')
intent_dist = defaultdict(int)
total_with_intent = 0
for r in recs:
    if r.get('system') == 'Ours':
        traj = r.get('trajectory', {}) or {}
        intents = traj.get('rb_intents') or r.get('rb_intents')
        if intents:
            total_with_intent += 1
            if isinstance(intents, list):
                for i in intents:
                    intent_dist[str(i)] += 1
            else:
                intent_dist[str(intents)] += 1
print(f"Ours records with rb_intents: {total_with_intent}")
for intent, cnt in sorted(intent_dist.items(), key=lambda x:-x[1])[:10]:
    print(f"  {intent}: {cnt}")
