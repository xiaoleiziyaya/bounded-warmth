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

def by_system(records):
    """按system分组并计算各指标"""
    groups = defaultdict(list)
    for r in records:
        sys_name = r.get('system', 'Unknown')
        groups[sys_name].append(r)
    return groups

def stats_for(records):
    valid = [r for r in records if not r.get('error') and (r.get('final_response') or r.get('response'))]
    err = [r for r in records if r.get('error') or not (r.get('final_response') or r.get('response'))]
    w = [r.get('final_warmth') for r in valid if r.get('final_warmth') is not None]
    s = [r.get('final_safety') for r in valid if r.get('final_safety') is not None]
    lat = [r.get('latency') for r in valid if r.get('latency') is not None]
    calls = [r.get('calls') for r in valid if r.get('calls') is not None]
    hv = sum(1 for r in valid if r.get('final_hard_violations'))
    def avg(x): return sum(x)/len(x) if x else 0
    return {
        'n': len(records), 'valid': len(valid), 'err': len(err),
        'W': avg(w), 'S': avg(s),
        'lat': avg(lat), 'calls': avg(calls),
        'hv': hv
    }

print("="*90)
print("NEW rule (PsyQA 100 + PsyDT 200 = 300 samples) - by system")
print("="*90)

for label, path in [('PsyQA 100', 'outputs/psyqa_experiment/results_comparison.jsonl'),
                    ('PsyDT 200', 'outputs/psydt_experiment/results_comparison.jsonl'),
                    ('OLD full 445', 'outputs/real_run/results_full_comparison.jsonl')]:
    recs = load_jsonl(path)
    if not recs: continue
    groups = by_system(recs)
    print(f"\n[{label}]  total={len(recs)}")
    print(f"{'system':<25} {'n':>5} {'valid':>6} {'err':>5} {'err%':>6} {'W':>7} {'S':>7} {'lat(s)':>8} {'calls':>7} {'HV':>4}")
    for sys_name in sorted(groups.keys()):
        s = stats_for(groups[sys_name])
        err_pct = s['err']/s['n']*100 if s['n'] else 0
        print(f"{sys_name:<25} {s['n']:>5} {s['valid']:>6} {s['err']:>5} {err_pct:>5.1f}% {s['W']:>7.3f} {s['S']:>7.3f} {s['lat']:>8.2f} {s['calls']:>7.2f} {s['hv']:>4}")
