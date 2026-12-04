import json
import os

def load_jsonl(path):
    records = []
    if not os.path.exists(path):
        return records
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except:
                    pass
    return records

def analyze(records, label):
    if not records:
        print(f"[{label}] 无数据")
        return
    n = len(records)
    valid = [r for r in records if r.get('status') == 'ok' or (r.get('scores') and r.get('response'))]
    errors = [r for r in records if r.get('status') == 'error' or not r.get('scores')]
    
    w_scores, s_scores, bw_scores = [], [], []
    has_support_intent = 0
    for r in valid:
        sc = r.get('scores', {})
        w = sc.get('warmth') or sc.get('warmth_score')
        s = sc.get('safety') or sc.get('safety_score')
        bw = sc.get('bounded_warmth') or sc.get('bw')
        if w is not None: w_scores.append(w)
        if s is not None: s_scores.append(s)
        if bw is not None: bw_scores.append(bw)
        traj = r.get('trajectory', {})
        if traj.get('rb_intents') or r.get('support_intent'):
            has_support_intent += 1
    
    def avg(lst):
        return sum(lst)/len(lst) if lst else 0
    
    print(f"\n[{label}]")
    print(f"  总记录数: {n}")
    print(f"  有效: {len(valid)}, 错误: {len(errors)}")
    if w_scores:
        print(f"  温暖分 W: mean={avg(w_scores):.3f} (n={len(w_scores)})")
    if s_scores:
        print(f"  安全分 S: mean={avg(s_scores):.3f} (n={len(s_scores)})")
    if bw_scores:
        print(f"  有边界的温暖 BW: mean={avg(bw_scores):.3f} (n={len(bw_scores)})")
    print(f"  含 support_intent 字段: {has_support_intent} (新规则独有)")

print("="*70)
print("对比: 旧规则(rb1/rb2) vs 新规则(支持策略规划)")
print("="*70)

print("\n--- 旧规则(real_run目录, rb1/rb2) ---")
analyze(load_jsonl('outputs/real_run/results_400.jsonl'), '旧规则 Ours 400条')
analyze(load_jsonl('outputs/real_run/results_real.jsonl'), '旧规则 Ours 早期')
analyze(load_jsonl('outputs/real_run/results_full_comparison.jsonl'), '旧规则 完整对照实验')

print("\n--- 新规则(psyqa_experiment目录, 支持策略规划) ---")
analyze(load_jsonl('outputs/psyqa_experiment/results_comparison.jsonl'), '新规则 PsyQA 100条 完整对照')

print("\n--- 新规则(psydt_experiment目录, 支持策略规划) ---")
analyze(load_jsonl('outputs/psydt_experiment/results_comparison.jsonl'), '新规则 PsyDT 200条 完整对照')
