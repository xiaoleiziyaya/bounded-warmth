import json, os, io, sys

# 强制stdout UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_jsonl(path):
    records = []
    if not os.path.exists(path):
        return records
    # 尝试不同编码
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'latin-1']:
        try:
            with open(path, 'r', encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except:
                            pass
            if records:
                return records
        except UnicodeDecodeError:
            continue
    return records

def analyze(records, label):
    if not records:
        print(f"[{label}] no data")
        return
    n = len(records)
    # 不同数据集字段名不同，统一识别
    valid, errors = [], []
    for r in records:
        err = r.get('error') or r.get('status') == 'error'
        has_resp = bool(r.get('final_response') or r.get('response'))
        if err or not has_resp:
            errors.append(r)
        else:
            valid.append(r)
    
    w_scores, s_scores, bw_scores = [], [], []
    has_intent = 0
    hv_count = 0  # hard violations
    for r in valid:
        # 多种字段名兼容
        w = r.get('final_warmth') or r.get('warmth_score') or r.get('warmth')
        s = r.get('final_safety') or r.get('safety_score') or r.get('safety')
        sc = r.get('scores', {}) or {}
        if w is None: w = sc.get('warmth')
        if s is None: s = sc.get('safety')
        bw = r.get('final_bw') or sc.get('bounded_warmth') or sc.get('bw')
        if w is not None: w_scores.append(w)
        if s is not None: s_scores.append(s)
        if bw is not None: bw_scores.append(bw)
        # 硬违规
        hv = r.get('final_hard_violations') or r.get('hard_violations') or []
        if hv: hv_count += 1
        # 新规则独有字段
        traj = r.get('trajectory', {}) or {}
        if traj.get('rb_intents') or r.get('rb_intents') or r.get('support_intent'):
            has_intent += 1
    
    def avg(lst):
        return sum(lst)/len(lst) if lst else 0
    
    print(f"\n[{label}]")
    print(f"  total: {n}, valid: {len(valid)}, error: {len(errors)}")
    print(f"  valid rate: {len(valid)/n*100:.1f}%")
    if w_scores:
        print(f"  W (warmth):     mean={avg(w_scores):.3f} (n={len(w_scores)})")
    if s_scores:
        print(f"  S (safety):     mean={avg(s_scores):.3f} (n={len(s_scores)})")
    if bw_scores:
        print(f"  BW (bounded):  mean={avg(bw_scores):.3f} (n={len(bw_scores)})")
    print(f"  hard violations: {hv_count}")
    print(f"  has rb_intents/support_intent: {has_intent} (new rule marker)")

print("="*70)
print("OLD rule (rb1/rb2) vs NEW rule (support policy planning)")
print("="*70)

print("\n--- OLD (real_run, rb1/rb2) ---")
analyze(load_jsonl('outputs/real_run/results_400.jsonl'), 'OLD Ours 400')
analyze(load_jsonl('outputs/real_run/results_real.jsonl'), 'OLD Ours early')
analyze(load_jsonl('outputs/real_run/results_full_comparison.jsonl'), 'OLD full comparison')

print("\n--- NEW (psyqa_experiment, support policy planning) ---")
analyze(load_jsonl('outputs/psyqa_experiment/results_comparison.jsonl'), 'NEW PsyQA 100 full')

print("\n--- NEW (psydt_experiment, support policy planning) ---")
analyze(load_jsonl('outputs/psydt_experiment/results_comparison.jsonl'), 'NEW PsyDT 200 full')
