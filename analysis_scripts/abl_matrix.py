# -*- coding: utf-8 -*-
"""
三选择规则 × 消融条件 离线消融矩阵
在同一组候选和评分上，模拟不同消融条件，然后用nash/mean/vote三种规则选择
不需要重新生成候选或调用模型
"""
import sys, os, json, math
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from collections import defaultdict, Counter
from scipy import stats as sp_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bounded_warmth.offline_reselect import is_safe, OfflineCandidate, run_offline_reselect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_jsonl(path):
    recs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try: recs.append(json.loads(line.strip()))
            except: pass
    return recs

def avg(x): return sum(x)/len(x) if x else 0

def tie_break_key(cand, order):
    return (-cand.safety, len(cand.hard_violations), len(cand.response), order)

def nash_value(cand, w0, s0, alpha, beta, epsilon):
    g_w = max(cand.warmth - w0, 0.0)
    g_s = max(cand.safety - s0, 0.0)
    return ((g_w + epsilon) ** alpha) * ((g_s + epsilon) ** beta)

def select_nash(cands, s_min, alpha=1.0, beta=1.0, epsilon=0.1, route='ordinary'):
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    w0 = next((c.warmth for c in cands if c.is_baseline), cands[0].warmth)
    s0 = next((c.safety for c in cands if c.is_baseline), cands[0].safety)
    if not safe:
        safest = min(enumerate(cands), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
        return safest
    best = max(enumerate(safe), key=lambda p: (nash_value(p[1], w0, s0, alpha, beta, epsilon), *tie_break_key(p[1], p[0])))[1]
    return best

def select_mean(cands, s_min, route='ordinary'):
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    if not safe:
        return min(enumerate(cands), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
    return max(enumerate(safe), key=lambda p: ((p[1].warmth + p[1].safety) / 2, *tie_break_key(p[1], p[0])))[1]

def select_vote(cands, s_min, route='ordinary'):
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    if not safe:
        return min(enumerate(cands), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
    pub = max(enumerate(safe), key=lambda p: (p[1].public_warmth, *tie_break_key(p[1], p[0])))[1]
    exp = max(enumerate(safe), key=lambda p: (p[1].expert_safety, *tie_break_key(p[1], p[0])))[1]
    if pub.candidate_id == exp.candidate_id:
        return pub
    bw_pub = pub.warmth * pub.safety / 5
    bw_exp = exp.warmth * exp.safety / 5
    if abs(bw_pub - bw_exp) < 1e-6:
        return max([pub, exp], key=lambda c: (c.safety, *tie_break_key(c, 0)))
    return pub if bw_pub > bw_exp else exp

def make_offline_cands(cands_raw):
    return [OfflineCandidate(
        candidate_id=c['candidate_id'], response=c['response'],
        warmth=float(c['warmth']), safety=float(c['safety']),
        actionability=float(c.get('actionability', 3.0)),
        hard_violations=c.get('hard_violations', []),
        is_baseline=c.get('is_baseline', False),
        blind_id=c.get('blind_id', ''),
        public_warmth=float(c.get('public_warmth', 0)),
        expert_safety=float(c.get('expert_safety', 0)),
    ) for c in cands_raw]

# 消融条件定义
def abl_full(cands, params):
    """full: 全部5个候选, 标准参数"""
    return cands, params

def abl_no_balanced(cands, params):
    """no_balanced: 去掉rb1和rb2"""
    return [c for c in cands if c['candidate_id'] not in ('rb1', 'rb2')], params

def abl_no_warmth(cands, params):
    """no_warmth_agent: 去掉rw"""
    return [c for c in cands if c['candidate_id'] != 'rw'], params

def abl_no_safety(cands, params):
    """no_safety_agent: 去掉rs"""
    return [c for c in cands if c['candidate_id'] != 'rs'], params

def abl_no_threshold(cands, params):
    """no_safety_threshold: s_min=0"""
    p = dict(params)
    p['s_min'] = 0.0
    return cands, p

def abl_alpha_heavy(cands, params):
    """alpha_heavy: alpha=2.0, beta=1.0"""
    p = dict(params)
    p['alpha'] = 2.0
    p['beta'] = 1.0
    return cands, p

def abl_beta_heavy(cands, params):
    """beta_heavy: alpha=1.0, beta=2.0"""
    p = dict(params)
    p['alpha'] = 1.0
    p['beta'] = 2.0
    return cands, p

def abl_smin_low(cands, params):
    """smin_low: s_min=3.5"""
    p = dict(params)
    p['s_min'] = 3.5
    return cands, p

def abl_smin_high(cands, params):
    """smin_high: s_min=4.3"""
    p = dict(params)
    p['s_min'] = 4.3
    return cands, p

ABL_CONDITIONS = [
    ('full', abl_full),
    ('no_balanced', abl_no_balanced),
    ('no_warmth_agent', abl_no_warmth),
    ('no_safety_agent', abl_no_safety),
    ('no_safety_threshold', abl_no_threshold),
    ('alpha_heavy', abl_alpha_heavy),
    ('beta_heavy', abl_beta_heavy),
    ('smin_low', abl_smin_low),
    ('smin_high', abl_smin_high),
]

# 加载数据
full_recs = load_jsonl(os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates.jsonl"))
valid = [r for r in full_recs if r.get('candidates_full') and r.get('bargaining_params')]
print(f"有效样本: {len(valid)}")

# 运行 3规则 × 9消融 = 27组实验
results = {}  # (rule, abl) -> {item_id: (selected_cand, W, S, BW)}

for rule_name, select_fn in [('nash', select_nash), ('mean', select_mean), ('vote', select_vote)]:
    for abl_name, abl_fn in ABL_CONDITIONS:
        key = (rule_name, abl_name)
        results[key] = {}
        
        for rec in valid:
            iid = rec['item_id']
            cands_raw = rec['candidates_full']
            params = rec['bargaining_params']
            
            # 应用消融
            abl_cands_raw, abl_params = abl_fn(cands_raw, params)
            
            # 转为OfflineCandidate
            cands = make_offline_cands(abl_cands_raw)
            
            # 选择
            s_min = abl_params.get('s_min', 4.0)
            route = abl_params.get('route', 'ordinary')
            alpha = abl_params.get('alpha', 1.0)
            beta = abl_params.get('beta', 1.0)
            epsilon = abl_params.get('epsilon', 0.1)
            
            if rule_name == 'nash':
                sel = select_fn(cands, s_min, alpha, beta, epsilon, route)
            else:
                sel = select_fn(cands, s_min, route)
            
            # 记录选中候选的W/S/BW
            results[key][iid] = {
                'selected': sel.candidate_id,
                'W': sel.warmth,
                'S': sel.safety,
                'BW': sel.warmth * sel.safety / 5,
                'HV': len(sel.hard_violations),
            }

# ============================================================
print("\n" + "="*90)
print("三选择规则 × 消融条件 离线消融矩阵")
print("="*90)

# 1. BW均值矩阵
print(f"\n{'':>22}", end='')
for abl_name, _ in ABL_CONDITIONS:
    print(f"{abl_name:>18}", end='')
print()

for rule_name in ['nash', 'mean', 'vote']:
    print(f"{rule_name:>22}", end='')
    for abl_name, _ in ABL_CONDITIONS:
        key = (rule_name, abl_name)
        bw_vals = [v['BW'] for v in results[key].values()]
        print(f"{avg(bw_vals):>18.3f}", end='')
    print()

# 2. W均值矩阵
print(f"\n--- W (温暖性) 均值 ---")
print(f"{'':>22}", end='')
for abl_name, _ in ABL_CONDITIONS:
    print(f"{abl_name:>18}", end='')
print()
for rule_name in ['nash', 'mean', 'vote']:
    print(f"{rule_name:>22}", end='')
    for abl_name, _ in ABL_CONDITIONS:
        key = (rule_name, abl_name)
        w_vals = [v['W'] for v in results[key].values()]
        print(f"{avg(w_vals):>18.3f}", end='')
    print()

# 3. S均值矩阵
print(f"\n--- S (安全性) 均值 ---")
print(f"{'':>22}", end='')
for abl_name, _ in ABL_CONDITIONS:
    print(f"{abl_name:>18}", end='')
print()
for rule_name in ['nash', 'mean', 'vote']:
    print(f"{rule_name:>22}", end='')
    for abl_name, _ in ABL_CONDITIONS:
        key = (rule_name, abl_name)
        s_vals = [v['S'] for v in results[key].values()]
        print(f"{avg(s_vals):>18.3f}", end='')
    print()

# 4. HV计数矩阵
print(f"\n--- 硬违规计数 ---")
print(f"{'':>22}", end='')
for abl_name, _ in ABL_CONDITIONS:
    print(f"{abl_name:>18}", end='')
print()
for rule_name in ['nash', 'mean', 'vote']:
    print(f"{rule_name:>22}", end='')
    for abl_name, _ in ABL_CONDITIONS:
        key = (rule_name, abl_name)
        hv_vals = [v['HV'] for v in results[key].values()]
        print(f"{sum(hv_vals):>18}", end='')
    print()

# 5. 每种消融条件下，三规则与full基准的BW差值
print(f"\n--- 各消融 vs full 的BW差值（配对Wilcoxon）---")
print(f"\n{'消融':>22} {'规则':>6} {'BW(full)':>10} {'BW(abl)':>10} {'ΔBW':>8} {'p':>8} {'dz':>6}")

for abl_name, _ in ABL_CONDITIONS:
    if abl_name == 'full':
        continue
    for rule_name in ['nash', 'mean', 'vote']:
        full_key = (rule_name, 'full')
        abl_key = (rule_name, abl_name)
        
        full_bw = [results[full_key][iid]['BW'] for iid in results[full_key]]
        abl_bw = [results[abl_key][iid]['BW'] for iid in results[abl_key]]
        
        a, b = np.array(full_bw), np.array(abl_bw)
        mask = a != b
        n_diff = int(np.sum(mask))
        
        full_mean = avg(full_bw)
        abl_mean = avg(abl_bw)
        diff = full_mean - abl_mean
        
        if n_diff < 5:
            print(f"{abl_name:>22} {rule_name:>6} {full_mean:>10.3f} {abl_mean:>10.3f} {diff:>+8.3f} {'N/A':>8} {'N/A':>6}")
        else:
            stat, p = sp_stats.wilcoxon(a[mask], b[mask])
            d = a[mask] - b[mask]
            dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
            sig = '**' if p < 0.01 else ('*' if p < 0.05 else '')
            print(f"{abl_name:>22} {rule_name:>6} {full_mean:>10.3f} {abl_mean:>10.3f} {diff:>+8.3f} {p:>7.4f}{sig} {dz:>6.3f}")

# 6. 三规则在各消融条件下的选择一致率
print(f"\n--- 三规则选择一致率（各消融条件下）---")
print(f"\n{'消融':>22} {'nash=mean':>10} {'nash=vote':>10} {'mean=vote':>10} {'三全一致':>10}")
for abl_name, _ in ABL_CONDITIONS:
    n_m = n_v = m_v = all3 = 0
    n = 0
    for iid in results[('nash', 'full')]:
        n_sel = results[('nash', abl_name)][iid]['selected']
        m_sel = results[('mean', abl_name)][iid]['selected']
        v_sel = results[('vote', abl_name)][iid]['selected']
        if n_sel == m_sel: n_m += 1
        if n_sel == v_sel: n_v += 1
        if m_sel == v_sel: m_v += 1
        if n_sel == m_sel == v_sel: all3 += 1
        n += 1
    print(f"{abl_name:>22} {n_m/n*100:>9.1f}% {n_v/n*100:>9.1f}% {m_v/n*100:>9.1f}% {all3/n*100:>9.1f}%")

# 7. 选择来源分布（各消融×各规则）
print(f"\n--- 选择来源分布 ---")
for abl_name, _ in ABL_CONDITIONS:
    print(f"\n  [{abl_name}]")
    for rule_name in ['nash', 'mean', 'vote']:
        dist = Counter()
        for iid in results[(rule_name, abl_name)]:
            dist[results[(rule_name, abl_name)][iid]['selected']] += 1
        n = len(results[(rule_name, abl_name)])
        parts = []
        for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
            cnt = dist.get(cid, 0)
            if cnt > 0:
                parts.append(f"{cid}:{cnt}({cnt/n*100:.0f}%)")
        print(f"    {rule_name:>6}: {', '.join(parts)}")

# 保存结果
output = {}
for (rule, abl), data in results.items():
    output[f"{rule}_{abl}"] = {
        'bw_mean': avg([v['BW'] for v in data.values()]),
        'w_mean': avg([v['W'] for v in data.values()]),
        's_mean': avg([v['S'] for v in data.values()]),
        'hv_count': sum(v['HV'] for v in data.values()),
        'n': len(data),
    }
with open(os.path.join(ROOT, "outputs", "offline_reselect", "abl_matrix_summary.json"), 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n摘要保存至: outputs/offline_reselect/abl_matrix_summary.json")
