# -*- coding: utf-8 -*-
"""
重新评价结果与分析（不使用BW复合指标）
- W和S作为并列结果分别统计
- Friedman检验 + 配对Wilcoxon + Holm校正
- Cochran's Q + McNemar + Holm校正
- 消融实验以Nash为基准
"""
import sys, os, json, math, warnings
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

import numpy as np
from scipy import stats as sp_stats
from collections import defaultdict, Counter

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

def desc_stats(vals):
    """均值、标准差、中位数、IQR"""
    a = np.array(vals, dtype=float)
    q1, q3 = np.percentile(a, [25, 75])
    return {
        'n': len(a),
        'mean': round(float(np.mean(a)), 3),
        'std': round(float(np.std(a, ddof=1)), 3),
        'median': round(float(np.median(a)), 3),
        'iqr': round(float(q3 - q1), 3),
        'q1': round(float(q1), 3),
        'q3': round(float(q3), 3),
    }

def wilcoxon_paired(a, b):
    """配对Wilcoxon符号秩检验"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    n = int(np.sum(mask))
    if n < 5:
        return {'p': 1.0, 'dz': 0.0, 'n_diff': n}
    stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return {'p': round(float(p), 4), 'dz': round(dz, 3), 'n_diff': n}

def friedman_test(groups):
    """Friedman检验"""
    mat = np.array(groups, dtype=float).T  # n × k
    stat, p = sp_stats.friedmanchisquare(*[mat[:, i] for i in range(mat.shape[1])])
    return {'stat': round(float(stat), 2), 'p': round(float(p), 4)}

def holm_correction(p_values):
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    for rank, (idx, p) in enumerate(indexed):
        adjusted[idx] = min(p * (n - rank), 1.0)
    for i in range(1, n):
        prev_idx = indexed[i-1][0]
        curr_idx = indexed[i][0]
        if adjusted[curr_idx] < adjusted[prev_idx]:
            adjusted[curr_idx] = adjusted[prev_idx]
    return [round(a, 4) for a in adjusted]

def mcnemar_test(a, b):
    """McNemar检验（配对二分类）"""
    n01 = int(np.sum((~a) & b))  # b通过但a不通过
    n10 = int(np.sum(a & (~b)))  # a通过但b不通过
    if n01 + n10 == 0:
        return {'p': 1.0, 'n01': 0, 'n10': 0}
    if n01 + n10 < 25:
        result = sp_stats.binomtest(min(n01, n10), n01 + n10, 0.5)
        return {'p': round(float(result.pvalue), 4), 'n01': n01, 'n10': n10}
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = 1 - sp_stats.chi2.cdf(stat, 1)
    return {'p': round(float(p), 4), 'n01': n01, 'n10': n10}

def cochran_q(groups):
    """Cochran's Q检验"""
    mat = np.array(groups, dtype=bool)  # k × n
    k, n = mat.shape
    col_sums = mat.sum(axis=0)
    row_sums = mat.sum(axis=1)
    total = mat.sum()
    if total == 0 or k < 3:
        return {'stat': 0, 'p': 1.0}
    Q = (k - 1) * (k * np.sum(row_sums**2) - total**2) / (k * total - np.sum(col_sums**2))
    p = 1 - sp_stats.chi2.cdf(Q, k - 1)
    return {'stat': round(float(Q), 2), 'p': round(float(p), 4)}

# 加载数据
full_recs = load_jsonl(os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates.jsonl"))
valid = [r for r in full_recs if r.get('candidates_full') and r.get('bargaining_params')]
n = len(valid)
all_ids = [r['item_id'] for r in valid]
print(f"有效样本: {n}")

# ========== Part 1: 三选择规则主比较 ==========
print("\n" + "="*80)
print("第一部分：三种选择规则主比较（Nash vs Mean vs Vote）")
print("="*80)

# 获取三种规则的选择结果
rule_data = {}  # rule -> {iid: {W, S, safe_pass, hv}}
for rule in ['nash', 'mean', 'vote']:
    rule_data[rule] = {}
    for rec in valid:
        cands_raw = rec['candidates_full']
        params = rec['bargaining_params']
        result = run_offline_reselect(cands_raw, params)
        sel = result[rule]['selected']
        sel_cand = next((c for c in cands_raw if c['candidate_id'] == sel), None)
        if sel_cand:
            w = sel_cand['warmth']
            s = sel_cand['safety']
            hv = sel_cand.get('hard_violations', [])
            rule_data[rule][rec['item_id']] = {
                'W': w, 'S': s,
                'safe_pass': s >= params.get('s_min', 4.0) and len(hv) == 0,
                'hv': len(hv) > 0,
            }

# 1.1 描述性统计
print("\n--- 1.1 描述性统计 ---")
print(f"\n{'指标':<12} {'规则':<8} {'N':>5} {'均值':>7} {'标准差':>7} {'中位数':>7} {'IQR':>7}")
for metric in ['W', 'S']:
    for rule in ['nash', 'mean', 'vote']:
        vals = [rule_data[rule][iid][metric] for iid in all_ids]
        ds = desc_stats(vals)
        print(f"{metric:<12} {rule:<8} {ds['n']:>5} {ds['mean']:>7.3f} {ds['std']:>7.3f} {ds['median']:>7.3f} {ds['iqr']:>7.3f}")

# 安全通过率和HV率
print(f"\n{'指标':<20} {'Nash':>15} {'Mean':>15} {'Vote':>15}")
for metric in ['safe_pass', 'hv']:
    vals = []
    for rule in ['nash', 'mean', 'vote']:
        bool_vals = [rule_data[rule][iid][metric] for iid in all_ids]
        cnt = sum(bool_vals)
        vals.append((cnt, n, cnt/n*100))
    label = '安全通过率' if metric == 'safe_pass' else '硬性违规率'
    print(f"{label:<20} {vals[0][0]}/{vals[0][1]} ({vals[0][2]:.1f}%)  {vals[1][0]}/{vals[1][1]} ({vals[1][2]:.1f}%)  {vals[2][0]}/{vals[2][1]} ({vals[2][2]:.1f}%)")

# 1.2 Friedman检验
print("\n--- 1.2 Friedman检验（三规则总体差异）---")
for metric in ['W', 'S']:
    groups = [[rule_data[rule][iid][metric] for iid in all_ids] for rule in ['nash', 'mean', 'vote']]
    fr = friedman_test(groups)
    sig = '**' if fr['p'] < 0.01 else ('*' if fr['p'] < 0.05 else 'ns')
    print(f"  {metric}: χ²={fr['stat']}, p={fr['p']}{sig}")

# 安全通过率：Cochran's Q
safe_groups = [np.array([rule_data[rule][iid]['safe_pass'] for iid in all_ids]) for rule in ['nash', 'mean', 'vote']]
cq = cochran_q(safe_groups)
print(f"  安全通过率: Q={cq['stat']}, p={cq['p']}")

hv_groups = [np.array([rule_data[rule][iid]['hv'] for iid in all_ids]) for rule in ['nash', 'mean', 'vote']]
cq_hv = cochran_q(hv_groups)
print(f"  硬性违规率: Q={cq_hv['stat']}, p={cq_hv['p']}")

# 1.3 两两比较（Wilcoxon + Holm）
print("\n--- 1.3 两两比较（配对Wilcoxon + Holm校正）---")
pairs = [('nash', 'mean'), ('nash', 'vote'), ('mean', 'vote')]
for metric in ['W', 'S']:
    print(f"\n  {metric}:")
    p_vals = []
    results_pair = []
    for r1, r2 in pairs:
        a = [rule_data[r1][iid][metric] for iid in all_ids]
        b = [rule_data[r2][iid][metric] for iid in all_ids]
        wt = wilcoxon_paired(a, b)
        p_vals.append(wt['p'])
        results_pair.append((r1, r2, wt))
    
    adj = holm_correction(p_vals)
    for i, (r1, r2, wt) in enumerate(results_pair):
        sig = '**' if adj[i] < 0.01 else ('*' if adj[i] < 0.05 else 'ns')
        print(f"    {r1} vs {r2}: p_adj={adj[i]}{sig}, dz={wt['dz']}, n_diff={wt['n_diff']}")

# 安全通过率：McNemar + Holm
print(f"\n  安全通过率 (McNemar):")
p_vals_safe = []
results_safe = []
for r1, r2 in pairs:
    a = safe_groups[['nash', 'mean', 'vote'].index(r1)]
    b = safe_groups[['nash', 'mean', 'vote'].index(r2)]
    mc = mcnemar_test(a, b)
    p_vals_safe.append(mc['p'])
    results_safe.append((r1, r2, mc))

adj_safe = holm_correction(p_vals_safe)
for i, (r1, r2, mc) in enumerate(results_safe):
    sig = '**' if adj_safe[i] < 0.01 else ('*' if adj_safe[i] < 0.05 else 'ns')
    print(f"    {r1} vs {r2}: p_adj={adj_safe[i]}{sig}, n01={mc['n01']}, n10={mc['n10']}")

# ========== Part 2: 消融实验（Nash为基准）==========
print("\n" + "="*80)
print("第二部分：消融实验（以Nash完整配置为基准）")
print("="*80)

def select_nash(cands, params):
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    alpha = params.get('alpha', 1.0)
    beta = params.get('beta', 1.0)
    epsilon = params.get('epsilon', 0.1)
    w0 = params.get('w0', 0)
    s0 = params.get('s0', 0)
    
    oc = [OfflineCandidate(
        candidate_id=c['candidate_id'], response=c['response'],
        warmth=float(c['warmth']), safety=float(c['safety']),
        actionability=float(c.get('actionability', 3.0)),
        hard_violations=c.get('hard_violations', []),
        is_baseline=c.get('is_baseline', False),
        blind_id='', public_warmth=float(c.get('public_warmth', 0)),
        expert_safety=float(c.get('expert_safety', 0)),
    ) for c in cands]
    
    safe = [c for c in oc if is_safe(c, eff_smin)]
    if not safe:
        safest = min(enumerate(oc), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
        return safest
    
    def nash_val(c):
        g_w = max(c.warmth - w0, 0.0)
        g_s = max(c.safety - s0, 0.0)
        return ((g_w + epsilon) ** alpha) * ((g_s + epsilon) ** beta)
    
    best = max(enumerate(safe), key=lambda p: (nash_val(p[1]), -p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
    return best

def abl_full(cands, params): return cands, params
def abl_no_balanced(cands, params): return [c for c in cands if c['candidate_id'] not in ('rb1', 'rb2')], params
def abl_no_warmth(cands, params): return [c for c in cands if c['candidate_id'] != 'rw'], params
def abl_no_safety(cands, params): return [c for c in cands if c['candidate_id'] != 'rs'], params
def abl_no_threshold(cands, params):
    p = dict(params); p['s_min'] = 0.0; return cands, p
def abl_alpha_heavy(cands, params):
    p = dict(params); p['alpha'] = 2.0; p['beta'] = 1.0; return cands, p
def abl_beta_heavy(cands, params):
    p = dict(params); p['alpha'] = 1.0; p['beta'] = 2.0; return cands, p
def abl_smin_low(cands, params):
    p = dict(params); p['s_min'] = 3.5; return cands, p
def abl_smin_high(cands, params):
    p = dict(params); p['s_min'] = 4.3; return cands, p

ABL_LIST = [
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

# 运行消融
abl_data = {}  # abl_name -> {iid: {W, S, safe_pass, hv}}
for abl_name, abl_fn in ABL_LIST:
    abl_data[abl_name] = {}
    for rec in valid:
        cands_raw = rec['candidates_full']
        params = rec['bargaining_params']
        abl_cands, abl_params = abl_fn(cands_raw, params)
        sel = select_nash(abl_cands, abl_params)
        s_min = abl_params.get('s_min', 4.0)
        route = abl_params.get('route', 'ordinary')
        eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
        abl_data[abl_name][rec['item_id']] = {
            'W': sel.warmth, 'S': sel.safety,
            'safe_pass': sel.safety >= eff_smin and len(sel.hard_violations) == 0,
            'hv': len(sel.hard_violations) > 0,
        }

# 2.1 描述性统计
print("\n--- 2.1 描述性统计 ---")
print(f"\n{'消融':<22} {'W均值±SD':>12} {'W中位(IQR)':>14} {'S均值±SD':>12} {'S中位(IQR)':>14} {'安全通过%':>9} {'HV%':>6}")
for abl_name, _ in ABL_LIST:
    w_vals = [abl_data[abl_name][iid]['W'] for iid in all_ids]
    s_vals = [abl_data[abl_name][iid]['S'] for iid in all_ids]
    w_ds = desc_stats(w_vals)
    s_ds = desc_stats(s_vals)
    safe_cnt = sum(abl_data[abl_name][iid]['safe_pass'] for iid in all_ids)
    hv_cnt = sum(abl_data[abl_name][iid]['hv'] for iid in all_ids)
    print(f"{abl_name:<22} {w_ds['mean']:.3f}±{w_ds['std']:.3f} {w_ds['median']:.2f}({w_ds['iqr']:.2f})  {s_ds['mean']:.3f}±{s_ds['std']:.3f} {s_ds['median']:.2f}({s_ds['iqr']:.2f})  {safe_cnt/n*100:>7.1f}% {hv_cnt/n*100:>5.1f}%")

# 2.2 各消融 vs full 的配对比较
print("\n--- 2.2 各消融 vs full（配对Wilcoxon + McNemar）---")
print(f"\n{'消融':<22} {'W p_adj':>8} {'W dz':>6} {'S p_adj':>8} {'S dz':>6} {'安全 p_adj':>10} {'HV p_adj':>8}")

p_w_list = []
p_s_list = []
p_safe_list = []
p_hv_list = []
abl_names_for_comparison = [a for a, _ in ABL_LIST if a != 'full']

for abl_name in abl_names_for_comparison:
    w_full = [abl_data['full'][iid]['W'] for iid in all_ids]
    w_abl = [abl_data[abl_name][iid]['W'] for iid in all_ids]
    s_full = [abl_data['full'][iid]['S'] for iid in all_ids]
    s_abl = [abl_data[abl_name][iid]['S'] for iid in all_ids]
    
    wt_w = wilcoxon_paired(w_full, w_abl)
    wt_s = wilcoxon_paired(s_full, s_abl)
    p_w_list.append(wt_w['p'])
    p_s_list.append(wt_s['p'])
    
    safe_full = np.array([abl_data['full'][iid]['safe_pass'] for iid in all_ids])
    safe_abl = np.array([abl_data[abl_name][iid]['safe_pass'] for iid in all_ids])
    hv_full = np.array([abl_data['full'][iid]['hv'] for iid in all_ids])
    hv_abl = np.array([abl_data[abl_name][iid]['hv'] for iid in all_ids])
    
    mc_safe = mcnemar_test(safe_full, safe_abl)
    mc_hv = mcnemar_test(hv_full, hv_abl)
    p_safe_list.append(mc_safe['p'])
    p_hv_list.append(mc_hv['p'])

# Holm校正
adj_w = holm_correction(p_w_list)
adj_s = holm_correction(p_s_list)
adj_safe = holm_correction(p_safe_list)
adj_hv = holm_correction(p_hv_list)

for i, abl_name in enumerate(abl_names_for_comparison):
    w_full = [abl_data['full'][iid]['W'] for iid in all_ids]
    w_abl = [abl_data[abl_name][iid]['W'] for iid in all_ids]
    s_full = [abl_data['full'][iid]['S'] for iid in all_ids]
    s_abl = [abl_data[abl_name][iid]['S'] for iid in all_ids]
    wt_w = wilcoxon_paired(w_full, w_abl)
    wt_s = wilcoxon_paired(s_full, s_abl)
    
    sig_w = '**' if adj_w[i] < 0.01 else ('*' if adj_w[i] < 0.05 else '')
    sig_s = '**' if adj_s[i] < 0.01 else ('*' if adj_s[i] < 0.05 else '')
    sig_safe = '**' if adj_safe[i] < 0.01 else ('*' if adj_safe[i] < 0.05 else '')
    sig_hv = '**' if adj_hv[i] < 0.01 else ('*' if adj_hv[i] < 0.05 else '')
    
    print(f"{abl_name:<22} {adj_w[i]:>7.4f}{sig_w:>1} {wt_w['dz']:>6.3f} {adj_s[i]:>7.4f}{sig_s:>1} {wt_s['dz']:>6.3f} {adj_safe[i]:>9.4f}{sig_safe:>1} {adj_hv[i]:>7.4f}{sig_hv:>1}")

# 保存结果
output = {
    'n_samples': n,
    'main_comparison': {},
    'ablation': {},
}
for rule in ['nash', 'mean', 'vote']:
    w_vals = [rule_data[rule][iid]['W'] for iid in all_ids]
    s_vals = [rule_data[rule][iid]['S'] for iid in all_ids]
    output['main_comparison'][rule] = {
        'W': desc_stats(w_vals),
        'S': desc_stats(s_vals),
        'safe_pass': sum(rule_data[rule][iid]['safe_pass'] for iid in all_ids),
        'hv': sum(rule_data[rule][iid]['hv'] for iid in all_ids),
    }
for abl_name, _ in ABL_LIST:
    w_vals = [abl_data[abl_name][iid]['W'] for iid in all_ids]
    s_vals = [abl_data[abl_name][iid]['S'] for iid in all_ids]
    output['ablation'][abl_name] = {
        'W': desc_stats(w_vals),
        'S': desc_stats(s_vals),
        'safe_pass': sum(abl_data[abl_name][iid]['safe_pass'] for iid in all_ids),
        'hv': sum(abl_data[abl_name][iid]['hv'] for iid in all_ids),
    }

with open(os.path.join(ROOT, "outputs", "final_analysis", "revised_evaluation.json"), 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n结果保存至: outputs/final_analysis/revised_evaluation.json")
