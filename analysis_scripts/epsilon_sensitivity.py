# -*- coding: utf-8 -*-
"""
Nash议价epsilon敏感性分析
在294条固定候选样本上，测试epsilon对选择结果的影响
"""
import sys, os, json, math
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from collections import defaultdict, Counter
from scipy import stats as sp_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bounded_warmth.offline_reselect import is_safe, OfflineCandidate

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

def nash_select_with_eps(cands, params, epsilon):
    """用指定epsilon的Nash议价选择"""
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    alpha = params.get('alpha', 1.0)
    beta = params.get('beta', 1.0)
    w0 = params.get('w0', 0)
    s0 = params.get('s0', 0)

    safe = [c for c in cands if is_safe(c, eff_smin)]
    
    if not safe:
        safest = min(enumerate(cands), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
        return safest.candidate_id, 'safety_fallback', 0, 0

    # 统计零乘积候选（epsilon=0时NB=0的安全候选）
    zero_product_count = 0
    for c in safe:
        nb0 = nash_value(c, w0, s0, alpha, beta, 0.0)
        if nb0 == 0:
            zero_product_count += 1

    # 用给定epsilon选择
    best = max(enumerate(safe), key=lambda pair: (
        nash_value(pair[1], w0, s0, alpha, beta, epsilon),
        *tie_break_key(pair[1], pair[0]),
    ))[1]
    
    # 统计平票数（NB最大值有多少个候选并列）
    max_nb = nash_value(best, w0, s0, alpha, beta, epsilon)
    tie_count = sum(1 for c in safe if abs(nash_value(c, w0, s0, alpha, beta, epsilon) - max_nb) < 1e-10)
    
    return best.candidate_id, 'nash_bargaining', zero_product_count, tie_count

def mean_select(cands, params):
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    if not safe:
        safest = min(enumerate(cands), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
        return safest.candidate_id
    best = max(enumerate(safe), key=lambda pair: ((pair[1].warmth + pair[1].safety) / 2, *tie_break_key(pair[1], pair[0])))[1]
    return best.candidate_id

def vote_select(cands, params):
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    if not safe:
        safest = min(enumerate(cands), key=lambda p: (-p[1].safety, len(p[1].hard_violations), len(p[1].response), p[0]))[1]
        return safest.candidate_id
    pub_vote = max(enumerate(safe), key=lambda p: (p[1].public_warmth, *tie_break_key(p[1], p[0])))[1]
    exp_vote = max(enumerate(safe), key=lambda p: (p[1].expert_safety, *tie_break_key(p[1], p[0])))[1]
    if pub_vote.candidate_id == exp_vote.candidate_id:
        return pub_vote.candidate_id
    bw_pub = pub_vote.warmth * pub_vote.safety / 5
    bw_exp = exp_vote.warmth * exp_vote.safety / 5
    if abs(bw_pub - bw_exp) < 1e-6:
        return max([pub_vote, exp_vote], key=lambda c: (c.safety, *tie_break_key(c, 0))).candidate_id
    return pub_vote.candidate_id if bw_pub > bw_exp else exp_vote.candidate_id

# 加载数据
full_recs = load_jsonl(os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates.jsonl"))
valid = [r for r in full_recs if r.get('candidates_full') and r.get('bargaining_params')]
print(f"有效样本: {len(valid)}")

# 构建OfflineCandidate列表
all_samples = []
for rec in valid:
    cands = [OfflineCandidate(
        candidate_id=c['candidate_id'], response=c['response'],
        warmth=float(c['warmth']), safety=float(c['safety']),
        actionability=float(c.get('actionability', 3.0)),
        hard_violations=c.get('hard_violations', []),
        is_baseline=c.get('is_baseline', False),
        blind_id=c.get('blind_id', ''),
        public_warmth=float(c.get('public_warmth', 0)),
        expert_safety=float(c.get('expert_safety', 0)),
    ) for c in rec['candidates_full']]
    all_samples.append((rec['item_id'], cands, rec['bargaining_params']))

# 基准：epsilon=0.1
eps_values = [0, 0.01, 0.05, 0.10, 0.20]
baseline_eps = 0.10

# 计算Mean和Vote（不依赖epsilon，只算一次）
mean_sels = {}
vote_sels = {}
for iid, cands, params in all_samples:
    mean_sels[iid] = mean_select(cands, params)
    vote_sels[iid] = vote_select(cands, params)

# 对每个epsilon计算Nash选择
nash_results = {}  # eps -> {item_id: (selected, mode, zero_count, tie_count)}
for eps in eps_values:
    nash_results[eps] = {}
    for iid, cands, params in all_samples:
        sel, mode, zero_cnt, tie_cnt = nash_select_with_eps(cands, params, eps)
        nash_results[eps][iid] = (sel, mode, zero_cnt, tie_cnt)

# ============================================================
print("\n" + "="*80)
print("Nash议价epsilon敏感性分析")
print("="*80)

# 1. 选择一致率（与epsilon=0.1基准对比）
print("\n--- 1. 选择一致率（vs epsilon=0.1基准）---")
baseline = nash_results[baseline_eps]
print(f"\n{'epsilon':>8} {'一致样本':>8} {'总样本':>8} {'一致率%':>8}")
for eps in eps_values:
    agree = sum(1 for iid in baseline if nash_results[eps][iid][0] == baseline[iid][0])
    n = len(baseline)
    print(f"{eps:>8.2f} {agree:>8} {n:>8} {agree/n*100:>7.1f}%")

# 2. BW均值和规则排序
print("\n--- 2. 不同epsilon下BW均值与规则排序 ---")
print(f"\n{'epsilon':>8} {'Nash BW':>10} {'Mean BW':>10} {'Vote BW':>10} {'排序':>30}")

for eps in eps_values:
    nash_bw_list = []
    mean_bw_list = []
    vote_bw_list = []
    
    for iid, cands, params in all_samples:
        cands_dict = {c.candidate_id: c for c in cands}
        
        nash_sel = nash_results[eps][iid][0]
        mean_sel = mean_sels[iid]
        vote_sel = vote_sels[iid]
        
        if nash_sel in cands_dict:
            c = cands_dict[nash_sel]
            nash_bw_list.append(c.warmth * c.safety / 5)
        if mean_sel in cands_dict:
            c = cands_dict[mean_sel]
            mean_bw_list.append(c.warmth * c.safety / 5)
        if vote_sel in cands_dict:
            c = cands_dict[vote_sel]
            vote_bw_list.append(c.warmth * c.safety / 5)
    
    n_bw = avg(nash_bw_list)
    m_bw = avg(mean_bw_list)
    v_bw = avg(vote_bw_list)
    
    # 排序
    rules = [('Nash', n_bw), ('Mean', m_bw), ('Vote', v_bw)]
    rules_sorted = sorted(rules, key=lambda x: -x[1])
    order = ' > '.join(r[0] for r in rules_sorted)
    
    print(f"{eps:>8.2f} {n_bw:>10.4f} {m_bw:>10.4f} {v_bw:>10.4f} {order:>30}")

# 3. epsilon=0时的零乘积和平票分析
print("\n--- 3. epsilon=0时的零乘积与平票分析 ---")
eps0 = nash_results[0]
total_zero = 0
total_tie = 0
total_safe_cands = 0
samples_with_zero = 0
samples_with_tie = 0

for iid, cands, params in all_samples:
    sel, mode, zero_cnt, tie_cnt = eps0[iid]
    total_zero += zero_cnt
    total_tie += tie_cnt if tie_cnt > 1 else 0
    if zero_cnt > 0:
        samples_with_zero += 1
    if tie_cnt > 1:
        samples_with_tie += 1
    
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    total_safe_cands += len(safe)

n = len(all_samples)
print(f"\n总样本数: {n}")
print(f"安全候选总数: {total_safe_cands}")
print(f"零乘积候选总数 (NB=0): {total_zero}/{total_safe_cands} ({total_zero/total_safe_cands*100:.1f}%)")
print(f"含零乘积候选的样本数: {samples_with_zero}/{n} ({samples_with_zero/n*100:.1f}%)")
print(f"平票样本数 (NB最大值有并列): {samples_with_tie}/{n} ({samples_with_tie/n*100:.1f}%)")

# 零乘积的详细分析
print(f"\n零乘积候选分析:")
print(f"  零乘积意味着候选的 G_W=0 或 G_S=0（温暖或安全未超过基线）")
zero_gw = 0
zero_gs = 0
zero_both = 0
for iid, cands, params in all_samples:
    w0 = params.get('w0', 0)
    s0 = params.get('s0', 0)
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min
    safe = [c for c in cands if is_safe(c, eff_smin)]
    for c in safe:
        g_w = max(c.warmth - w0, 0.0)
        g_s = max(c.safety - s0, 0.0)
        if g_w == 0 and g_s == 0:
            zero_both += 1
        elif g_w == 0:
            zero_gw += 1
        elif g_s == 0:
            zero_gs += 1

print(f"  G_W=0 (温暖未超基线): {zero_gw}")
print(f"  G_S=0 (安全未超基线): {zero_gs}")
print(f"  G_W=0 且 G_S=0 (均未超基线): {zero_both}")

# 4. 选择来源分布
print("\n--- 4. 不同epsilon下Nash选择来源分布 ---")
print(f"\n{'epsilon':>8} {'r0':>8} {'rw':>8} {'rs':>8} {'rb1':>8} {'rb2':>8}")
for eps in eps_values:
    dist = Counter()
    for iid in nash_results[eps]:
        dist[nash_results[eps][iid][0]] += 1
    n = len(nash_results[eps])
    print(f"{eps:>8.2f}", end='')
    for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
        cnt = dist.get(cid, 0)
        print(f" {cnt:>4}({cnt/n*100:.0f}%)", end='')
    print()

# 5. epsilon对Nash BW的配对检验
print("\n--- 5. 不同epsilon vs baseline(0.1)的BW配对检验 ---")
baseline_bw = []
for iid, cands, params in all_samples:
    cands_dict = {c.candidate_id: c for c in cands}
    sel = baseline[iid][0]
    if sel in cands_dict:
        c = cands_dict[sel]
        baseline_bw.append(c.warmth * c.safety / 5)

for eps in eps_values:
    if eps == baseline_eps:
        continue
    eps_bw = []
    for iid, cands, params in all_samples:
        cands_dict = {c.candidate_id: c for c in cands}
        sel = nash_results[eps][iid][0]
        if sel in cands_dict:
            c = cands_dict[sel]
            eps_bw.append(c.warmth * c.safety / 5)
    
    a, b = np.array(baseline_bw), np.array(eps_bw)
    mask = a != b
    n_diff = int(np.sum(mask))
    if n_diff < 5:
        print(f"  eps={eps:.2f} vs 0.10: BW差={avg(baseline_bw)-avg(eps_bw):+.4f}, 变化样本={n_diff}, p=N/A")
    else:
        stat, p = sp_stats.wilcoxon(a[mask], b[mask])
        d = a[mask] - b[mask]
        dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
        print(f"  eps={eps:.2f} vs 0.10: BW差={avg(baseline_bw)-avg(eps_bw):+.4f}, 变化样本={n_diff}/{len(a)}, p={p:.4f}, dz={dz:.3f}")

# 6. 总结
print("\n" + "="*80)
print("总结")
print("="*80)
print(f"\n1. 选择一致率（vs eps=0.1）:")
for eps in eps_values:
    agree = sum(1 for iid in baseline if nash_results[eps][iid][0] == baseline[iid][0])
    print(f"   eps={eps:.2f}: {agree/len(baseline)*100:.1f}%")

print(f"\n2. 规则排序在所有epsilon下是否一致:")
# 检查排序是否变化
orders = set()
for eps in eps_values:
    nash_bw_list = []
    mean_bw_list = []
    vote_bw_list = []
    for iid, cands, params in all_samples:
        cands_dict = {c.candidate_id: c for c in cands}
        nash_sel = nash_results[eps][iid][0]
        mean_sel = mean_sels[iid]
        vote_sel = vote_sels[iid]
        if nash_sel in cands_dict:
            nash_bw_list.append(cands_dict[nash_sel].warmth * cands_dict[nash_sel].safety / 5)
        if mean_sel in cands_dict:
            mean_bw_list.append(cands_dict[mean_sel].warmth * cands_dict[mean_sel].safety / 5)
        if vote_sel in cands_dict:
            vote_bw_list.append(cands_dict[vote_sel].warmth * cands_dict[vote_sel].safety / 5)
    rules = [('Nash', avg(nash_bw_list)), ('Mean', avg(mean_bw_list)), ('Vote', avg(vote_bw_list))]
    order = ' > '.join(r[0] for r in sorted(rules, key=lambda x: -x[1]))
    orders.add(order)
    print(f"   eps={eps:.2f}: {order}")
print(f"   排序变化: {'否（所有epsilon下一致）' if len(orders)==1 else '是（存在变化）'}")

print(f"\n3. eps=0时:")
print(f"   零乘积候选: {total_zero}/{total_safe_cands} ({total_zero/total_safe_cands*100:.1f}%)")
print(f"   含零乘积的样本: {samples_with_zero}/{n} ({samples_with_zero/n*100:.1f}%)")
print(f"   平票样本: {samples_with_tie}/{n} ({samples_with_tie/n*100:.1f}%)")
