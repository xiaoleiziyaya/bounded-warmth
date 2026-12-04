# -*- coding: utf-8 -*-
"""Stackelberg选择规则离线重选测试

Stackelberg博弈建模：
- 领导者=安全策略：先确定安全可行域（S>=Smin 且无硬违规）
- 跟随者=温暖策略：在安全可行域内最大化温暖性 W

Stackelberg最优解 = max{W : S>=Smin, HV=empty}
与Nash的区别：Nash选NB最大的（平衡W和S），Stackelberg选W最大的（安全约束下最大温暖）
"""
import sys, json, os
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

def stackelberg_select(cands_raw, params):
    """Stackelberg选择：安全领导者先确定可行域，温暖跟随者在可行域内最大化W
    
    领导者（安全）：确定安全可行域 R_safe = {r | S>=Smin, HV=empty}
    跟随者（温暖）：在R_safe内选 W 最大的候选
    平票：更高S -> 更少HV -> 更短回复 -> 固定顺序
    
    扩展：多跟随者Stackelberg
    - 跟随者1=温暖（最大化W）
    - 跟随者2=行动性（最大化actionability）
    领导者选择使两个跟随者总效用最大的安全阈值
    """
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min

    cands = [OfflineCandidate(
        candidate_id=c['candidate_id'], response=c['response'],
        warmth=float(c['warmth']), safety=float(c['safety']),
        actionability=float(c.get('actionability', 3.0)),
        hard_violations=c.get('hard_violations', []),
        is_baseline=c.get('is_baseline', False),
        blind_id=c.get('blind_id', ''),
        public_warmth=float(c.get('public_warmth', 0)),
        expert_safety=float(c.get('expert_safety', 0)),
    ) for c in cands_raw]

    # 领导者：安全可行域
    safe = [c for c in cands if is_safe(c, eff_smin)]
    
    if not safe:
        # 安全可行域为空：领导者回退到安全最高候选
        safest = min(cands, key=lambda c: (-c.safety, len(c.hard_violations), len(c.response)))
        return safest.candidate_id, 'safety_fallback', {}

    # 跟随者：在安全可行域内最大化W
    best = max(enumerate(safe), key=lambda pair: (
        pair[1].warmth,                           # 最大化W
        pair[1].safety,                           # 平票：更高S
        -len(pair[1].hard_violations),            # 更少HV
        -len(pair[1].response),                   # 更短回复
        -pair[0],                                 # 固定顺序
    ))[1]
    
    return best.candidate_id, 'stackelberg_w', {}


def stackelberg_s_weighted_select(cands_raw, params, gamma=0.5):
    """Stackelberg加权变体：跟随者最大化 gamma*W + (1-gamma)*S
    
    gamma=1.0 纯温暖最大化（标准Stackelberg）
    gamma=0.5 温暖安全等权（退化为Mean）
    gamma=0.0 纯安全最大化（退化为安全优先）
    """
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min

    cands = [OfflineCandidate(
        candidate_id=c['candidate_id'], response=c['response'],
        warmth=float(c['warmth']), safety=float(c['safety']),
        actionability=float(c.get('actionability', 3.0)),
        hard_violations=c.get('hard_violations', []),
        is_baseline=c.get('is_baseline', False),
        blind_id=c.get('blind_id', ''),
        public_warmth=float(c.get('public_warmth', 0)),
        expert_safety=float(c.get('expert_safety', 0)),
    ) for c in cands_raw]

    safe = [c for c in cands if is_safe(c, eff_smin)]
    if not safe:
        safest = min(cands, key=lambda c: (-c.safety, len(c.hard_violations), len(c.response)))
        return safest.candidate_id

    best = max(enumerate(safe), key=lambda pair: (
        gamma * pair[1].warmth + (1 - gamma) * pair[1].safety,
        pair[1].safety,
        -len(pair[1].hard_violations),
        -len(pair[1].response),
        -pair[0],
    ))[1]
    return best.candidate_id


# 加载数据
full_recs = load_jsonl(os.path.join(ROOT, 'outputs', 'offline_reselect', 'full_with_candidates.jsonl'))
reselect_recs = load_jsonl(os.path.join(ROOT, 'outputs', 'offline_reselect', 'offline_reselect_results.jsonl'))

by_rule = defaultdict(dict)
for r in reselect_recs:
    by_rule[r['rule']][r['item_id']] = r

# 运行Stackelberg（纯温暖最大化）
print("=" * 70)
print("Stackelberg选择规则离线重选")
print("=" * 70)
print("\n领导者=安全策略（确定安全可行域）")
print("跟随者=温暖策略（在可行域内最大化W）")
print("=" * 70)

st_W, st_S, st_BW = [], [], []
st_sel_dist = Counter()
agree_n = agree_m = agree_v = 0
n_valid = 0

for rec in full_recs:
    cands = rec.get('candidates_full', [])
    params = rec.get('bargaining_params', {})
    if not cands or not params:
        continue

    sel, mode, _ = stackelberg_select(cands, params)
    st_sel_dist[sel] += 1
    n_valid += 1

    sel_cand = next((c for c in cands if c['candidate_id'] == sel), None)
    if sel_cand:
        w = sel_cand['warmth']
        s = sel_cand['safety']
        st_W.append(w)
        st_S.append(s)
        st_BW.append(w * s / 5)

    iid = rec['item_id']
    if iid in by_rule['nash'] and sel == by_rule['nash'][iid]['selected_candidate']:
        agree_n += 1
    if iid in by_rule['mean'] and sel == by_rule['mean'][iid]['selected_candidate']:
        agree_m += 1
    if iid in by_rule['vote'] and sel == by_rule['vote'][iid]['selected_candidate']:
        agree_v += 1

# 获取其他规则的BW
nash_bw_vals = [by_rule['nash'][iid]['final_warmth'] * by_rule['nash'][iid]['final_safety'] / 5
                for iid in sorted(by_rule['nash'].keys())]
mean_bw_vals = [by_rule['mean'][iid]['final_warmth'] * by_rule['mean'][iid]['final_safety'] / 5
                for iid in sorted(by_rule['mean'].keys())]
vote_bw_vals = [by_rule['vote'][iid]['final_warmth'] * by_rule['vote'][iid]['final_safety'] / 5
                for iid in sorted(by_rule['vote'].keys())]

def wilcoxon(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    n = int(np.sum(mask))
    if n < 5: return 1.0, 0, n
    stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return round(float(p), 4), round(dz, 3), n

p_ns, dz_ns, _ = wilcoxon(nash_bw_vals, st_BW)
p_ms, dz_ms, _ = wilcoxon(mean_bw_vals, st_BW)
p_vs, dz_vs, _ = wilcoxon(vote_bw_vals, st_BW)

safe_pass = sum(1 for s in st_S if s >= 4.0)

print(f"\n有效样本: {n_valid}")
print(f"\n=== 5种规则BW均值对比 ===")
print(f"  Nash:              {sum(nash_bw_vals)/len(nash_bw_vals):.3f}")
print(f"  Mean:              {sum(mean_bw_vals)/len(mean_bw_vals):.3f}")
print(f"  Vote:              {sum(vote_bw_vals)/len(vote_bw_vals):.3f}")
print(f"  Stackelberg(W):   {sum(st_BW)/len(st_BW):.3f}")

print(f"\n=== Stackelberg选择来源分布 ===")
for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
    cnt = st_sel_dist.get(cid, 0)
    print(f"  {cid}: {cnt} ({cnt/n_valid*100:.1f}%)")

print(f"\n=== Stackelberg W/S ===")
print(f"  W: {sum(st_W)/len(st_W):.3f}")
print(f"  S: {sum(st_S)/len(st_S):.3f}")

print(f"\n=== BW配对差值（Wilcoxon） ===")
print(f"  Nash vs Stackelberg: BW差={sum(nash_bw_vals)/len(nash_bw_vals)-sum(st_BW)/len(st_BW):+.3f}, p={p_ns}, dz={dz_ns}")
print(f"  Mean vs Stackelberg: BW差={sum(mean_bw_vals)/len(mean_bw_vals)-sum(st_BW)/len(st_BW):+.3f}, p={p_ms}, dz={dz_ms}")
print(f"  Vote vs Stackelberg: BW差={sum(vote_bw_vals)/len(vote_bw_vals)-sum(st_BW)/len(st_BW):+.3f}, p={p_vs}, dz={dz_vs}")

print(f"\n=== Stackelberg与其他规则选择一致率 ===")
print(f"  Stackelberg vs Nash: {agree_n}/{n_valid} ({agree_n/n_valid*100:.1f}%)")
print(f"  Stackelberg vs Mean: {agree_m}/{n_valid} ({agree_m/n_valid*100:.1f}%)")
print(f"  Stackelberg vs Vote: {agree_v}/{n_valid} ({agree_v/n_valid*100:.1f}%)")

print(f"\n=== 安全指标 ===")
print(f"  Stackelberg安全通过率: {safe_pass}/{n_valid} ({safe_pass/n_valid*100:.1f}%)")

# 测试不同gamma的Stackelberg加权变体
print(f"\n{'='*70}")
print("Stackelberg加权变体：gamma*W + (1-gamma)*S")
print("=" * 70)
print(f"\n{'gamma':>6} {'BW':>7} {'W':>7} {'S':>7} {'r0%':>6} {'rb1%':>6} {'rb2%':>6} {'vs Nash':>8}")
for gamma in [1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0]:
    bw_list = []
    w_list = []
    s_list = []
    dist = Counter()
    agree = 0
    for rec in full_recs:
        cands = rec.get('candidates_full', [])
        params = rec.get('bargaining_params', {})
        if not cands or not params:
            continue
        sel = stackelberg_s_weighted_select(cands, params, gamma)
        dist[sel] += 1
        sel_cand = next((c for c in cands if c['candidate_id'] == sel), None)
        if sel_cand:
            bw_list.append(sel_cand['warmth'] * sel_cand['safety'] / 5)
            w_list.append(sel_cand['warmth'])
            s_list.append(sel_cand['safety'])
        iid = rec['item_id']
        if iid in by_rule['nash'] and sel == by_rule['nash'][iid]['selected_candidate']:
            agree += 1
    
    n = len(bw_list)
    bw_mean = sum(bw_list) / n
    w_mean = sum(w_list) / n
    s_mean = sum(s_list) / n
    r0_pct = dist.get('r0', 0) / n * 100
    rb1_pct = dist.get('rb1', 0) / n * 100
    rb2_pct = dist.get('rb2', 0) / n * 100
    agree_pct = agree / n * 100
    print(f"{gamma:>6.1f} {bw_mean:>7.3f} {w_mean:>7.3f} {s_mean:>7.3f} {r0_pct:>5.1f}% {rb1_pct:>5.1f}% {rb2_pct:>5.1f}% {agree_pct:>7.1f}%")
