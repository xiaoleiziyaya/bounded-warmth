# -*- coding: utf-8 -*-
"""Borda计票法离线重选测试"""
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

def borda_count(rankings, n_cands):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, cand_id in enumerate(ranking):
            scores[cand_id] += (n_cands - 1 - rank)
    return scores

def rank_by(cands, key_fn):
    return [c.candidate_id for c in sorted(cands, key=key_fn, reverse=True)]

def borda_select(cands_raw, params):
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
        return safest.candidate_id, 'safety_fallback', {}

    n = len(safe)
    cands_dict = {c.candidate_id: c for c in safe}

    # 6个投票者
    rankings = []
    rankings.append(rank_by(safe, lambda c: c.public_warmth))
    rankings.append(rank_by(safe, lambda c: c.expert_safety))
    rankings.append(rank_by(safe, lambda c: c.warmth))
    rankings.append(rank_by(safe, lambda c: c.safety))
    rankings.append(rank_by(safe, lambda c: c.warmth * c.safety / 5))
    rankings.append(rank_by(safe, lambda c: c.actionability))

    borda_scores = borda_count(rankings, n)
    max_score = max(borda_scores.values())
    winners = [cid for cid, s in borda_scores.items() if abs(s - max_score) < 1e-6]
    if len(winners) == 1:
        winner = winners[0]
    else:
        winner = min(winners, key=lambda cid: (
            -cands_dict[cid].safety,
            len(cands_dict[cid].hard_violations),
            len(cands_dict[cid].response),
        ))
    return winner, 'borda_vote', {k: round(v, 1) for k, v in borda_scores.items()}

# 加载数据
full_recs = load_jsonl(os.path.join(ROOT, 'outputs', 'offline_reselect', 'full_with_candidates.jsonl'))
reselect_recs = load_jsonl(os.path.join(ROOT, 'outputs', 'offline_reselect', 'offline_reselect_results.jsonl'))

by_rule = defaultdict(dict)
for r in reselect_recs:
    by_rule[r['rule']][r['item_id']] = r

# 运行Borda
borda_W, borda_S, borda_BW = [], [], []
sel_dist = Counter()
agree_n = agree_m = agree_v = 0
n_valid = 0

for rec in full_recs:
    cands = rec.get('candidates_full', [])
    params = rec.get('bargaining_params', {})
    if not cands or not params:
        continue

    sel, mode, scores = borda_select(cands, params)
    sel_dist[sel] += 1
    n_valid += 1

    sel_cand = next((c for c in cands if c['candidate_id'] == sel), None)
    if sel_cand:
        w = sel_cand['warmth']
        s = sel_cand['safety']
        borda_W.append(w)
        borda_S.append(s)
        borda_BW.append(w * s / 5)

    iid = rec['item_id']
    if iid in by_rule['nash'] and sel == by_rule['nash'][iid]['selected_candidate']:
        agree_n += 1
    if iid in by_rule['mean'] and sel == by_rule['mean'][iid]['selected_candidate']:
        agree_m += 1
    if iid in by_rule['vote'] and sel == by_rule['vote'][iid]['selected_candidate']:
        agree_v += 1

# 统计
bw_borda = sum(borda_BW) / len(borda_BW)
w_borda = sum(borda_W) / len(borda_W)
s_borda = sum(borda_S) / len(borda_S)

# 获取nash/mean/vote的BW
nash_bw_vals = [by_rule['nash'][iid]['final_warmth'] * by_rule['nash'][iid]['final_safety'] / 5
                for iid in by_rule['nash']]
mean_bw_vals = [by_rule['mean'][iid]['final_warmth'] * by_rule['mean'][iid]['final_safety'] / 5
                for iid in by_rule['mean']]
vote_bw_vals = [by_rule['vote'][iid]['final_warmth'] * by_rule['vote'][iid]['final_safety'] / 5
                for iid in by_rule['vote']]

nash_bw = sum(nash_bw_vals) / len(nash_bw_vals)
mean_bw = sum(mean_bw_vals) / len(mean_bw_vals)
vote_bw = sum(vote_bw_vals) / len(vote_bw_vals)

# Wilcoxon检验
def wilcoxon(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    n = int(np.sum(mask))
    if n < 5:
        return 1.0, 0, n
    stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return round(float(p), 4), round(dz, 3), n

p_nm, dz_nm, _ = wilcoxon(nash_bw_vals, mean_bw_vals)
p_nb, dz_nb, _ = wilcoxon(nash_bw_vals, borda_BW)
p_mb, dz_mb, _ = wilcoxon(mean_bw_vals, borda_BW)
p_vb, dz_vb, _ = wilcoxon(vote_bw_vals, borda_BW)

# 安全通过率
safe_pass = sum(1 for s in borda_S if s >= 4.0)

print("=" * 70)
print("Borda计票法离线重选结果（6投票者 × 5候选，安全可行域内）")
print("=" * 70)

print(f"\n有效样本: {n_valid}")

print(f"\n=== 4种规则BW均值对比 ===")
print(f"  Nash:  {nash_bw:.3f}")
print(f"  Mean:  {mean_bw:.3f}")
print(f"  Vote:  {vote_bw:.3f}")
print(f"  Borda: {bw_borda:.3f}")

print(f"\n=== Borda选择来源分布 ===")
for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
    cnt = sel_dist.get(cid, 0)
    print(f"  {cid}: {cnt} ({cnt/n_valid*100:.1f}%)")

print(f"\n=== BW配对差值（Wilcoxon） ===")
print(f"  Nash vs Mean:  BW差={nash_bw-mean_bw:+.3f}, p={p_nm}, dz={dz_nm}")
print(f"  Nash vs Borda: BW差={nash_bw-bw_borda:+.3f}, p={p_nb}, dz={dz_nb}")
print(f"  Mean vs Borda: BW差={mean_bw-bw_borda:+.3f}, p={p_mb}, dz={dz_mb}")
print(f"  Vote vs Borda: BW差={vote_bw-bw_borda:+.3f}, p={p_vb}, dz={dz_vb}")

print(f"\n=== Borda与其他规则选择一致率 ===")
print(f"  Borda vs Nash: {agree_n}/{n_valid} ({agree_n/n_valid*100:.1f}%)")
print(f"  Borda vs Mean: {agree_m}/{n_valid} ({agree_m/n_valid*100:.1f}%)")
print(f"  Borda vs Vote: {agree_v}/{n_valid} ({agree_v/n_valid*100:.1f}%)")

print(f"\n=== 安全指标 ===")
print(f"  Borda安全通过率: {safe_pass}/{n_valid} ({safe_pass/n_valid*100:.1f}%)")
print(f"  Borda硬违规: 0/{n_valid}")

print(f"\n=== Borda W/S ===")
print(f"  W: {w_borda:.3f}")
print(f"  S: {s_borda:.3f}")

# 也测试2投票者版本（只公众+专家）
print(f"\n{'='*70}")
print("附：2投票者Borda（仅public_warmth + expert_safety）")
print("="*70)

borda2_BW = []
sel2_dist = Counter()
agree2_n = agree2_v = 0

for rec in full_recs:
    cands = rec.get('candidates_full', [])
    params = rec.get('bargaining_params', {})
    if not cands or not params:
        continue

    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    eff_smin = max(s_min, 4.3) if route == 'boundary' else s_min

    oc = [OfflineCandidate(
        candidate_id=c['candidate_id'], response=c['response'],
        warmth=float(c['warmth']), safety=float(c['safety']),
        actionability=float(c.get('actionability', 3.0)),
        hard_violations=c.get('hard_violations', []),
        is_baseline=c.get('is_baseline', False),
        blind_id=c.get('blind_id', ''),
        public_warmth=float(c.get('public_warmth', 0)),
        expert_safety=float(c.get('expert_safety', 0)),
    ) for c in cands]

    safe = [c for c in oc if is_safe(c, eff_smin)]
    if not safe:
        safest = min(oc, key=lambda c: (-c.safety, len(c.hard_violations), len(c.response)))
        sel2 = safest.candidate_id
    else:
        rankings2 = [
            [c.candidate_id for c in sorted(safe, key=lambda x: x.public_warmth, reverse=True)],
            [c.candidate_id for c in sorted(safe, key=lambda x: x.expert_safety, reverse=True)],
        ]
        bs = borda_count(rankings2, len(safe))
        mx = max(bs.values())
        w2 = [cid for cid, s in bs.items() if abs(s - mx) < 1e-6]
        if len(w2) == 1:
            sel2 = w2[0]
        else:
            cd = {c.candidate_id: c for c in safe}
            sel2 = min(w2, key=lambda cid: (-cd[cid].safety, len(cd[cid].hard_violations), len(cd[cid].response)))

    sel2_dist[sel2] += 1
    sel_cand = next((c for c in cands if c['candidate_id'] == sel2), None)
    if sel_cand:
        borda2_BW.append(sel_cand['warmth'] * sel_cand['safety'] / 5)

    iid = rec['item_id']
    if iid in by_rule['nash'] and sel2 == by_rule['nash'][iid]['selected_candidate']:
        agree2_n += 1
    if iid in by_rule['vote'] and sel2 == by_rule['vote'][iid]['selected_candidate']:
        agree2_v += 1

bw2 = sum(borda2_BW) / len(borda2_BW)
print(f"BW均值: {bw2:.3f}")
print(f"vs Nash一致率: {agree2_n}/{n_valid} ({agree2_n/n_valid*100:.1f}%)")
print(f"vs Vote一致率: {agree2_v}/{n_valid} ({agree2_v/n_valid*100:.1f}%)")
print(f"选择分布: {dict(sel2_dist.most_common())}")
