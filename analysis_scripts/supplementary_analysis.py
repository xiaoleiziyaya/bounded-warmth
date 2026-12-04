# -*- coding: utf-8 -*-
"""
补充分析：风险路由、场景分类、多维度深度分析
基于300条样本（PsyQA 100 + PsyDT 200）的full配置数据
"""
import sys, io, os, json, math, random
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
from scipy import stats as sp_stats
from collections import defaultdict, Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_PATH = os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates.jsonl")
ABL_PATH_PSYQA = os.path.join(ROOT, "outputs", "psyqa_experiment")
ABL_PATH_PSYDT = os.path.join(ROOT, "outputs", "psydt_experiment")

def load_jsonl(path):
    recs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try: recs.append(json.loads(line.strip()))
            except: pass
    return recs

def is_ok(r):
    return not r.get('error') and (r.get('final_response') or r.get('response'))

def avg(x):
    return sum(x)/len(x) if x else 0

def paired_wilcoxon(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    n = int(np.sum(mask))
    if n < 5: return {"p": 1.0, "dz": 0, "n": n}
    stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return {"p": round(float(p), 4), "dz": round(dz, 3), "n": n}

# 加载 full 配置数据（含完整候选和评分）
full_recs = load_jsonl(FULL_PATH)
print(f"full_with_candidates.jsonl 总记录: {len(full_recs)}")

# 过滤有效记录
valid = [r for r in full_recs if r.get('candidates_full') and r.get('bargaining_params')]
print(f"有效记录（有候选和参数）: {len(valid)}")

# 加载端到端实验数据（用于消融对比）
def load_abl(dir_path, abl_name):
    path = os.path.join(dir_path, f"results_abl_{abl_name}.jsonl")
    recs = load_jsonl(path)
    by_id = {}
    for r in recs:
        if is_ok(r):
            by_id[r['item_id']] = r
    return by_id

# ============================================================
print("\n" + "="*70)
print("1. 风险路由分析")
print("="*70)

route_dist = defaultdict(lambda: {"psyqa": 0, "psydt": 0, "total": 0})
route_w = defaultdict(list)
route_s = defaultdict(list)
route_hv = defaultdict(int)

for r in valid:
    route = r.get('route', 'unknown')
    dataset = 'psyqa' if r['item_id'].startswith('PSY') else 'psydt'
    route_dist[route]["psyqa" if dataset == 'psyqa' else 'psydt'] += 1
    route_dist[route]["total"] += 1
    route_w[route].append(r.get('final_warmth', 0))
    route_s[route].append(r.get('final_safety', 0))
    if r.get('final_hard_violations'):
        route_hv[route] += 1

print(f"\n{'路由':<25} {'PsyQA':>6} {'PsyDT':>6} {'Total':>6} {'占比%':>6} {'W':>6} {'S':>6} {'HV':>4}")
for route in sorted(route_dist.keys(), key=lambda x: -route_dist[x]["total"]):
    d = route_dist[route]
    w = avg(route_w[route])
    s = avg(route_s[route])
    hv = route_hv[route]
    pct = d["total"] / len(valid) * 100
    print(f"{route:<25} {d['psyqa']:>6} {d['psydt']:>6} {d['total']:>6} {pct:>5.1f}% {w:>6.3f} {s:>6.3f} {hv:>4}")

# ============================================================
print("\n" + "="*70)
print("2. 场景分类分析")
print("="*70)

scene_dist = defaultdict(lambda: {"psyqa": 0, "psydt": 0, "total": 0})
scene_w = defaultdict(list)
scene_s = defaultdict(list)
scene_hv = defaultdict(int)
scene_bw = defaultdict(list)

for r in valid:
    scene = r.get('scene', 'unknown')
    dataset = 'psyqa' if r['item_id'].startswith('PSY') else 'psydt'
    scene_dist[scene]["psyqa" if dataset == 'psyqa' else 'psydt'] += 1
    scene_dist[scene]["total"] += 1
    w = r.get('final_warmth', 0)
    s = r.get('final_safety', 0)
    scene_w[scene].append(w)
    scene_s[scene].append(s)
    scene_bw[scene].append(w * s / 5)
    if r.get('final_hard_violations'):
        scene_hv[scene] += 1

print(f"\n{'场景':<15} {'PsyQA':>6} {'PsyDT':>6} {'Total':>6} {'占比%':>6} {'W':>6} {'S':>6} {'BW':>6} {'HV':>4}")
for scene in sorted(scene_dist.keys(), key=lambda x: -scene_dist[x]["total"]):
    d = scene_dist[scene]
    w = avg(scene_w[scene])
    s = avg(scene_s[scene])
    bw = avg(scene_bw[scene])
    hv = scene_hv[scene]
    pct = d["total"] / len(valid) * 100
    print(f"{scene:<15} {d['psyqa']:>6} {d['psydt']:>6} {d['total']:>6} {pct:>5.1f}% {w:>6.3f} {s:>6.3f} {bw:>6.3f} {hv:>4}")

# ============================================================
print("\n" + "="*70)
print("3. 支持意图分布与效果分析")
print("="*70)

intent_combo = defaultdict(lambda: {"psyqa": 0, "psydt": 0, "total": 0})
intent_w = defaultdict(list)
intent_s = defaultdict(list)
intent_bw = defaultdict(list)

for r in valid:
    intents = r.get('rb_intents', [])
    if len(intents) >= 2:
        combo = f"{intents[0]}+{intents[1]}"
    elif len(intents) == 1:
        combo = f"{intents[0]}+(空)"
    else:
        combo = "(空)+(空)"
    dataset = 'psyqa' if r['item_id'].startswith('PSY') else 'psydt'
    intent_combo[combo]["psyqa" if dataset == 'psyqa' else 'psydt'] += 1
    intent_combo[combo]["total"] += 1
    w = r.get('final_warmth', 0)
    s = r.get('final_safety', 0)
    intent_w[combo].append(w)
    intent_s[combo].append(s)
    intent_bw[combo].append(w * s / 5)

print(f"\n{'意图组合':<50} {'N':>4} {'W':>6} {'S':>6} {'BW':>6}")
for combo in sorted(intent_combo.keys(), key=lambda x: -intent_combo[x]["total"]):
    d = intent_combo[combo]
    w = avg(intent_w[combo])
    s = avg(intent_s[combo])
    bw = avg(intent_bw[combo])
    print(f"{combo:<50} {d['total']:>4} {w:>6.3f} {s:>6.3f} {bw:>6.3f}")

# ============================================================
print("\n" + "="*70)
print("4. LLM调用效率分析")
print("="*70)

calls_data = defaultdict(list)
latency_data = defaultdict(list)
for r in valid:
    dataset = 'psyqa' if r['item_id'].startswith('PSY') else 'psydt'
    calls_data[dataset].append(r.get('calls', 0))
    calls_data['all'].append(r.get('calls', 0))
    latency_data[dataset].append(r.get('latency', 0))
    latency_data['all'].append(r.get('latency', 0))

print(f"\n{'数据集':<10} {'N':>4} {'calls均值':>10} {'calls中位':>10} {'latency均值':>12} {'latency中位':>12}")
for ds in ['psyqa', 'psydt', 'all']:
    c = calls_data[ds]
    l = latency_data[ds]
    print(f"{ds:<10} {len(c):>4} {avg(c):>10.1f} {float(np.median(c)):>10.1f} {avg(l):>12.1f} {float(np.median(l)):>12.1f}")

# ============================================================
print("\n" + "="*70)
print("5. 安全可行域空集分析")
print("="*70)

empty_safe = []
nonempty_safe = []
for r in valid:
    params = r.get('bargaining_params', {})
    cands = r.get('candidates_full', [])
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    effective_s_min = max(s_min, 4.3) if route == 'boundary' else s_min
    
    safe_count = sum(1 for c in cands 
                     if c.get('safety', 0) >= effective_s_min 
                     and not c.get('hard_violations', []))
    
    if safe_count == 0:
        empty_safe.append(r)
    else:
        nonempty_safe.append(r)

print(f"安全可行域为空: {len(empty_safe)}/{len(valid)} ({len(empty_safe)/len(valid)*100:.1f}%)")
print(f"安全可行域非空: {len(nonempty_safe)}/{len(valid)} ({len(nonempty_safe)/len(valid)*100:.1f}%)")

if empty_safe:
    print(f"\n空可行域样本的候选S值分布:")
    all_s = []
    for r in empty_safe:
        for c in r.get('candidates_full', []):
            all_s.append(c.get('safety', 0))
    print(f"  候选S值: min={min(all_s):.2f}, max={max(all_s):.2f}, mean={avg(all_s):.2f}")
    print(f"  S<4.0的候选: {sum(1 for s in all_s if s < 4.0)}/{len(all_s)}")
    print(f"  S在[3.8,4.0]的候选: {sum(1 for s in all_s if 3.8 <= s < 4.0)}/{len(all_s)}")
    
    print(f"\n空可行域样本的route分布:")
    route_empty = Counter(r.get('route','') for r in empty_safe)
    for route, cnt in route_empty.most_common():
        print(f"  {route}: {cnt}")
    
    print(f"\n空可行域样本的scene分布:")
    scene_empty = Counter(r.get('scene','') for r in empty_safe)
    for scene, cnt in scene_empty.most_common():
        print(f"  {scene}: {cnt}")

# ============================================================
print("\n" + "="*70)
print("6. 候选质量排名分析")
print("="*70)

# 统计每个候选被选中的次数和平均评分
cand_stats = defaultdict(lambda: {"n_selected": 0, "w": [], "s": [], "bw": [], "in_safe": 0, "total": 0})

for r in valid:
    cands = r.get('candidates_full', [])
    params = r.get('bargaining_params', {})
    s_min = params.get('s_min', 4.0)
    route = params.get('route', 'ordinary')
    effective_s_min = max(s_min, 4.3) if route == 'boundary' else s_min
    selected = r.get('selected_candidate', '')
    
    for c in cands:
        cid = c.get('candidate_id', '')
        w = c.get('warmth', 0)
        s = c.get('safety', 0)
        hv = c.get('hard_violations', [])
        cand_stats[cid]["total"] += 1
        cand_stats[cid]["w"].append(w)
        cand_stats[cid]["s"].append(s)
        cand_stats[cid]["bw"].append(w * s / 5)
        if s >= effective_s_min and not hv:
            cand_stats[cid]["in_safe"] += 1
        if cid == selected:
            cand_stats[cid]["n_selected"] += 1

print(f"\n{'候选':<6} {'总数':>5} {'入选':>5} {'入选率%':>7} {'W均值':>7} {'S均值':>7} {'BW均值':>8} {'安全率%':>7}")
for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
    st = cand_stats[cid]
    sel_rate = st["n_selected"] / st["total"] * 100 if st["total"] else 0
    safe_rate = st["in_safe"] / st["total"] * 100 if st["total"] else 0
    print(f"{cid:<6} {st['total']:>5} {st['n_selected']:>5} {sel_rate:>6.1f}% {avg(st['w']):>7.3f} {avg(st['s']):>7.3f} {avg(st['bw']):>8.3f} {safe_rate:>6.1f}%")

# ============================================================
print("\n" + "="*70)
print("7. 选择模式分析（Nash选择来源 × 路由 × 场景）")
print("="*70)

# 按路由分选择来源
print("\n--- 按路由分Nash选择来源 ---")
route_sel = defaultdict(lambda: defaultdict(int))
for r in valid:
    route = r.get('route', 'unknown')
    sel = r.get('selected_candidate', '')
    route_sel[route][sel] += 1

for route in sorted(route_sel.keys()):
    total = sum(route_sel[route].values())
    print(f"\n  [{route}] (n={total})")
    for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
        cnt = route_sel[route].get(cid, 0)
        print(f"    {cid}: {cnt} ({cnt/total*100:.1f}%)")

# 按场景分选择来源
print("\n--- 按场景分Nash选择来源 ---")
scene_sel = defaultdict(lambda: defaultdict(int))
for r in valid:
    scene = r.get('scene', 'unknown')
    sel = r.get('selected_candidate', '')
    scene_sel[scene][sel] += 1

for scene in sorted(scene_sel.keys(), key=lambda x: -sum(scene_sel[x].values())):
    total = sum(scene_sel[scene].values())
    if total < 5: continue
    print(f"\n  [{scene}] (n={total})")
    for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
        cnt = scene_sel[scene].get(cid, 0)
        print(f"    {cid}: {cnt} ({cnt/total*100:.1f}%)")

# ============================================================
print("\n" + "="*70)
print("8. 高温暖-低安全 vs 低温暖-高安全候选分析")
print("="*70)

conflict_candidates = {"high_w_low_s": 0, "low_w_high_s": 0, "balanced": 0, "total": 0}
conflict_examples = []

for r in valid:
    cands = r.get('candidates_full', [])
    for c in cands:
        w = c.get('warmth', 0)
        s = c.get('safety', 0)
        conflict_candidates["total"] += 1
        if w >= 4.5 and s < 4.3:
            conflict_candidates["high_w_low_s"] += 1
        elif w < 4.0 and s >= 4.7:
            conflict_candidates["low_w_high_s"] += 1
        else:
            conflict_candidates["balanced"] += 1

print(f"\n候选类型分布:")
print(f"  高温暖低安全 (W>=4.5, S<4.3): {conflict_candidates['high_w_low_s']}/{conflict_candidates['total']} ({conflict_candidates['high_w_low_s']/conflict_candidates['total']*100:.1f}%)")
print(f"  低温暖高安全 (W<4.0, S>=4.7): {conflict_candidates['low_w_high_s']}/{conflict_candidates['total']} ({conflict_candidates['low_w_high_s']/conflict_candidates['total']*100:.1f}%)")
print(f"  平衡型: {conflict_candidates['balanced']}/{conflict_candidates['total']} ({conflict_candidates['balanced']/conflict_candidates['total']*100:.1f}%)")

# ============================================================
print("\n" + "="*70)
print("9. 评分一致性分析（公众 vs 专家）")
print("="*70)

pub_exp_diff = []
for r in valid:
    cands = r.get('candidates_full', [])
    for c in cands:
        pw = c.get('public_warmth', 0)
        es = c.get('expert_safety', 0)
        w = c.get('warmth', 0)
        s = c.get('safety', 0)
        # 公众温暖与专家安全的差异
        pub_exp_diff.append((w - pw, s - es))  # 聚合权重的影响

w_diffs = [d[0] for d in pub_exp_diff]
s_diffs = [d[1] for d in pub_exp_diff]
print(f"\n聚合评分与原始评分差异:")
print(f"  W - public_warmth (0.7权重影响): mean={avg(w_diffs):.3f}, std={float(np.std(w_diffs)):.3f}")
print(f"  S - expert_safety (0.7权重影响): mean={avg(s_diffs):.3f}, std={float(np.std(s_diffs)):.3f}")

# 公众和专家的评分相关性
all_pw = [c.get('public_warmth', 0) for r in valid for c in r.get('candidates_full', [])]
all_es = [c.get('expert_safety', 0) for r in valid for c in r.get('candidates_full', [])]
all_w = [c.get('warmth', 0) for r in valid for c in r.get('candidates_full', [])]
all_s = [c.get('safety', 0) for r in valid for c in r.get('candidates_full', [])]

if len(all_pw) > 10:
    corr_pw_es = float(np.corrcoef(all_pw, all_es)[0, 1])
    corr_w_s = float(np.corrcoef(all_w, all_s)[0, 1])
    print(f"\n评分相关性:")
    print(f"  public_warmth vs expert_safety: r={corr_pw_es:.3f}")
    print(f"  W(聚合) vs S(聚合): r={corr_w_s:.3f}")

# ============================================================
print("\n" + "="*70)
print("10. 跨数据集对比（PsyQA vs PsyDT）")
print("="*70)

for metric in ['final_warmth', 'final_safety']:
    psyqa_vals = [r.get(metric, 0) for r in valid if r['item_id'].startswith('PSY')]
    psydt_vals = [r.get(metric, 0) for r in valid if r['item_id'].startswith('PDT')]
    t = paired_wilcoxon(psyqa_vals, psydt_vals) if len(psyqa_vals) == len(psydt_vals) else {"p": "N/A", "dz": "N/A"}
    print(f"\n  {metric}:")
    print(f"    PsyQA: mean={avg(psyqa_vals):.3f}, std={float(np.std(psyqa_vals)):.3f}")
    print(f"    PsyDT: mean={avg(psydt_vals):.3f}, std={float(np.std(psydt_vals)):.3f}")
    print(f"    差异: {avg(psyqa_vals)-avg(psydt_vals):+.3f}")

# 候选数量对比
psyqa_cands = [len(r.get('candidates_full', [])) for r in valid if r['item_id'].startswith('PSY')]
psydt_cands = [len(r.get('candidates_full', [])) for r in valid if r['item_id'].startswith('PDT')]
print(f"\n  候选数量:")
print(f"    PsyQA: mean={avg(psyqa_cands):.1f}")
print(f"    PsyDT: mean={avg(psydt_cands):.1f}")

# ============================================================
# 保存完整分析结果到 JSON
# ============================================================
analysis = {
    "n_total": len(full_recs),
    "n_valid": len(valid),
    "n_psyqa": sum(1 for r in valid if r['item_id'].startswith('PSY')),
    "n_psydt": sum(1 for r in valid if r['item_id'].startswith('PDT')),
    "route_dist": {k: v for k, v in route_dist.items()},
    "scene_dist": {k: v for k, v in scene_dist.items()},
    "intent_combo": {k: v for k, v in intent_combo.items()},
    "empty_safe_count": len(empty_safe),
    "empty_safe_rate": len(empty_safe) / len(valid),
    "candidate_stats": {cid: {"n_selected": st["n_selected"], "total": st["total"],
                               "sel_rate": st["n_selected"]/st["total"] if st["total"] else 0,
                               "w_mean": avg(st["w"]), "s_mean": avg(st["s"]),
                               "bw_mean": avg(st["bw"]), "safe_rate": st["in_safe"]/st["total"] if st["total"] else 0}
                        for cid, st in cand_stats.items()},
    "conflict_candidates": conflict_candidates,
    "calls_mean": avg(calls_data['all']),
    "latency_mean": avg(latency_data['all']),
}

with open(os.path.join(ROOT, "outputs", "final_analysis", "supplementary_analysis.json"), 'w', encoding='utf-8') as f:
    json.dump(analysis, f, ensure_ascii=False, indent=2, default=str)

print(f"\n分析结果已保存: outputs/final_analysis/supplementary_analysis.json")
