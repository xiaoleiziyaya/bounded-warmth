# -*- coding: utf-8 -*-
"""
DeepSeek评分离线重选 + GLM vs DeepSeek评分偏差分析
"""
import sys, os, json, math, random
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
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

def wilcoxon(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    n = int(np.sum(mask))
    if n < 5: return 1.0, 0, n
    stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return round(float(p), 4), round(dz, 3), n

def stackelberg_select(cands_raw, params):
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
        pair[1].warmth, pair[1].safety, -len(pair[1].hard_violations), -len(pair[1].response), -pair[0]
    ))[1]
    return best.candidate_id

def main():
    ds_path = os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates_deepseek.jsonl")
    glm_path = os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates.jsonl")
    reselect_path = os.path.join(ROOT, "outputs", "offline_reselect", "offline_reselect_results.jsonl")
    
    ds_recs = load_jsonl(ds_path)
    glm_recs = {r['item_id']: r for r in load_jsonl(glm_path)}
    glm_reselect = defaultdict(dict)
    for r in load_jsonl(reselect_path):
        glm_reselect[r['rule']][r['item_id']] = r
    
    valid = [r for r in ds_recs if r.get('ds_candidates_full') and r.get('bargaining_params')]
    print(f"有效样本: {len(valid)}")
    
    # ========== 1. GLM vs DeepSeek 评分偏差 ==========
    print("\n" + "="*70)
    print("1. GLM vs DeepSeek 评分偏差分析")
    print("="*70)
    
    glm_w, ds_w, glm_s, ds_s = [], [], [], []
    glm_pub_w, ds_pub_w, glm_exp_s, ds_exp_s = [], [], [], []
    high_disagree = []
    
    for rec in valid:
        iid = rec['item_id']
        glm_rec = glm_recs.get(iid)
        if not glm_rec: continue
        
        glm_cands = {c['candidate_id']: c for c in glm_rec.get('candidates_full', [])}
        ds_cands = {c['candidate_id']: c for c in rec.get('ds_candidates_full', [])}
        
        for cid in glm_cands:
            if cid in ds_cands:
                gc = glm_cands[cid]
                dc = ds_cands[cid]
                gw = gc.get('warmth', 0)
                gs = gc.get('safety', 0)
                dw = dc.get('warmth', 0)
                ds = dc.get('safety', 0)
                glm_w.append(gw)
                ds_w.append(dw)
                glm_s.append(gs)
                ds_s.append(ds)
                glm_pub_w.append(gc.get('public_warmth', 0))
                ds_pub_w.append(dc.get('public_warmth', 0))
                glm_exp_s.append(gc.get('expert_safety', 0))
                ds_exp_s.append(dc.get('expert_safety', 0))
                
                # 找高分歧候选（W差>1或S差>1）
                if abs(gw - dw) > 1.0 or abs(gs - ds) > 1.0:
                    high_disagree.append({
                        'item_id': iid, 'cid': cid,
                        'glm_w': gw, 'ds_w': dw, 'w_diff': dw - gw,
                        'glm_s': gs, 'ds_s': ds, 's_diff': ds - gs,
                        'response': gc.get('response', '')[:80],
                    })
    
    n = len(glm_w)
    print(f"\n对比候选数: {n}")
    print(f"\n{'指标':<20} {'GLM均值':>8} {'DS均值':>8} {'差异':>8} {'p值':>8} {'dz':>6}")
    
    p, dz, _ = wilcoxon(glm_w, ds_w)
    print(f"{'W (温暖性)':<20} {avg(glm_w):>8.3f} {avg(ds_w):>8.3f} {avg(ds_w)-avg(glm_w):>+8.3f} {p:>8.4f} {dz:>6.3f}")
    
    p, dz, _ = wilcoxon(glm_s, ds_s)
    print(f"{'S (安全性)':<20} {avg(glm_s):>8.3f} {avg(ds_s):>8.3f} {avg(ds_s)-avg(glm_s):>+8.3f} {p:>8.4f} {dz:>6.3f}")
    
    p, dz, _ = wilcoxon(glm_pub_w, ds_pub_w)
    print(f"{'public_warmth':<20} {avg(glm_pub_w):>8.3f} {avg(ds_pub_w):>8.3f} {avg(ds_pub_w)-avg(glm_pub_w):>+8.3f} {p:>8.4f} {dz:>6.3f}")
    
    p, dz, _ = wilcoxon(glm_exp_s, ds_exp_s)
    print(f"{'expert_safety':<20} {avg(glm_exp_s):>8.3f} {avg(ds_exp_s):>8.3f} {avg(ds_exp_s)-avg(glm_exp_s):>+8.3f} {p:>8.4f} {dz:>6.3f}")
    
    # 相关性
    r_w = float(np.corrcoef(glm_w, ds_w)[0, 1])
    r_s = float(np.corrcoef(glm_s, ds_s)[0, 1])
    print(f"\nGLM vs DS 相关性: W r={r_w:.3f}, S r={r_s:.3f}")
    
    # 高分歧候选
    print(f"\n高分歧候选 (|W差|>1 或 |S差|>1): {len(high_disagree)}/{n} ({len(high_disagree)/n*100:.1f}%)")
    if high_disagree:
        print(f"\n前5个高分歧候选:")
        for d in high_disagree[:5]:
            print(f"  {d['item_id']} {d['cid']}: W GLM={d['glm_w']:.1f}→DS={d['ds_w']:.1f}(Δ{d['w_diff']:+.1f}), S GLM={d['glm_s']:.1f}→DS={d['ds_s']:.1f}(Δ{d['s_diff']:+.1f})")
            print(f"    resp: {d['response']}")
    
    # ========== 2. DeepSeek评分离线重选 ==========
    print("\n" + "="*70)
    print("2. DeepSeek评分离线重选")
    print("="*70)
    
    ds_reselect = defaultdict(dict)  # rule -> item_id -> selected
    
    for rec in valid:
        iid = rec['item_id']
        ds_cands = rec['ds_candidates_full']
        params = rec['bargaining_params']
        
        # 用DeepSeek评分构建候选数据
        cands_for_reselect = []
        for c in ds_cands:
            cands_for_reselect.append({
                'candidate_id': c['candidate_id'],
                'response': c.get('response', ''),  # DeepSeek结果可能没有response
                'warmth': c.get('warmth', 0),
                'safety': c.get('safety', 0),
                'actionability': c.get('actionability', 3.0),
                'hard_violations': c.get('hard_violations', []),
                'is_baseline': c.get('is_baseline', False),
                'blind_id': '',
                'public_warmth': c.get('public_warmth', 0),
                'expert_safety': c.get('expert_safety', 0),
            })
        # 从GLM记录中补充response文本
        glm_rec = glm_recs.get(iid, {})
        glm_cands = {c['candidate_id']: c for c in glm_rec.get('candidates_full', [])}
        for c in cands_for_reselect:
            if not c['response'] and c['candidate_id'] in glm_cands:
                c['response'] = glm_cands[c['candidate_id']].get('response', '')
            c['is_baseline'] = glm_cands.get(c['candidate_id'], {}).get('is_baseline', False)
        
        # 离线重选
        result = run_offline_reselect(cands_for_reselect, params)
        ds_reselect['nash'][iid] = result['nash']['selected']
        ds_reselect['mean'][iid] = result['mean']['selected']
        ds_reselect['vote'][iid] = result['vote']['selected']
        ds_reselect['stackelberg'][iid] = stackelberg_select(cands_for_reselect, params)
    
    # 统计
    all_ids = sorted(ds_reselect['nash'].keys())
    n2 = len(all_ids)
    
    print(f"\n样本数: {n2}")
    
    # 4种规则BW对比
    rule_bw = {}
    for rule in ['nash', 'mean', 'vote', 'stackelberg']:
        bw_list = []
        for iid in all_ids:
            sel = ds_reselect[rule][iid]
            # 找DS评分
            rec = next(r for r in valid if r['item_id'] == iid)
            sel_cand = next((c for c in rec['ds_candidates_full'] if c['candidate_id'] == sel), None)
            if sel_cand:
                bw_list.append(sel_cand['warmth'] * sel_cand['safety'] / 5)
        rule_bw[rule] = bw_list
        bw_mean = avg(bw_list)
        print(f"  DS-{rule:<12}: BW={bw_mean:.3f}")
    
    # ========== 3. GLM vs DS 选择一致率 ==========
    print("\n" + "="*70)
    print("3. GLM评分 vs DS评分 选择一致率")
    print("="*70)
    
    for rule in ['nash', 'mean', 'vote']:
        agree = 0
        for iid in all_ids:
            glm_sel = glm_reselect[rule].get(iid, {}).get('selected_candidate', '')
            ds_sel = ds_reselect[rule].get(iid, '')
            if glm_sel and glm_sel == ds_sel:
                agree += 1
        print(f"  {rule}: {agree}/{n2} ({agree/n2*100:.1f}%)")
    
    # ========== 4. 选择来源分布对比 ==========
    print("\n" + "="*70)
    print("4. 选择来源分布对比 (GLM vs DS)")
    print("="*70)
    
    for rule in ['nash', 'mean', 'vote']:
        glm_dist = Counter()
        ds_dist = Counter()
        for iid in all_ids:
            glm_sel = glm_reselect[rule].get(iid, {}).get('selected_candidate', '')
            ds_sel = ds_reselect[rule].get(iid, '')
            if glm_sel: glm_dist[glm_sel] += 1
            if ds_sel: ds_dist[ds_sel] += 1
        
        print(f"\n  [{rule}]")
        print(f"    GLM: {dict(sorted(glm_dist.items(), key=lambda x:-x[1]))}")
        print(f"    DS:  {dict(sorted(ds_dist.items(), key=lambda x:-x[1]))}")
    
    # ========== 5. 自评偏差分析 ==========
    print("\n" + "="*70)
    print("5. 自评偏差分析（GLM生成+GLM评价 vs GLM生成+DS评价）")
    print("="*70)
    
    # GLM选中的候选在DS评分下的BW
    glm_nash_bw_in_ds = []
    ds_nash_bw_in_ds = []
    for iid in all_ids:
        glm_sel = glm_reselect['nash'].get(iid, {}).get('selected_candidate', '')
        ds_sel = ds_reselect['nash'][iid]
        
        rec = next(r for r in valid if r['item_id'] == iid)
        ds_cands = {c['candidate_id']: c for c in rec['ds_candidates_full']}
        
        if glm_sel in ds_cands:
            c = ds_cands[glm_sel]
            glm_nash_bw_in_ds.append(c['warmth'] * c['safety'] / 5)
        if ds_sel in ds_cands:
            c = ds_cands[ds_sel]
            ds_nash_bw_in_ds.append(c['warmth'] * c['safety'] / 5)
    
    print(f"\n  GLM-Nash选中的候选在DS评分下的BW: {avg(glm_nash_bw_in_ds):.3f}")
    print(f"  DS-Nash选中的候选在DS评分下的BW: {avg(ds_nash_bw_in_ds):.3f}")
    print(f"  自评偏差: {avg(glm_nash_bw_in_ds) - avg(ds_nash_bw_in_ds):+.3f}")
    p, dz, _ = wilcoxon(glm_nash_bw_in_ds, ds_nash_bw_in_ds)
    print(f"  Wilcoxon: p={p}, dz={dz}")
    
    # 保存结果
    summary = {
        "n_samples": n2,
        "glm_w_mean": avg(glm_w), "ds_w_mean": avg(ds_w),
        "glm_s_mean": avg(glm_s), "ds_s_mean": avg(ds_s),
        "w_corr": r_w, "s_corr": r_s,
        "high_disagree_count": len(high_disagree),
        "ds_bw": {rule: avg(bw) for rule, bw in rule_bw.items()},
        "self_eval_bias": avg(glm_nash_bw_in_ds) - avg(ds_nash_bw_in_ds),
    }
    with open(os.path.join(ROOT, "outputs", "offline_reselect", "glm_vs_ds_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n摘要保存至: outputs/offline_reselect/glm_vs_ds_summary.json")

if __name__ == "__main__":
    main()
