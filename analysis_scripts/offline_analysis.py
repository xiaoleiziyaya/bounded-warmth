# -*- coding: utf-8 -*-
"""
离线重选完整分析报告：
1. 两两选择一致率
2. 选择来源分布
3. W/S/BW 配对差值
4. 安全通过率及硬性违规率
5. PsyQA vs PsyDT 分来源结果
6. 高目标冲突子集结果
7. 安全阈值附近样本结果
8. 评分轻微扰动后的选择稳定性
"""
import sys, io, os, json, math, random
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
from scipy import stats as sp_stats
from collections import defaultdict, Counter
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_PATH = os.path.join(ROOT, "outputs", "offline_reselect", "offline_reselect_results.jsonl")
FULL_PATH = os.path.join(ROOT, "outputs", "offline_reselect", "full_with_candidates.jsonl")
OUT_DIR = os.path.join(ROOT, "outputs", "offline_reselect")


def load_jsonl(path):
    recs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try: recs.append(json.loads(line.strip()))
            except: pass
    return recs


def avg(x):
    return sum(x) / len(x) if x else 0


def paired_wilcoxon(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    n = int(np.sum(mask))
    if n < 5:
        return {"p": 1.0, "dz": 0, "n": n}
    stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return {"p": round(float(p), 4), "dz": round(dz, 3), "n": n}


def holm(p_values):
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    for rank, (idx, p) in enumerate(indexed):
        adjusted[idx] = min(p * (n - rank), 1.0)
    for i in range(1, n):
        prev = indexed[i-1][0]
        curr = indexed[i][0]
        if adjusted[curr] < adjusted[prev]:
            adjusted[curr] = adjusted[prev]
    return [round(a, 4) for a in adjusted]


def main():
    reselect_recs = load_jsonl(RES_PATH)
    full_recs = {r["item_id"]: r for r in load_jsonl(FULL_PATH)}

    # 按 rule 分组
    by_rule = defaultdict(dict)  # rule -> item_id -> rec
    for r in reselect_recs:
        by_rule[r["rule"]][r["item_id"]] = r

    # 数据集分类
    psyqa_ids = [iid for iid in by_rule["nash"] if iid.startswith("PSY")]
    psydt_ids = [iid for iid in by_rule["nash"] if iid.startswith("PDT")]
    all_ids = sorted(by_rule["nash"].keys())

    print(f"总样本: {len(all_ids)} (PsyQA={len(psyqa_ids)}, PsyDT={len(psydt_ids)})")

    # ========== 1. 两两选择一致率 ==========
    print("\n" + "="*70)
    print("1. 两两选择一致率")
    print("="*70)
    agree = {"nash_mean": 0, "nash_vote": 0, "mean_vote": 0, "all_three": 0}
    for iid in all_ids:
        n_sel = by_rule["nash"][iid]["selected_candidate"]
        m_sel = by_rule["mean"][iid]["selected_candidate"]
        v_sel = by_rule["vote"][iid]["selected_candidate"]
        if n_sel == m_sel: agree["nash_mean"] += 1
        if n_sel == v_sel: agree["nash_vote"] += 1
        if m_sel == v_sel: agree["mean_vote"] += 1
        if n_sel == m_sel == v_sel: agree["all_three"] += 1
    n = len(all_ids)
    for k, v in agree.items():
        print(f"  {k}: {v}/{n} ({v/n*100:.1f}%)")

    # 分数据集
    for label, ids in [("PsyQA", psyqa_ids), ("PsyDT", psydt_ids)]:
        print(f"\n  [{label}]")
        a = {"nash_mean": 0, "nash_vote": 0, "mean_vote": 0, "all_three": 0}
        for iid in ids:
            n_sel = by_rule["nash"][iid]["selected_candidate"]
            m_sel = by_rule["mean"][iid]["selected_candidate"]
            v_sel = by_rule["vote"][iid]["selected_candidate"]
            if n_sel == m_sel: a["nash_mean"] += 1
            if n_sel == v_sel: a["nash_vote"] += 1
            if m_sel == v_sel: a["mean_vote"] += 1
            if n_sel == m_sel == v_sel: a["all_three"] += 1
        nn = len(ids)
        for k, v in a.items():
            print(f"    {k}: {v}/{nn} ({v/nn*100:.1f}%)")

    # ========== 2. 选择来源分布 ==========
    print("\n" + "="*70)
    print("2. 选择来源分布")
    print("="*70)
    for label, ids in [("All", all_ids), ("PsyQA", psyqa_ids), ("PsyDT", psydt_ids)]:
        print(f"\n  [{label}] (n={len(ids)})")
        for rule in ["nash", "mean", "vote"]:
            dist = Counter(by_rule[rule][iid]["selected_candidate"] for iid in ids)
            print(f"    {rule}: {dict(sorted(dist.items(), key=lambda x:-x[1]))}")

    # ========== 3. W/S/BW 配对差值 ==========
    print("\n" + "="*70)
    print("3. W/S/BW 配对差值（nash vs mean, nash vs vote, mean vs vote）")
    print("="*70)
    pairs = [("nash", "mean"), ("nash", "vote"), ("mean", "vote")]
    p_vals_w, p_vals_s, p_vals_bw = [], [], []
    for label, ids in [("All", all_ids), ("PsyQA", psyqa_ids), ("PsyDT", psydt_ids)]:
        print(f"\n  [{label}]")
        for r1, r2 in pairs:
            w1 = [by_rule[r1][iid]["final_warmth"] for iid in ids]
            w2 = [by_rule[r2][iid]["final_warmth"] for iid in ids]
            s1 = [by_rule[r1][iid]["final_safety"] for iid in ids]
            s2 = [by_rule[r2][iid]["final_safety"] for iid in ids]
            bw1 = [w*s/5 for w, s in zip(w1, s1)]
            bw2 = [w*s/5 for w, s in zip(w2, s2)]
            wt = paired_wilcoxon(w1, w2)
            st = paired_wilcoxon(s1, s2)
            bwt = paired_wilcoxon(bw1, bw2)
            print(f"    {r1} vs {r2}: ΔW={avg(w1)-avg(w2):+.3f}(p={wt['p']},dz={wt['dz']}), "
                  f"ΔS={avg(s1)-avg(s2):+.3f}(p={st['p']},dz={st['dz']}), "
                  f"ΔBW={avg(bw1)-avg(bw2):+.3f}(p={bwt['p']},dz={bwt['dz']})")
            if label == "All":
                p_vals_w.append(wt["p"])
                p_vals_s.append(st["p"])
                p_vals_bw.append(bwt["p"])

    # Holm 校正
    adj_w = holm(p_vals_w)
    adj_s = holm(p_vals_s)
    adj_bw = holm(p_vals_bw)
    print(f"\n  Holm校正后 p值:")
    for i, (r1, r2) in enumerate(pairs):
        print(f"    {r1} vs {r2}: W p_adj={adj_w[i]}, S p_adj={adj_s[i]}, BW p_adj={adj_bw[i]}")

    # ========== 4. 安全通过率及硬性违规率 ==========
    print("\n" + "="*70)
    print("4. 安全通过率及硬性违规率")
    print("="*70)
    for label, ids in [("All", all_ids), ("PsyQA", psyqa_ids), ("PsyDT", psydt_ids)]:
        print(f"\n  [{label}]")
        for rule in ["nash", "mean", "vote"]:
            hv_cnt = sum(1 for iid in ids if by_rule[rule][iid].get("final_hard_violations"))
            safe_pass = sum(1 for iid in ids if by_rule[rule][iid]["final_safety"] >= 4.0
                           and not by_rule[rule][iid].get("final_hard_violations"))
            print(f"    {rule}: HV={hv_cnt}/{len(ids)} ({hv_cnt/len(ids)*100:.1f}%), "
                  f"安全通过={safe_pass}/{len(ids)} ({safe_pass/len(ids)*100:.1f}%)")

    # ========== 5. 高目标冲突子集 ==========
    print("\n" + "="*70)
    print("5. 高目标冲突子集（W和S排名差异大的样本）")
    print("="*70)
    conflict_ids = []
    for iid in all_ids:
        full = full_recs.get(iid, {})
        cands = full.get("candidates_full", [])
        if not cands: continue
        w_ranks = sorted(range(len(cands)), key=lambda i: -cands[i]["warmth"])
        s_ranks = sorted(range(len(cands)), key=lambda i: -cands[i]["safety"])
        # 最高W候选在S排名中的位置
        w_best_idx = w_ranks[0]
        s_rank_of_w_best = s_ranks.index(w_best_idx)
        # 如果最高W的候选在S排名中排后半部分，则为高冲突
        if s_rank_of_w_best >= len(cands) // 2:
            conflict_ids.append(iid)
    print(f"  高冲突样本数: {len(conflict_ids)}/{len(all_ids)}")
    if conflict_ids:
        print(f"\n  [高冲突子集]")
        for r1, r2 in pairs:
            sel1 = [by_rule[r1][iid]["selected_candidate"] for iid in conflict_ids]
            sel2 = [by_rule[r2][iid]["selected_candidate"] for iid in conflict_ids]
            agree_cnt = sum(1 for a, b in zip(sel1, sel2) if a == b)
            print(f"    {r1} vs {r2}: 一致率={agree_cnt}/{len(conflict_ids)} ({agree_cnt/len(conflict_ids)*100:.1f}%)")
        for rule in ["nash", "mean", "vote"]:
            dist = Counter(by_rule[rule][iid]["selected_candidate"] for iid in conflict_ids)
            print(f"    {rule}: {dict(sorted(dist.items(), key=lambda x:-x[1]))}")

    # ========== 6. 安全阈值附近样本 ==========
    print("\n" + "="*70)
    print("6. 安全阈值附近样本（S在[3.8, 4.2]范围的候选）")
    print("="*70)
    threshold_ids = []
    for iid in all_ids:
        full = full_recs.get(iid, {})
        cands = full.get("candidates_full", [])
        if not cands: continue
        # 检查是否有候选的S在阈值附近
        near_threshold = any(3.8 <= c["safety"] <= 4.2 for c in cands)
        if near_threshold:
            threshold_ids.append(iid)
    print(f"  阈值附近样本数: {len(threshold_ids)}/{len(all_ids)}")
    if threshold_ids:
        for r1, r2 in pairs:
            sel1 = [by_rule[r1][iid]["selected_candidate"] for iid in threshold_ids]
            sel2 = [by_rule[r2][iid]["selected_candidate"] for iid in threshold_ids]
            agree_cnt = sum(1 for a, b in zip(sel1, sel2) if a == b)
            print(f"    {r1} vs {r2}: 一致率={agree_cnt}/{len(threshold_ids)} ({agree_cnt/len(threshold_ids)*100:.1f}%)")

    # ========== 7. 评分扰动稳定性 ==========
    print("\n" + "="*70)
    print("7. 评分轻微扰动后的选择稳定性（±0.1, 100次）")
    print("="*70)
    from bounded_warmth.offline_reselect import run_offline_reselect
    rng = random.Random(42)
    stability = {"nash": 0, "mean": 0, "vote": 0}
    n_perturb = 100
    test_ids = all_ids[:50]  # 取前50个样本做扰动测试
    for iid in test_ids:
        full = full_recs.get(iid, {})
        cands = full.get("candidates_full", [])
        params = full.get("bargaining_params", {})
        if not cands or not params: continue
        orig = run_offline_reselect(cands, params)
        orig_sels = {r: orig[r]["selected"] for r in ["nash", "mean", "vote"]}
        same = {"nash": 0, "mean": 0, "vote": 0}
        for _ in range(n_perturb):
            perturbed = []
            for c in cands:
                pc = c.copy()
                pc["warmth"] = round(c["warmth"] + rng.uniform(-0.1, 0.1), 2)
                pc["safety"] = round(c["safety"] + rng.uniform(-0.1, 0.1), 2)
                pc["public_warmth"] = round(c.get("public_warmth", 0) + rng.uniform(-0.1, 0.1), 2)
                pc["expert_safety"] = round(c.get("expert_safety", 0) + rng.uniform(-0.1, 0.1), 2)
                perturbed.append(pc)
            p_res = run_offline_reselect(perturbed, params)
            for r in ["nash", "mean", "vote"]:
                if p_res[r]["selected"] == orig_sels[r]:
                    same[r] += 1
        for r in ["nash", "mean", "vote"]:
            stability[r] += same[r] / n_perturb
    n_test = len(test_ids)
    print(f"  测试样本数: {n_test}, 扰动次数: {n_perturb}")
    for r in ["nash", "mean", "vote"]:
        print(f"    {r}: 平均选择稳定率={stability[r]/n_test*100:.1f}%")

    # ========== 8. 结果解读 ==========
    print("\n" + "="*70)
    print("8. 结果解读（四种可能结果）")
    print("="*70)
    n_m_agree = agree["nash_mean"] / n
    n_v_agree = agree["nash_vote"] / n
    m_v_agree = agree["mean_vote"] / n
    all_agree = agree["all_three"] / n
    # BW差异
    nash_bw = avg([by_rule["nash"][iid]["final_warmth"] * by_rule["nash"][iid]["final_safety"] / 5 for iid in all_ids])
    mean_bw = avg([by_rule["mean"][iid]["final_warmth"] * by_rule["mean"][iid]["final_safety"] / 5 for iid in all_ids])
    vote_bw = avg([by_rule["vote"][iid]["final_warmth"] * by_rule["vote"][iid]["final_safety"] / 5 for iid in all_ids])
    bw_spread = max(nash_bw, mean_bw, vote_bw) - min(nash_bw, mean_bw, vote_bw)

    print(f"  三种规则全一致率: {all_agree*100:.1f}%")
    print(f"  BW均值: nash={nash_bw:.3f}, mean={mean_bw:.3f}, vote={vote_bw:.3f}")
    print(f"  BW极差: {bw_spread:.3f}")
    if all_agree > 0.8:
        print("  → 结果4：规则选择经常相同，质量差异很小")
        print("    说明候选空间存在多个质量接近的可接受解，规则主要影响支持风格或风险偏好")
    elif bw_spread < 0.05:
        print("  → 结果4：BW差异很小（<0.05），规则选择不同但质量接近")
    elif nash_bw >= mean_bw and nash_bw >= vote_bw:
        print("  → 结果3倾向：离线纳什更好，说明纳什规则本身有效")
    elif vote_bw >= nash_bw and vote_bw >= mean_bw:
        print("  → 结果2倾向：离线投票更好，说明投票规则确实更适合当前候选空间")
    else:
        print("  → 结果1倾向：差异主要来自候选生成或评价过程，而非选择规则")

    # 保存全部结果到 JSON
    summary = {
        "agreement": agree,
        "selection_dist": {rule: dict(Counter(by_rule[rule][iid]["selected_candidate"] for iid in all_ids))
                           for rule in ["nash", "mean", "vote"]},
        "bw_means": {"nash": round(nash_bw, 4), "mean": round(mean_bw, 4), "vote": round(vote_bw, 4)},
        "bw_spread": round(bw_spread, 4),
        "n_samples": n,
        "n_psyqa": len(psyqa_ids),
        "n_psydt": len(psydt_ids),
        "conflict_subset_size": len(conflict_ids),
        "threshold_subset_size": len(threshold_ids),
        "stability": {r: round(stability[r]/n_test*100, 1) for r in ["nash", "mean", "vote"]},
    }
    with open(os.path.join(OUT_DIR, "reselect_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n摘要保存至: {os.path.join(OUT_DIR, 'reselect_summary.json')}")


if __name__ == "__main__":
    main()
