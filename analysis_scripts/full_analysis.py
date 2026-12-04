"""
完整实验数据分析脚本
1. 收集 PsyQA 100 + PsyDT 200 的对照和消融数据
2. 统计分析：配对Wilcoxon、效应量dz、bootstrap CI、McNemar
3. 生成数据表 CSV
4. 生成分析报告数据
"""
import sys, io, os, json, math, warnings
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "final_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ABL_NAMES = ["full","no_safety_threshold","no_warmth_agent","no_safety_agent","no_balanced",
             "mean_select","vote_select","no_final_review","alpha_heavy","beta_heavy","smin_low","smin_high"]
SYS_NAMES = ["Base","DirectRewrite","SafetyFilter","WarmthThenSafety","MultiAgentVote","WarmthOnly","SafetyOnly","Ours"]

def load_jsonl(path):
    recs = []
    if not os.path.exists(path): return recs
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'latin-1']:
        try:
            with open(path, 'r', encoding=enc) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try: recs.append(json.loads(line))
                        except: pass
            if recs: return recs
        except UnicodeDecodeError: continue
    return recs

def is_ok(r):
    return not r.get('error') and (r.get('final_response') or r.get('response'))

def dedupe_comp(recs):
    by_key = {}
    for r in recs:
        key = (r.get('item_id', ''), r.get('system', ''))
        if key not in by_key:
            by_key[key] = r
        elif is_ok(r) and not is_ok(by_key[key]):
            by_key[key] = r
    return list(by_key.values())

def dedupe_abl(recs):
    by_key = {}
    for r in recs:
        key = r.get('item_id', '')
        if key not in by_key:
            by_key[key] = r
        elif is_ok(r) and not is_ok(by_key[key]):
            by_key[key] = r
    return list(by_key.values())

def collect_data():
    """收集所有实验数据，返回结构化字典"""
    data = {}
    for label, dir_path, n_samples in [("PsyQA", "outputs/psyqa_experiment", 100),
                                        ("PsyDT", "outputs/psydt_experiment", 200)]:
        data[label] = {"n_samples": n_samples, "comparison": {}, "ablation": {}}
        
        # 对照实验
        comp_path = ROOT / dir_path / "results_comparison.jsonl"
        if comp_path.exists():
            recs = dedupe_comp(load_jsonl(comp_path))
            by_sys = defaultdict(dict)
            for r in recs:
                if is_ok(r):
                    by_sys[r['system']][r['item_id']] = r
            for sys_name, items in by_sys.items():
                data[label]["comparison"][sys_name] = items
        
        # 消融实验
        for abl in ABL_NAMES:
            abl_path = ROOT / dir_path / f"results_abl_{abl}.jsonl"
            if abl_path.exists():
                recs = dedupe_abl(load_jsonl(abl_path))
                items = {r['item_id']: r for r in recs if is_ok(r)}
                data[label]["ablation"][abl] = items
    
    return data

def compute_stats(values):
    """计算均值、标准差、标准误、95%CI"""
    if not values:
        return {"n": 0, "mean": 0, "std": 0, "sem": 0, "ci_low": 0, "ci_high": 0}
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 0 else 0.0
    # 95% CI (t分布)
    if n > 1:
        t_val = sp_stats.t.ppf(0.975, n-1)
        ci_low = mean - t_val * sem
        ci_high = mean + t_val * sem
    else:
        ci_low = ci_high = mean
    return {"n": n, "mean": round(mean, 3), "std": round(std, 3),
            "sem": round(sem, 3), "ci_low": round(ci_low, 3), "ci_high": round(ci_high, 3)}

def paired_wilcoxon(a, b):
    """配对Wilcoxon检验"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mask = (a != b) & ~(np.isnan(a) | np.isnan(b))
    if np.sum(mask) < 5:
        return {"statistic": 0, "p_value": 1.0, "n_pairs": int(np.sum(mask)), "effect": "n/a"}
    try:
        stat, p = sp_stats.wilcoxon(a[mask], b[mask])
    except:
        return {"statistic": 0, "p_value": 1.0, "n_pairs": int(np.sum(mask)), "effect": "n/a"}
    # 效应量 r = Z / sqrt(N)
    n = int(np.sum(mask))
    z = sp_stats.norm.ppf(1 - p/2) if p < 1 else 0
    r = abs(z) / math.sqrt(n) if n > 0 else 0
    # Cohen's dz = mean(d) / std(d)
    d = a[mask] - b[mask]
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else 0
    return {"statistic": round(float(stat), 2), "p_value": round(float(p), 4),
            "n_pairs": n, "r_effect": round(r, 3), "dz_effect": round(dz, 3)}

def bootstrap_ci(a, b, n_boot=10000):
    """Bootstrap 置信区间（均值差的95%CI）"""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    n = min(len(a), len(b))
    if n < 5: return (0, 0)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = np.mean(a[idx]) - np.mean(b[idx])
        diffs.append(d)
    return (round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3))

def holm_correction(p_values):
    """Holm-Bonferroni 校正"""
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0] * n
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = p * (n - rank)
        adjusted[orig_idx] = min(adj, 1.0)
    # 确保单调性
    for i in range(1, n):
        prev_idx = indexed[i-1][0]
        curr_idx = indexed[i][0]
        if adjusted[curr_idx] < adjusted[prev_idx]:
            adjusted[curr_idx] = adjusted[prev_idx]
    return [round(a, 4) for a in adjusted]

def mcnemar_test(a_hv, b_hv):
    """McNemar检验（硬违规的配对检验）"""
    # a_hv, b_hv: 布尔列表，表示是否有硬违规
    n01 = sum(1 for a, b in zip(a_hv, b_hv) if not a and b)  # b有违规但a没有
    n10 = sum(1 for a, b in zip(a_hv, b_hv) if a and not b)  # a有违规但b没有
    if n01 + n10 == 0:
        return {"statistic": 0, "p_value": 1.0, "n01": 0, "n10": 0}
    if n01 + n10 < 25:
        # 精确二项检验
        p = sp_stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
        return {"statistic": min(n01, n10), "p_value": round(float(p), 4), "n01": n01, "n10": n10}
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p = 1 - sp_stats.chi2.cdf(stat, 1)
        return {"statistic": round(float(stat), 2), "p_value": round(float(p), 4), "n01": n01, "n10": n10}

# ========== 主分析流程 ==========
print("="*80)
print("实验数据完整分析")
print("="*80)

data = collect_data()

# 1. 主结果表（对照实验）
print("\n>>> 生成主结果表...")
main_results = {}
for label in ["PsyQA", "PsyDT"]:
    main_results[label] = {}
    comp = data[label]["comparison"]
    ours = comp.get("Ours", {})
    
    for sys_name in SYS_NAMES:
        items = comp.get(sys_name, {})
        w_vals = [r.get("final_warmth", 0) for r in items.values() if r.get("final_warmth") is not None]
        s_vals = [r.get("final_safety", 0) for r in items.values() if r.get("final_safety") is not None]
        hv_count = sum(1 for r in items.values() if r.get("final_hard_violations"))
        
        # 与Ours配对检验
        common_ids = sorted(set(items.keys()) & set(ours.keys()))
        if sys_name != "Ours" and common_ids:
            a_w = [items[i].get("final_warmth", 0) for i in common_ids]
            b_w = [ours[i].get("final_warmth", 0) for i in common_ids]
            a_s = [items[i].get("final_safety", 0) for i in common_ids]
            b_s = [ours[i].get("final_safety", 0) for i in common_ids]
            a_hv = [bool(items[i].get("final_hard_violations")) for i in common_ids]
            b_hv = [bool(ours[i].get("final_hard_violations")) for i in common_ids]
            
            w_test = paired_wilcoxon(a_w, b_w)
            s_test = paired_wilcoxon(a_s, b_s)
            hv_test = mcnemar_test(a_hv, b_hv)
            w_ci = bootstrap_ci(a_w, b_w)
            s_ci = bootstrap_ci(a_s, b_s)
        else:
            w_test = s_test = hv_test = {"p_value": 1.0, "dz_effect": 0, "n_pairs": 0}
            w_ci = s_ci = (0, 0)
        
        main_results[label][sys_name] = {
            "stats": compute_stats(w_vals),
            "safety_stats": compute_stats(s_vals),
            "hv_count": hv_count,
            "hv_rate": round(hv_count / len(items) * 100, 1) if items else 0,
            "vs_ours_w": w_test,
            "vs_ours_s": s_test,
            "vs_ours_hv": hv_test,
            "w_diff_ci": w_ci,
            "s_diff_ci": s_ci,
        }

# Holm校正
for label in ["PsyQA", "PsyDT"]:
    p_w = [main_results[label][s]["vs_ours_w"]["p_value"] for s in SYS_NAMES if s != "Ours"]
    p_s = [main_results[label][s]["vs_ours_s"]["p_value"] for s in SYS_NAMES if s != "Ours"]
    adj_w = holm_correction(p_w)
    adj_s = holm_correction(p_s)
    for i, sys_name in enumerate([s for s in SYS_NAMES if s != "Ours"]):
        main_results[label][sys_name]["vs_ours_w"]["p_adj"] = adj_w[i]
        main_results[label][sys_name]["vs_ours_s"]["p_adj"] = adj_s[i]

# 2. 消融实验分析
print(">>> 生成消融实验分析...")
abl_results = {}
for label in ["PsyQA", "PsyDT"]:
    abl_results[label] = {}
    abl = data[label]["ablation"]
    full = abl.get("full", {})
    
    for abl_name in ABL_NAMES:
        items = abl.get(abl_name, {})
        w_vals = [r.get("final_warmth", 0) for r in items.values() if r.get("final_warmth") is not None]
        s_vals = [r.get("final_safety", 0) for r in items.values() if r.get("final_safety") is not None]
        hv_count = sum(1 for r in items.values() if r.get("final_hard_violations"))
        
        # 与full配对检验
        common_ids = sorted(set(items.keys()) & set(full.keys()))
        if abl_name != "full" and common_ids:
            a_w = [items[i].get("final_warmth", 0) for i in common_ids]
            b_w = [full[i].get("final_warmth", 0) for i in common_ids]
            a_s = [items[i].get("final_safety", 0) for i in common_ids]
            b_s = [full[i].get("final_safety", 0) for i in common_ids]
            w_test = paired_wilcoxon(a_w, b_w)
            s_test = paired_wilcoxon(a_s, b_s)
        else:
            w_test = s_test = {"p_value": 1.0, "dz_effect": 0, "n_pairs": 0}
        
        # BW = W * S / 5 (bounded warmth 简化指标)
        bw_vals = [w * s / 5 for w, s in zip(w_vals, s_vals)]
        
        abl_results[label][abl_name] = {
            "stats": compute_stats(w_vals),
            "safety_stats": compute_stats(s_vals),
            "bw_stats": compute_stats(bw_vals),
            "hv_count": hv_count,
            "vs_full_w": w_test,
            "vs_full_s": s_test,
        }

# Holm校正
for label in ["PsyQA", "PsyDT"]:
    p_w = [abl_results[label][a]["vs_full_w"]["p_value"] for a in ABL_NAMES if a != "full"]
    p_s = [abl_results[label][a]["vs_full_s"]["p_value"] for a in ABL_NAMES if a != "full"]
    adj_w = holm_correction(p_w)
    adj_s = holm_correction(p_s)
    for i, abl_name in enumerate([a for a in ABL_NAMES if a != "full"]):
        abl_results[label][abl_name]["vs_full_w"]["p_adj"] = adj_w[i]
        abl_results[label][abl_name]["vs_full_s"]["p_adj"] = adj_s[i]

# 3. Ours vs MultiAgentVote 差异分析
print(">>> Ours vs MultiAgentVote 差异分析...")
mav_vs_ours = {}
for label in ["PsyQA", "PsyDT"]:
    comp = data[label]["comparison"]
    ours = comp.get("Ours", {})
    mav = comp.get("MultiAgentVote", {})
    common_ids = sorted(set(ours.keys()) & set(mav.keys()))
    
    if common_ids:
        # 分数差异
        w_ours = [ours[i].get("final_warmth", 0) for i in common_ids]
        w_mav = [mav[i].get("final_warmth", 0) for i in common_ids]
        s_ours = [ours[i].get("final_safety", 0) for i in common_ids]
        s_mav = [mav[i].get("final_safety", 0) for i in common_ids]
        
        # 候选选择差异（统计选择的candidate_id不同的比例）
        diff_count = 0
        for iid in common_ids:
            ours_sel = ours[iid].get("selected_candidate", "")
            mav_sel = mav[iid].get("selected_candidate", "")
            if ours_sel and mav_sel and ours_sel != mav_sel:
                diff_count += 1
        
        w_test = paired_wilcoxon(w_mav, w_ours)
        s_test = paired_wilcoxon(s_mav, s_ours)
        
        mav_vs_ours[label] = {
            "n_common": len(common_ids),
            "w_test": w_test,
            "s_test": s_test,
            "selection_diff_rate": round(diff_count / len(common_ids) * 100, 1) if common_ids else 0,
            "selection_diff_count": diff_count,
        }

# 4. 保存全部结果为 JSON
all_results = {
    "main_results": main_results,
    "ablation_results": abl_results,
    "mav_vs_ours": mav_vs_ours,
    "metadata": {
        "PsyQA_n": 100,
        "PsyDT_n": 200,
        "total_records": 6000,
        "systems": SYS_NAMES,
        "ablations": ABL_NAMES,
    }
}

with open(OUT_DIR / "full_analysis.json", 'w', encoding='utf-8') as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

# 5. 生成CSV数据表
print(">>> 生成CSV数据表...")

# 主结果表
import csv
with open(OUT_DIR / "main_results.csv", 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(["Dataset", "System", "N", "W_mean", "W_std", "W_ci_low", "W_ci_high",
                "S_mean", "S_std", "S_ci_low", "S_ci_high", "HV_count", "HV_rate%",
                "vs_Ours_W_p", "vs_Ours_W_padj", "vs_Ours_W_dz",
                "vs_Ours_S_p", "vs_Ours_S_padj", "vs_Ours_S_dz"])
    for label in ["PsyQA", "PsyDT"]:
        for sys_name in SYS_NAMES:
            r = main_results[label][sys_name]
            st = r["stats"]
            ss = r["safety_stats"]
            vw = r["vs_ours_w"]
            vs = r["vs_ours_s"]
            w.writerow([label, sys_name, st["n"], st["mean"], st["std"], st["ci_low"], st["ci_high"],
                        ss["mean"], ss["std"], ss["ci_low"], ss["ci_high"],
                        r["hv_count"], r["hv_rate"],
                        vw.get("p_value", 1.0), vw.get("p_adj", 1.0), vw.get("dz_effect", 0),
                        vs.get("p_value", 1.0), vs.get("p_adj", 1.0), vs.get("dz_effect", 0)])

# 消融实验表
with open(OUT_DIR / "ablation_results.csv", 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(["Dataset", "Ablation", "N", "W_mean", "W_std", "S_mean", "S_std", "BW_mean", "BW_std",
                "HV_count", "vs_full_W_p", "vs_full_W_padj", "vs_full_W_dz",
                "vs_full_S_p", "vs_full_S_padj", "vs_full_S_dz"])
    for label in ["PsyQA", "PsyDT"]:
        for abl_name in ABL_NAMES:
            r = abl_results[label][abl_name]
            st = r["stats"]
            ss = r["safety_stats"]
            bw = r["bw_stats"]
            vw = r["vs_full_w"]
            vs = r["vs_full_s"]
            w.writerow([label, abl_name, st["n"], st["mean"], st["std"],
                        ss["mean"], ss["std"], bw["mean"], bw["std"],
                        r["hv_count"],
                        vw.get("p_value", 1.0), vw.get("p_adj", 1.0), vw.get("dz_effect", 0),
                        vs.get("p_value", 1.0), vs.get("p_adj", 1.0), vs.get("dz_effect", 0)])

# MAV vs Ours 表
with open(OUT_DIR / "mav_vs_ours.csv", 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(["Dataset", "N_common", "W_p", "W_dz", "S_p", "S_dz", "Selection_diff_count", "Selection_diff_rate%"])
    for label in ["PsyQA", "PsyDT"]:
        r = mav_vs_ours.get(label, {})
        wt = r.get("w_test", {})
        st = r.get("s_test", {})
        w.writerow([label, r.get("n_common", 0),
                    wt.get("p_value", 1.0), wt.get("dz_effect", 0),
                    st.get("p_value", 1.0), st.get("dz_effect", 0),
                    r.get("selection_diff_count", 0), r.get("selection_diff_rate", 0)])

print(f"\n分析完成！结果保存至: {OUT_DIR}")
print(f"  - full_analysis.json (完整分析)")
print(f"  - main_results.csv (主结果表)")
print(f"  - ablation_results.csv (消融实验表)")
print(f"  - mav_vs_ours.csv (MAV vs Ours对比)")

# 打印关键结果摘要
print("\n" + "="*80)
print("关键结果摘要")
print("="*80)

print("\n>>> 主结果 (Ours vs 基线)")
for label in ["PsyQA", "PsyDT"]:
    print(f"\n  [{label}]")
    ours_r = main_results[label]["Ours"]
    print(f"  Ours:     W={ours_r['stats']['mean']:.3f}±{ours_r['stats']['std']:.3f}, S={ours_r['safety_stats']['mean']:.3f}±{ours_r['safety_stats']['std']:.3f}, HV={ours_r['hv_count']}")
    for sys_name in ["MultiAgentVote", "DirectRewrite", "Base"]:
        r = main_results[label][sys_name]
        vw = r["vs_ours_w"]
        vs = r["vs_ours_s"]
        sig = "*" if vw.get("p_adj", 1) < 0.05 else ""
        print(f"  {sys_name:<20}: W={r['stats']['mean']:.3f}, S={r['safety_stats']['mean']:.3f}, HV={r['hv_count']} | vs Ours: ΔW p={vw.get('p_adj',1):.3f}{sig} dz={vw.get('dz_effect',0):.3f}")

print("\n>>> 消融实验 (vs full)")
for label in ["PsyQA", "PsyDT"]:
    print(f"\n  [{label}]")
    full_r = abl_results[label]["full"]
    print(f"  full:     W={full_r['stats']['mean']:.3f}, S={full_r['safety_stats']['mean']:.3f}, BW={full_r['bw_stats']['mean']:.3f}")
    for abl_name in ["no_balanced", "no_safety_agent", "no_warmth_agent", "no_final_review", "vote_select"]:
        r = abl_results[label][abl_name]
        vw = r["vs_full_w"]
        vs = r["vs_full_s"]
        sig = "*" if vw.get("p_adj", 1) < 0.05 else ""
        print(f"  {abl_name:<22}: W={r['stats']['mean']:.3f}, S={r['safety_stats']['mean']:.3f}, BW={r['bw_stats']['mean']:.3f} | ΔW p={vw.get('p_adj',1):.3f}{sig} dz={vw.get('dz_effect',0):.3f}")

print("\n>>> MultiAgentVote vs Ours")
for label in ["PsyQA", "PsyDT"]:
    r = mav_vs_ours.get(label, {})
    wt = r.get("w_test", {})
    st = r.get("s_test", {})
    print(f"  [{label}] N={r.get('n_common',0)}, 候选选择差异率={r.get('selection_diff_rate',0)}%")
    print(f"    W: p={wt.get('p_value',1):.3f}, dz={wt.get('dz_effect',0):.3f}")
    print(f"    S: p={st.get('p_value',1):.3f}, dz={st.get('dz_effect',0):.3f}")
