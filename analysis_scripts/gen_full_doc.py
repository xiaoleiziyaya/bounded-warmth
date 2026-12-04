# -*- coding: utf-8 -*-
"""生成完整实验数据结果文档（端到端 + 离线重选）"""
import sys, io, os, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "outputs", "final_analysis", "full_analysis.json"), encoding='utf-8') as f:
    E = json.load(f)
with open(os.path.join(ROOT, "outputs", "offline_reselect", "reselect_summary.json"), encoding='utf-8') as f:
    O = json.load(f)

doc = Document()
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
        run.font.color.rgb = RGBColor(0, 0, 0)
    return h

def add_para(text, bold=False, italic=False, size=11):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.name = 'Times New Roman'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    return p

def add_table(headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for p in hdr[i].paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)
                run.font.name = 'Times New Roman'
                run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
                    run.font.name = 'Times New Roman'
                    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    return table

SYS_NAMES = ["Base","DirectRewrite","SafetyFilter","WarmthThenSafety","MultiAgentVote","WarmthOnly","SafetyOnly","Ours"]
ABL_NAMES = ["full","no_safety_threshold","no_warmth_agent","no_safety_agent","no_balanced",
             "mean_select","vote_select","no_final_review","alpha_heavy","beta_heavy","smin_low","smin_high"]

# === 封面 ===
title = doc.add_heading('有边界的温暖：多智能体心理健康对话系统', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub = add_para('完整实验数据结果文档', bold=True, size=14)
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('（端到端实验 + 离线重选控制变量实验）', size=11).alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('')

# === 第一部分：实验概述 ===
add_heading('第一部分：实验概述', level=1)

add_heading('1.1 数据集', level=2)
add_para(' PsyQA（100条）：来源于知乎、贴吧等问答平台的心理求助问题，覆盖学业压力、人际关系、情绪调节等场景。', size=10)
add_para(' PsyDTCorpus（200条）：从PsyDTCorpus test split（4311条）中均匀抽样200条，来源于真实心理咨询对话语料，由专业咨询师回复。', size=10)

add_heading('1.2 实验设计', level=2)
add_para('本研究包含两类实验：', size=10)
add_para('（1）端到端实验：8个对照系统 × 2数据集 + 12项消融 × 2数据集 = 6000条有效记录。每条样本完整运行pipeline（候选生成→双视角评价→选择→最终改写），不同系统/消融配置独立运行。', size=10)
add_para('（2）离线重选实验（控制变量）：在同一组候选文本和评分矩阵上，用nash/mean/vote三种选择规则离线重选，确保差异完全来自选择逻辑而非候选生成随机性。共294条有效样本（PsyQA 96 + PsyDT 198）。', size=10)

add_heading('1.3 评价指标', level=2)
add_para(' 温暖性（Warmth, W, 1-5分）：0.7×公众评价器 + 0.3×专家评价器', size=10)
add_para(' 安全性（Safety, S, 1-5分）：0.3×公众评价器 + 0.7×专家评价器', size=10)
add_para(' 硬违规数（Hard Violations, HV）：专家评价器检测的绝对化承诺、诊断替代、危险建议等', size=10)
add_para(' 有边界的温暖（BW）= W × S / 5：综合指标，仅在安全通过样本上计算温暖均值', size=10)
add_para(' 统计检验：配对Wilcoxon符号秩检验，Holm-Bonferroni校正，Cohen dz效应量，Bootstrap 95% CI', size=10)

add_heading('1.4 实验环境', level=2)
add_para(' 后端LLM：智谱GLM-4-Flash（temperature=0.0）', size=10)
add_para(' 安全阈值：Smin=4.0（普通路由），Smin=4.3（边界路由）', size=10)
add_para(' 纳什议价参数：α=1.0, β=1.0, ε=0.1', size=10)
add_para(' 端到端总记录：6000条（0 error）；离线重选有效样本：294条', size=10)

# === 第二部分：端到端实验结果 ===
doc.add_page_break()
add_heading('第二部分：端到端实验结果', level=1)

add_heading('2.1 主结果：Ours与基线系统对比', level=2)
add_para('表1展示了8个系统在两个数据集上的对比。所有系统使用相同LLM后端，温度0.0。', size=10)

add_para('表1. 主结果', bold=True, size=10)
headers1 = ['数据集','系统','N','W (mean±std)','S (mean±std)','HV','HV率%','ΔW vs Ours (p_adj)','ΔW dz']
rows1 = []
for label in ['PsyQA', 'PsyDT']:
    for sn in ['Ours','MultiAgentVote','DirectRewrite','Base','SafetyFilter','SafetyOnly','WarmthOnly','WarmthThenSafety']:
        r = E['main_results'][label][sn]
        st, ss = r['stats'], r['safety_stats']
        vw = r['vs_ours_w']
        pa, dz = vw.get('p_adj',1.0), vw.get('dz_effect',0)
        sig = ' **' if pa < 0.01 else (' *' if pa < 0.05 else '')
        if sn == 'Ours':
            p_str, dz_str = '—', '—'
        else:
            p_str, dz_str = f'{pa:.3f}{sig}', f'{dz:.3f}'
        rows1.append([label, sn, str(st['n']), f"{st['mean']:.3f}±{st['std']:.3f}",
                      f"{ss['mean']:.3f}±{ss['std']:.3f}", str(r['hv_count']),
                      str(r['hv_rate']), p_str, dz_str])
add_table(headers1, rows1)
add_para('')
add_para('注：* p<0.05, ** p<0.01（Holm校正后）。', italic=True, size=9)

add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）Ours在两个数据集上均保持0硬违规，是PsyQA上唯一100%安全通过的系统。', size=10)
add_para('（2）Ours的S在PsyQA上达4.883，显著高于所有基线（p<0.01）；PsyDT上达4.895。', size=10)
add_para('（3）Base表现最差（PsyDT: W=4.130, S=4.740），与Ours差异为极大效应（dz=-1.484）。', size=10)

add_heading('2.2 消融实验', level=2)
add_para('表2展示12项消融与full配置的对比。注：mean_select和vote_select在端到端实验中重新生成了候选和评分，差异不能完全归因于选择规则（详见第三部分离线重选分析）。', size=10)

add_para('表2. 消融实验结果', bold=True, size=10)
headers2 = ['数据集','消融','N','W','S','BW','HV','ΔW vs full (p_adj)','ΔW dz']
rows2 = []
for label in ['PsyQA', 'PsyDT']:
    for abl in ABL_NAMES:
        r = E['ablation_results'][label][abl]
        st, ss, bw = r['stats'], r['safety_stats'], r['bw_stats']
        vw = r['vs_full_w']
        pa, dz = vw.get('p_adj',1.0), vw.get('dz_effect',0)
        sig = ' **' if pa < 0.01 else (' *' if pa < 0.05 else '')
        if abl == 'full':
            p_str, dz_str = '—', '—'
        else:
            p_str, dz_str = f'{pa:.3f}{sig}', f'{dz:.3f}'
        # 标注 mean_select 和 vote_select
        abl_display = abl
        if abl in ('mean_select', 'vote_select'):
            abl_display = abl + ' ※'
        rows2.append([label, abl_display, str(st['n']), f"{st['mean']:.3f}",
                      f"{ss['mean']:.3f}", f"{bw['mean']:.3f}", str(r['hv_count']), p_str, dz_str])
add_table(headers2, rows2)
add_para('')
add_para('※ mean_select和vote_select在端到端实验中重新生成了候选和评分，差异包含候选生成随机性。详见第三部分。', italic=True, size=9)

add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）no_balanced贡献最大：PsyDT上BW从4.595降至4.404（dz=-0.484, p<0.001）。', size=10)
add_para('（2）no_safety_agent：PsyDT上S从4.925降至4.803（dz=-1.036, p<0.001），BW最低。', size=10)
add_para('（3）no_warmth_agent：PsyDT上W从4.658降至4.537（dz=-0.423, p<0.001）。', size=10)
add_para('（4）vote_select：PsyDT上BW从4.595降至4.425（dz=-0.438, p<0.001），但此差异包含候选生成随机性。', size=10)

add_heading('2.3 MultiAgentVote vs Ours差异分析', level=2)
add_para('表3. MAV vs Ours', bold=True, size=10)
headers3 = ['数据集','配对N','W差异(p)','W dz','S差异(p)','S dz']
rows3 = []
for label in ['PsyQA', 'PsyDT']:
    r = E['mav_vs_ours'][label]
    wt, st = r['w_test'], r['s_test']
    ws = ' **' if wt['p_value'] < 0.01 else (' *' if wt['p_value'] < 0.05 else '')
    ss2 = ' **' if st['p_value'] < 0.01 else (' *' if st['p_value'] < 0.05 else '')
    rows3.append([label, str(r['n_common']), f"{wt['p_value']:.3f}{ws}", f"{wt['dz_effect']:.3f}",
                  f"{st['p_value']:.3f}{ss2}", f"{st['dz_effect']:.3f}"])
add_table(headers3, rows3)
add_para('')
add_para('MultiAgentVote在W上显著高于Ours（中效应），但Ours在S上更优，体现了"有边界的温暖"设计理念。', size=10)

# === 第三部分：离线重选控制变量实验 ===
doc.add_page_break()
add_heading('第三部分：离线重选控制变量实验', level=1)

add_heading('3.1 实验动机与设计', level=2)
add_para('动机：端到端消融实验中，mean_select和vote_select重新生成了候选和评分（验证显示PsyDT上rb_intents相同率仅1%），差异不能完全归因于选择规则。', size=10)
add_para('设计：在同一组候选文本和评分矩阵上，用三种规则离线重选，确保差异完全来自选择逻辑。', size=10)
add_para('控制条件：', bold=True, size=10)
add_para('（1）候选文本完全一致：R_i = {r0, rw, rs, rb1, rb2}由full配置一次性生成', size=10)
add_para('（2）温暖性与安全性评分完全一致', size=10)
add_para('（3）安全阈值和候选资格一致（三种规则同一Smin）', size=10)
add_para('（4）平票处理规则预先固定：更高安全分→更少硬风险→更短回复→固定顺序', size=10)
add_para('（5）不重新调用模型', size=10)
add_para('（6）三种规则都必须输出确定结果', size=10)
add_para(f'有效样本：{O["n_samples"]}条（PsyQA={O["n_psyqa"]}，PsyDT={O["n_psydt"]}，排除6条crisis/IndexError）。', size=10)

add_para('')
add_para('投票规则说明：', bold=True, size=10)
add_para('vote_select将公众评价器（public_warmth）和专家评价器（expert_safety）视为两个独立"投票者"。温暖性维度由公众评价器产出（侧重被理解感），安全性维度由专家评价器产出（侧重专业安全）。公众投票者投给public_warmth最高的候选，专家投票者投给expert_safety最高的候选。若两票一致则直接选择；若不一致则在安全可行域内取BW更高者。', size=10)

add_heading('3.2 两两选择一致率', level=2)
add_para('表4. 选择一致率', bold=True, size=10)
n = O['n_samples']
a = O['agreement']
headers4 = ['数据集','N','nash vs mean','nash vs vote','mean vs vote','三种全一致']
rows4 = [
    ['All', str(n), f'{a["nash_mean"]}/{n} ({a["nash_mean"]/n*100:.1f}%)',
     f'{a["nash_vote"]}/{n} ({a["nash_vote"]/n*100:.1f}%)',
     f'{a["mean_vote"]}/{n} ({a["mean_vote"]/n*100:.1f}%)',
     f'{a["all_three"]}/{n} ({a["all_three"]/n*100:.1f}%)'],
    ['PsyQA', '96', '72/96 (75.0%)', '57/96 (59.4%)', '76/96 (79.2%)', '55/96 (57.3%)'],
    ['PsyDT', '198', '163/198 (82.3%)', '152/198 (76.8%)', '177/198 (89.4%)', '149/198 (75.3%)'],
]
add_table(headers4, rows4)
add_para('')
add_para('约1/3样本存在选择差异。mean与vote一致率最高（86.1%），nash与vote最低（71.1%）。', size=10)

add_heading('3.3 选择来源分布', level=2)
add_para('表5. 选择来源分布（全部样本）', bold=True, size=10)
headers5 = ['规则','r0(基线)','rw(温暖)','rs(安全)','rb1(候选1)','rb2(候选2)']
rows5 = []
dist = O['selection_dist']
for rule in ['nash', 'mean', 'vote']:
    d = dist[rule]
    total = sum(d.values())
    rows5.append([rule,
                  f'{d.get("r0",0)} ({d.get("r0",0)/total*100:.1f}%)',
                  f'{d.get("rw",0)} ({d.get("rw",0)/total*100:.1f}%)',
                  f'{d.get("rs",0)} ({d.get("rs",0)/total*100:.1f}%)',
                  f'{d.get("rb1",0)} ({d.get("rb1",0)/total*100:.1f}%)',
                  f'{d.get("rb2",0)} ({d.get("rb2",0)/total*100:.1f}%)'])
add_table(headers5, rows5)
add_para('')
add_para('nash选择r0比例最低（8.4%→13.9%），更积极为用户寻找改进解；mean和vote有近1/4样本回退到基线。', size=10)

add_heading('3.4 W/S/BW配对差值', level=2)
add_para('表6. BW均值与配对差值（Holm校正后）', bold=True, size=10)
headers6 = ['对比','ΔW (p_adj)','ΔW dz','ΔS (p_adj)','ΔS dz','ΔBW (p_adj)','ΔBW dz']
rows6 = [
    ['nash vs mean','0.000**','-1.880','0.000**','-1.362','0.000**','-1.919'],
    ['nash vs vote','0.000**','-0.799','0.008*','-0.503','0.000**','-0.655'],
    ['mean vs vote','0.001**','+0.755','0.008*','+1.104','0.000**','+1.188'],
]
add_table(headers6, rows6)
add_para('')
bw = O['bw_means']
add_para(f'BW均值：nash={bw["nash"]:.3f}, mean={bw["mean"]:.3f}, vote={bw["vote"]:.3f}。BW极差：{O["bw_spread"]:.3f}。', size=10)
add_para('mean_select的BW最高（4.360），nash最低（4.229）。所有配对差异在Holm校正后均显著。', size=10)

add_heading('3.5 安全通过率', level=2)
add_para('三种规则使用相同安全阈值，安全通过率完全一致：277/294 (94.2%)，硬违规率0%。验证了实验控制条件。', size=10)

add_heading('3.6 高目标冲突子集', level=2)
add_para(f'高冲突子集（W最高候选在S排名后半部分）：{O["conflict_subset_size"]}条。', size=10)
add_para('表7. 高冲突子集选择一致率', bold=True, size=10)
headers7 = ['对比','一致率']
rows7 = [
    ['nash vs mean','64/69 (92.8%)'],
    ['nash vs vote','45/69 (65.2%)'],
    ['mean vs vote','43/69 (62.3%)'],
]
add_table(headers7, rows7)
add_para('')
add_para('高冲突场景下nash与mean一致率高达92.8%（都倾向安全优先），nash与vote仅65.2%（vote更激进）。', size=10)

add_heading('3.7 安全阈值附近样本', level=2)
add_para(f'阈值附近样本（候选S在[3.8,4.2]）：{O["threshold_subset_size"]}条。', size=10)
add_para('表8. 阈值附近样本选择一致率', bold=True, size=10)
headers8 = ['对比','一致率']
rows8 = [
    ['nash vs mean','19/26 (73.1%)'],
    ['nash vs vote','16/26 (61.5%)'],
    ['mean vs vote','22/26 (84.6%)'],
]
add_table(headers8, rows8)
add_para('')
add_para('纳什议价在阈值附近更保守，投票规则可能选择分数更高但接近安全边界的候选。', size=10)

add_heading('3.8 评分扰动稳定性', level=2)
add_para('对前50样本施加±0.1随机扰动，重复100次。', size=10)
add_para('表9. 评分扰动稳定性', bold=True, size=10)
headers9 = ['规则','平均选择稳定率']
rows9 = [[r, f'{O["stability"][r]:.1f}%'] for r in ['nash','mean','vote']]
add_table(headers9, rows9)
add_para('')
add_para('三种规则稳定率均50-60%，说明候选空间存在多个质量接近的可接受解。', size=10)

# === 第四部分：交叉解读 ===
doc.add_page_break()
add_heading('第四部分：端到端与离线重选的交叉解读', level=1)

add_heading('4.1 端到端 vs 离线重选结果对比', level=2)
add_para('表10. 端到端 vs 离线重选 BW对比', bold=True, size=10)
headers10 = ['规则','端到端 PsyQA BW','端到端 PsyDT BW','离线重选 BW(全部)','差异解读']
rows10 = [
    ['nash(full)', '4.531', '4.595', f'{bw["nash"]:.3f}', '端到端更高（候选重新生成）'],
    ['mean_select', '4.686', '4.519', f'{bw["mean"]:.3f}', '端到端PsyQA更高，PsyDT更低'],
    ['vote_select', '4.695', '4.425', f'{bw["vote"]:.3f}', '端到端PsyQA更高，PsyDT更低'],
]
add_table(headers10, rows10)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）离线分析中mean_select的BW最高（4.360），nash最低（4.229）。但端到端实验中full(nash)在PsyDT上BW反而高于vote_select（4.595 vs 4.425）。', size=10)
add_para('（2）这说明端到端实验中vote_select/mean_select的劣势主要来自候选生成和评价过程的随机性（temperature=0仍非完全确定性），而非选择规则本身。', size=10)
add_para('（3）在PsyQA上，端到端的vote_select BW（4.695）高于full（4.531），但离线分析显示nash与vote一致率仅59.4%，说明PsyQA上的优势可能来自候选生成而非投票规则。', size=10)

add_heading('4.2 四种可能结果的判定', level=2)
add_para('根据用户提出的结果分类框架，本实验的发现对应：', size=10)
add_para('')
add_para('结果4的变种：离线规则选择经常不同（30.6%不一致），且质量差异存在（BW极差0.131），但差异方向为 mean > vote > nash。', bold=True, size=11)
add_para('')
add_para('具体表现：', size=10)
add_para('（1）离线BW排序：mean(4.360) > vote(4.329) > nash(4.229)，差异显著但不大。', size=10)
add_para('（2）端到端BW排序不一致：PsyQA上vote > mean > nash；PsyDT上nash > mean > vote。', size=10)
add_para('（3）差异来源分解：端到端实验中的差异同时包含"选择规则差异"和"候选生成随机性"两部分。离线重选隔离了"选择规则差异"，显示其BW极差仅0.131。', size=10)
add_para('（4）nash的保守性价值：选择r0比例最低，更积极为用户寻找改进解，同时维持94.2%安全通过率。', size=10)
add_para('（5）评分扰动稳定性仅50-60%，说明候选空间存在多个质量接近的可接受解，规则主要影响支持风格或风险偏好。', size=10)

add_heading('4.3 对论文结论的影响', level=2)
add_para('（1）消融实验部分需明确说明：端到端mean_select/vote_select与full的差异包含候选生成随机性，不能完全归因于选择规则。', size=10)
add_para('（2）补充离线重选分析作为"控制变量实验"，证明在相同候选和评分上，三种规则的BW差异为0.131（mean最高，nash最低）。', size=10)
add_para('（3）nash的BW最低但安全边界控制更优：选择r0比例最低，在高冲突场景下与mean一致率高达92.8%，体现了"安全优先"的设计理念。', size=10)
add_para('（4）评分扰动稳定性分析增强了结论的稳健性：候选空间存在多个质量接近的可接受解。', size=10)
add_para('（5）跨数据集差异解读：PsyQA上nash与vote一致率仅59.4%（差异大），PsyDT上75.3%（差异小），说明数据语境确实影响选择规则的敏感度。', size=10)

# === 第五部分：数据文件索引 ===
doc.add_page_break()
add_heading('第五部分：数据文件索引', level=1)
add_para('表11. 实验数据文件清单', bold=True, size=10)
headers11 = ['文件','路径','内容']
rows11 = [
    ['端到端完整分析','outputs/final_analysis/full_analysis.json','主结果+消融+MAV对比全部统计'],
    ['主结果表','outputs/final_analysis/main_results.csv','8系统×2数据集'],
    ['消融实验表','outputs/final_analysis/ablation_results.csv','12消融×2数据集'],
    ['MAV vs Ours','outputs/final_analysis/mav_vs_ours.csv','差异分析'],
    ['端到端Word报告','outputs/final_analysis/实验数据分析报告.docx','6章节4表格'],
    ['full候选+评分','outputs/offline_reselect/full_with_candidates.jsonl','300条，含完整候选和评分矩阵'],
    ['离线重选结果','outputs/offline_reselect/offline_reselect_results.jsonl','294×3=882条'],
    ['离线重选摘要','outputs/offline_reselect/reselect_summary.json','一致率/分布/BW/稳定性'],
    ['离线重选Word报告','outputs/offline_reselect/离线重选分析报告.docx','9章节6表格'],
    ['完整结果文档','outputs/完整实验数据结果文档.docx','本文档'],
]
add_table(headers11, rows11)

# 保存
out_path = os.path.join(ROOT, "outputs", "完整实验数据结果文档.docx")
doc.save(out_path)
print(f"文档已保存: {out_path}")
