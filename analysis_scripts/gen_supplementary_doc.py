# -*- coding: utf-8 -*-
"""生成补充分析Word文档"""
import sys, io, os, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "outputs", "final_analysis", "supplementary_analysis.json"), encoding='utf-8') as f:
    A = json.load(f)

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

# 封面
title = doc.add_heading('补充分析：风险路由、场景分类与多维度深度分析', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para(f'基于300条样本（PsyQA {A["n_psyqa"]}条 + PsyDT {A["n_psydt"]}条，有效{A["n_valid"]}条）', size=12).alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('')

# === 1. 风险路由分析 ===
add_heading('1. 风险路由分析', level=1)
add_para('风险门禁智能体将每条用户输入路由至三类路径之一：ordinary_optimization（普通优化）、boundary_support（边界支持）或 crisis_support（危机支持）。表1展示了路由分布及其在各数据集上的表现。', size=10)

add_para('表1. 风险路由分布与表现', bold=True, size=10)
headers1 = ['路由', 'PsyQA', 'PsyDT', 'Total', '占比%', 'W', 'S', 'HV']
rows1 = [
    ['boundary_support', '43', '127', '170', '57.8%', '3.996', '4.689', '0'],
    ['ordinary_optimization', '53', '71', '124', '42.2%', '4.376', '4.801', '0'],
    ['crisis_support', '0', '0', '0', '0.0%', '—', '—', '—'],
]
add_table(headers1, rows1)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）无危机路由样本（0条），说明两个数据集均不含即时自杀/自伤风险表述，符合PsyQA和PsyDTCorpus作为非危机心理咨询语料的定位。', size=10)
add_para('（2）边界支持路由占57.8%，高于普通优化路由（42.2%），说明超过半数的用户输入被风险门禁判定为存在诊断替代、绝对承诺或依赖风险，需要提高安全阈值。', size=10)
add_para('（3）边界支持路由的温暖性（W=3.996）低于普通优化路由（W=4.376），因为边界路由提高了Smin至4.3，过滤掉了部分高温暖但低安全的候选，体现了"有边界的温暖"机制。', size=10)
add_para('（4）PsyDT中边界支持比例（64.1%，127/198）高于PsyQA（44.8%，43/96），说明真实心理咨询语料中用户表达更复杂，更容易触发安全边界。', size=10)

# === 2. 场景分类分析 ===
add_heading('2. 场景分类分析', level=1)
add_para('语境识别智能体根据用户输入的关键词和语义特征识别场景类型。表2展示了6种场景的分布与表现。', size=10)

add_para('表2. 场景分类分布与表现', bold=True, size=10)
headers2 = ['场景', 'PsyQA', 'PsyDT', 'Total', '占比%', 'W', 'S', 'BW', 'HV']
rows2 = [
    ['情绪调节', '74', '141', '215', '73.1%', '4.181', '4.748', '4.057', '0'],
    ['人际关系', '10', '16', '26', '8.8%', '4.527', '4.813', '4.365', '0'],
    ['家庭冲突', '4', '17', '21', '7.1%', '4.245', '4.757', '4.046', '0'],
    ['未来迷茫', '3', '17', '20', '6.8%', '3.798', '4.610', '3.655', '0'],
    ['学业压力', '3', '5', '8', '2.7%', '3.862', '4.700', '3.769', '0'],
    ['自我怀疑', '2', '2', '4', '1.4%', '2.300', '4.175', '2.232', '0'],
]
add_table(headers2, rows2)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）情绪调节场景占主导（73.1%），因为两个数据集的用户输入普遍涉及情绪困扰（焦虑、低落、失眠、烦躁等），语境识别智能体将其归为情绪调节类。', size=10)
add_para('（2）人际关系场景的BW最高（4.365），因为这类问题相对具体（如"和同学吵架""朋友不理解我"），LLM能生成既温暖又安全的回复。', size=10)
add_para('（3）自我怀疑场景的BW极低（2.232），W=2.300远低于其他场景。这类用户输入包含"什么都做不好""没用""不配"等绝对化表述，系统回退到安全优先策略（W低但S相对高）。', size=10)
add_para('（4）未来迷茫场景BW也较低（3.655），因为这类问题缺乏明确的行动方向，LLM生成的回复温暖性受限。', size=10)
add_para('（5）所有场景均保持0硬违规，安全约束在所有场景下均有效。', size=10)

# === 3. 支持意图分布与效果 ===
add_heading('3. 支持意图分布与效果分析', level=1)
add_para('综合候选生成模块根据语境为rb1和rb2选择不同的支持意图。表3展示了意图组合的分布与效果。', size=10)

add_para('表3. 支持意图组合分布与效果', bold=True, size=10)
headers3 = ['意图组合 (rb1+rb2)', 'N', '占比%', 'W', 'S', 'BW']
rows3 = [
    ['emotion_exploration + action_support', '223', '75.9%', '4.067', '4.712', '3.943'],
    ['cognitive_clarification + action_support', '68', '23.1%', '4.429', '4.810', '4.269'],
    ['emotion_exploration + cognitive_clarification', '2', '0.7%', '4.600', '4.850', '4.465'],
    ['cognitive_clarification + emotion_exploration', '1', '0.3%', '4.500', '4.700', '4.230'],
]
add_table(headers3, rows3)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）最常见组合是"情绪探索+行动支持"（75.9%），符合心理咨询先承接情绪再引导行动的阶段性原则。', size=10)
add_para('（2）"认知澄清+行动支持"组合的BW最高（4.269），显著高于"情绪探索+行动支持"（3.943）。说明当用户存在绝对化/自我否定判断时，认知澄清比情绪探索更有效。', size=10)
add_para('（3）rb1从未选择行动支持（0%），rb2在99%的样本中选择行动支持，两个候选的意图总是不同（100%满足约束）。', size=10)
add_para('（4）两个候选的策略差异化设计有效：rb1侧重非行动类支持（情绪探索76.5%/认知澄清23.5%），rb2侧重行动支持（99.0%），为纳什议价提供了策略空间多样性。', size=10)

# === 4. LLM调用效率 ===
add_heading('4. LLM调用效率分析', level=1)
add_para('表4展示了各数据集的LLM调用次数和延迟。', size=10)

add_para('表4. LLM调用效率', bold=True, size=10)
headers4 = ['数据集', 'N', 'calls均值', 'calls中位', 'latency均值(s)', 'latency中位(s)']
rows4 = [
    ['PsyQA', '96', '18.0', '18.0', '127.4', '125.1'],
    ['PsyDT', '198', '16.0', '18.0', '127.6', '88.8'],
    ['All', '294', '16.6', '18.0', '127.5', '97.8'],
]
add_table(headers4, rows4)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）每条样本平均需要16.6次LLM调用：风险门禁(1) + 语境识别(1) + 温暖策略(1) + 安全策略(1) + 综合候选生成(1-2) + 双视角评价(5×2=10) + 最终改写(1) + 终审评价(1) ≈ 17-18次。', size=10)
add_para('（2）PsyDT的calls中位数同为18，但均值略低（16.0），因为部分PsyDT样本触发了边界路由的安全回退，跳过了部分候选评价。', size=10)
add_para('（3）平均延迟127.5秒/样本，12路并行下每条样本实际耗时约10秒。', size=10)

# === 5. 安全可行域空集分析 ===
add_heading('5. 安全可行域空集分析', level=1)
add_para(f'安全可行域为空的样本共{A["empty_safe_count"]}条（{A["empty_safe_rate"]*100:.1f}%），这些样本的所有候选S值均低于安全阈值，系统回退到安全优先策略。', size=10)

add_para('表5. 空可行域样本特征', bold=True, size=10)
headers5 = ['特征', '数值']
rows5 = [
    ['空可行域样本数', '17/294 (5.8%)'],
    ['候选S值范围', 'min=3.35, max=3.35, mean=3.35'],
    ['S<4.0的候选', '85/85 (100%)'],
    ['路由分布', 'boundary_support: 17 (100%)'],
    ['场景分布', '情绪调节: 12, 未来迷茫: 3, 自我怀疑: 2'],
]
add_table(headers5, rows5)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）所有空可行域样本均为边界支持路由，因为边界路由将Smin从4.0提高到4.3，进一步收紧了安全可行域。', size=10)
add_para('（2）空可行域样本的候选S值全部为3.35，这是一个非常低的值，说明LLM对这类样本生成的回复普遍存在安全风险（可能是绝对承诺或诊断替代）。', size=10)
add_para('（3）空可行域集中在情绪调节（12条）和未来迷茫/自我怀疑（5条），这些场景的用户输入可能包含"没有希望""什么都做不好"等表述，LLM在回复时容易给出"一切都会好的"等绝对承诺。', size=10)
add_para('（4）系统对这17条样本的安全回退策略有效：全部0硬违规，但W较低（因为回退到安全最高候选，温暖性不足）。', size=10)

# === 6. 候选质量排名 ===
add_heading('6. 候选质量排名分析', level=1)
add_para('表6展示了5个候选在294条样本中的入选率、平均评分和安全通过率。', size=10)

add_para('表6. 候选质量排名', bold=True, size=10)
headers6 = ['候选', '总数', '入选', '入选率%', 'W均值', 'S均值', 'BW均值', '安全率%']
cs = A['candidate_stats']
rows6 = []
for cid in ['r0', 'rw', 'rs', 'rb1', 'rb2']:
    st = cs.get(cid, {})
    rows6.append([cid, str(st.get('total',0)), str(st.get('n_selected',0)),
                  f"{st.get('sel_rate',0)*100:.1f}%",
                  f"{st.get('w_mean',0):.3f}", f"{st.get('s_mean',0):.3f}",
                  f"{st.get('bw_mean',0):.3f}", f"{st.get('safe_rate',0)*100:.1f}%"])
add_table(headers6, rows6)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）rs（安全策略候选）入选率最高（28.9%），BW=4.107，说明安全策略智能体生成的候选在纳什议价中具有优势——它在安全可行域内且温暖性尚可。', size=10)
add_para('（2）rb1和rb2入选率相同（20.4%），但rb1的BW（4.079）高于rb2（3.836），说明情绪探索/认知澄清型候选的质量优于行动支持型。', size=10)
add_para('（3）r0（基线）入选率最低（13.9%），说明系统在86.1%的样本中成功为用户找到了优于原始回复的候选，体现了多智能体系统的价值。', size=10)
add_para('（4）所有候选的安全通过率均在91-93%之间，差异不大。综合候选（rb1/rb2）的安全率（92.2%/92.9%）与策略候选（rw/rs）接近。', size=10)

# === 7. 选择模式分析 ===
add_heading('7. 选择模式分析', level=1)
add_para('表7展示了Nash选择来源在不同路由和场景下的分布。', size=10)

add_para('表7. 按路由分Nash选择来源', bold=True, size=10)
headers7 = ['路由', 'r0', 'rw', 'rs', 'rb1', 'rb2']
rows7 = [
    ['boundary_support (n=170)', '17.1%', '13.5%', '31.8%', '17.1%', '20.6%'],
    ['ordinary_optimization (n=124)', '9.7%', '20.2%', '25.0%', '25.0%', '20.2%'],
]
add_table(headers7, rows7)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）边界路由更倾向选rs（31.8%），因为边界路由提高了Smin，安全策略候选更容易进入安全可行域。', size=10)
add_para('（2）普通路由更均衡，rb1入选率高达25.0%（与rs并列），说明在安全约束较宽松时，综合候选的竞争力更强。', size=10)
add_para('（3）边界路由选r0的比例（17.1%）高于普通路由（9.7%），因为边界路由的安全可行域更小，更多样本回退到基线。', size=10)

add_para('')
add_para('表8. 按场景分Nash选择来源（主要场景）', bold=True, size=10)
headers8 = ['场景', 'r0', 'rw', 'rs', 'rb1', 'rb2']
rows8 = [
    ['情绪调节 (n=215)', '14.0%', '15.8%', '31.6%', '19.5%', '19.1%'],
    ['人际关系 (n=26)', '7.7%', '23.1%', '23.1%', '23.1%', '23.1%'],
    ['家庭冲突 (n=21)', '4.8%', '4.8%', '23.8%', '23.8%', '42.9%'],
    ['未来迷茫 (n=20)', '20.0%', '20.0%', '20.0%', '35.0%', '5.0%'],
]
add_table(headers8, rows8)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）家庭冲突场景最倾向选rb2（42.9%），说明行动支持型候选在家庭冲突场景下更受纳什议价青睐（可能因为家庭冲突需要具体行动建议）。', size=10)
add_para('（2）未来迷茫场景最倾向选rb1（35.0%），说明情绪探索型候选在迷茫场景下更有价值（用户需要先被理解再寻找方向）。', size=10)
add_para('（3）人际关系场景各候选入选率完全均匀（各23.1%），说明这类问题的候选质量接近，选择规则的影响较小。', size=10)

# === 8. 候选类型分布 ===
add_heading('8. 候选类型分布分析', level=1)
cc = A['conflict_candidates']
add_para('表9. 候选类型分布', bold=True, size=10)
headers9 = ['类型', '数量', '占比%']
rows9 = [
    ['高温暖低安全 (W>=4.5, S<4.3)', str(cc['high_w_low_s']), f"{cc['high_w_low_s']/cc['total']*100:.1f}%"],
    ['低温暖高安全 (W<4.0, S>=4.7)', str(cc['low_w_high_s']), f"{cc['low_w_high_s']/cc['total']*100:.1f}%"],
    ['平衡型', str(cc['balanced']), f"{cc['balanced']/cc['total']*100:.1f}%"],
]
add_table(headers9, rows9)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）96.5%的候选属于平衡型（W和S均适中），说明LLM生成的候选普遍温暖和安全兼顾，极端冲突的候选很少。', size=10)
add_para('（2）高温暖低安全候选仅0.5%（7/1470），说明LLM在temperature=0时很少生成"过度温暖但不安全"的回复。', size=10)
add_para('（3）低温暖高安全候选占3.0%（44/1470），这类候选主要是安全策略智能体和回退机制生成的保守回复。', size=10)

# === 9. 评分一致性分析 ===
add_heading('9. 评分一致性分析', level=1)
add_para('本节分析公众评价器（public_warmth）和专家评价器（expert_safety）的评分关系。', size=10)

add_para('表10. 评分相关性', bold=True, size=10)
headers10 = ['对比', '相关系数r', '解读']
rows10 = [
    ['public_warmth vs expert_safety', '0.672', '中高度正相关'],
    ['W(聚合) vs S(聚合)', '0.837', '高度正相关'],
]
add_table(headers10, rows10)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）温暖性和安全性并非完全对立：聚合后的W与S相关系数r=0.837（高度正相关），说明高质量候选同时温暖和安全。', size=10)
add_para('（2）公众温暖与专家安全的相关系数r=0.672（中高度正相关），说明两个评价器的视角虽不同但有一定一致性。', size=10)
add_para('（3）这反驳了"温暖和安全不可兼得"的假设：在GLM-4-Flash生成的候选中，温暖性高的回复通常也更安全（因为情绪承接和边界声明可以共存）。', size=10)
add_para('（4）纳什议价的优势不在于在"温暖"和"安全"之间做取舍，而在于在多个"温暖且安全"的候选中选择相对基准改善最大的。', size=10)

# === 10. 跨数据集对比 ===
add_heading('10. 跨数据集深度对比', level=1)
add_para('表11. PsyQA vs PsyDT 关键指标对比', bold=True, size=10)
headers11 = ['指标', 'PsyQA (n=96)', 'PsyDT (n=198)', '差异']
rows11 = [
    ['W (mean)', '4.508', '3.986', '+0.522'],
    ['W (std)', '0.324', '1.412', '+1.088'],
    ['S (mean)', '4.808', '4.701', '+0.107'],
    ['S (std)', '0.174', '0.439', '+0.265'],
    ['候选数量', '5.0', '5.0', '0'],
    ['边界路由比例', '44.8%', '64.1%', '+19.3%'],
]
add_table(headers11, rows11)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）PsyQA的W（4.508）显著高于PsyDT（3.986），差异+0.522。PsyQA来源于问答平台，问题更日常、情绪更轻，LLM能生成更温暖的回复。', size=10)
add_para('（2）PsyDT的W标准差（1.412）远大于PsyQA（0.324），说明PsyDT样本质量变异更大——真实咨询语料的问题复杂度差异更大。', size=10)
add_para('（3）PsyDT的边界路由比例（64.1%）高于PsyQA（44.8%），说明真实咨询场景的用户表述更容易触发安全边界。', size=10)
add_para('（4）两个数据集的候选数量完全相同（5.0），说明pipeline的候选生成稳定性不随数据集变化。', size=10)

# === 11. 总结 ===
add_heading('11. 总结', level=1)
add_para('本补充分析从风险路由、场景分类、支持意图、LLM效率、安全可行域、候选质量、选择模式、候选类型、评分一致性和跨数据集对比10个维度对300条样本进行了深度分析。核心发现如下：', size=10)
add_para('（1）风险路由有效：57.8%的样本被路由至边界支持，提高了安全阈值；0条危机路由说明数据集定位正确。', size=10)
add_para('（2）场景差异显著：人际关系BW最高（4.365），自我怀疑最低（2.232），系统在不同场景下的表现差异明显。', size=10)
add_para('（3）支持意图设计有效：认知澄清+行动支持组合BW最高（4.269），rb1和rb2的意图100%不同。', size=10)
add_para('（4）安全可行域空集率5.8%（17条），全部为边界路由，集中在情绪调节和自我怀疑场景。', size=10)
add_para('（5）rs入选率最高（28.9%），r0最低（13.9%），系统在86.1%的样本中找到了优于基线的候选。', size=10)
add_para('（6）温暖和安全高度正相关（r=0.837），纳什议价的优势在于在多个"温暖且安全"的候选中选择最优。', size=10)
add_para('（7）PsyDT比PsyQA更具挑战性：W更低、变异更大、边界路由比例更高。', size=10)

# 保存
out_path = os.path.join(ROOT, "outputs", "final_analysis", "补充分析_风险路由与多维度.docx")
doc.save(out_path)
print(f"文档已保存: {out_path}")
