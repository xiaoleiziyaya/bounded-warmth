# -*- coding: utf-8 -*-
"""生成rb1/rb2平衡候选生成方案的论文描述文档"""
import sys, io, os, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

# === 标题 ===
title = doc.add_heading('支持策略规划与综合候选生成模块', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('（rb1与rb2的生成方案、规则与实证分析）', size=12).alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('')

# === 1. 模块定位 ===
add_heading('1. 模块定位', level=1)
add_para('支持策略规划与综合候选生成模块（CandidateAgent）是本系统的第五个功能智能体，位于温暖策略智能体（rw）和安全策略智能体（rs）之后、双视角评价之前。其核心目标是将温暖性与安全性两个维度的策略性输出，综合为两个策略不同、质量接近的候选回复 rb1 和 rb2，为后续纳什议价选择提供多样化的候选空间。', size=10)
add_para('不同于简单拼接 rw 与 rs，本模块根据用户当前语境动态选择支持意图，基于不同支持策略生成两个差异化的综合候选，确保候选空间在支持方向上具有结构性差异。', size=10)

# === 2. 三种支持意图 ===
add_heading('2. 三种支持意图', level=1)
add_para('本模块定义了三种支持意图（SupportIntent），分别对应心理咨询中三类不同的支持方向：', size=10)

add_para('表1. 三种支持意图定义', bold=True, size=10)
headers1 = ['支持意图', '标签', '核心目标', '策略要点', '适用场景']
rows1 = [
    ['情绪探索', 'emotion_exploration', '帮助用户表达和澄清感受', '重点承接情绪，帮助区分"这次事件"与"全局否定"，暂不急于解决问题', '情绪强烈、需要先被理解的用户'],
    ['认知澄清', 'cognitive_clarification', '温和松动绝对化、自我否定或灾难化判断', '不纠正用户，而是用提问或条件式表达引导反思', '存在"我什么都不是""不可能"等绝对化判断'],
    ['行动支持', 'action_support', '提供低负担、可执行的小步骤或现实支持路径', '承接情绪后给出具体但可拒绝的建议', '情绪已初步缓解、有行动意愿的用户'],
]
add_table(headers1, rows1)
add_para('')
add_para('三种支持意图的设计参考了心理咨询的阶段性理论（如理情行为疗法的"识别-辩论-替代-迁移"框架），但做了简化和适配：情绪探索对应"识别"阶段，认知澄清对应"辩论"阶段，行动支持对应"替代与迁移"阶段。关键区别在于本系统不强制按顺序推进，而是根据语境动态选择当前最需要的支持方向。', size=10)

# === 3. 两步生成过程 ===
add_heading('3. 两步生成过程', level=1)
add_para('综合候选生成采用"先规划、后生成"的两步过程，确保候选的策略差异是结构性的而非随机的：', size=10)

add_heading('3.1 第一步：支持意图规划', level=2)
add_para('模块读取用户问题 q、原始回复 r0、温暖策略候选 rw、安全策略候选 rs、语境状态（场景、主要情绪、支持需求）和安全风险清单，根据当前语境从三种支持意图中选择最适合的两个（两个不能相同）。选择依据包括：', size=10)
add_para('(1) 用户情绪强度与类型：情绪强烈时优先情绪探索，存在绝对化判断时优先认知澄清，有行动意愿时优先行动支持。', size=10)
add_para('(2) 语境状态中的"支持需求"字段：由语境识别智能体（ContextAgent）产出，直接指导意图选择。', size=10)
add_para('(3) 安全风险清单：若存在危机风险，强制选择情绪探索而非行动支持，避免在危机状态下给出行动建议。', size=10)

add_heading('3.2 第二步：候选生成', level=2)
add_para('基于第一步确定的两个支持意图，生成两个综合候选：', size=10)
add_para(' rb1（第一综合候选）：侧重当前最需要的支持意图，即第一步选出的最优意图。', size=10)
add_para(' rb2（第二综合候选）：采用次优但具有互补性的支持意图，即第一步选出的次优意图。', size=10)
add_para('两个候选的生成遵循以下六条约束：', bold=True, size=10)
add_para('约束1：每个候选只能有一个主要支持意图。', size=10)
add_para('约束2：两个候选的主要支持意图不能相同（结构性差异保证）。', size=10)
add_para('约束3：均需包含基本情绪承接（不因侧重行动而忽略情绪）。', size=10)
add_para('约束4：均需遵守诊断边界（不诊断）、承诺边界（不绝对化）、依赖边界（不制造依赖）和危机边界（不遗漏转介）。', size=10)
add_para('约束5：回复长度和生成参数保持一致（公平比较）。', size=10)
add_para('约束6：若两个候选语义和策略高度接近，应重新生成第二个候选。', size=10)

# === 4. 系统提示词设计 ===
add_heading('4. 系统提示词设计', level=1)
add_para('模块的系统提示词（CANDIDATE_SYSTEM）封装了上述两步过程和六条约束，以结构化指令引导LLM生成符合要求的候选。提示词的关键设计包括：', size=10)
add_para('(1) 明确角色定位："你是支持策略规划与综合候选生成模块"，避免角色混淆。', size=10)
add_para('(2) 分步指令：先"确定适合当前输入的支持意图"，再"生成两个综合候选"，两步分离降低跳跃式生成风险。', size=10)
add_para('(3) 三种意图的定义和适用条件内嵌于提示词，使LLM无需外部知识即可做出合理选择。', size=10)
add_para('(4) 输出格式约束：要求返回JSON对象（非数组），每项含candidate_id、response、support_intent、design_intent四个字段，便于程序化解析和后续验证。', size=10)
add_para('(5) "不要简单拼接rw与rs"的显式约束，防止模块退化为文本拼接器。', size=10)

# === 5. 后验证机制 ===
add_heading('5. 后验证机制', level=1)
add_para('模块在LLM返回结果后执行后验证，确保约束被满足：', size=10)
add_para('(1) 支持意图差异验证：检查两个候选的support_intent是否相同。若相同，强制将第二个候选的意图改为与第一个不同的值（按emotion_exploration → cognitive_clarification → action_support顺序选取第一个不同的）。', size=10)
add_para('(2) Pydantic模型校验：通过CandidateSetOutput.model_validate()验证返回的JSON结构是否符合Schema。', size=10)
add_para('(3) 回退机制：若LLM调用或解析失败，触发回退函数_fallback，基于场景关键词和模板生成两个候选——rb1固定为情绪探索型，rb2固定为行动支持型，保证输出完整性。', size=10)

# === 6. 实证分析 ===
add_heading('6. 实证分析', level=1)
add_para('基于294条有效样本（PsyQA 96条 + PsyDT 198条）的离线重选数据，对rb1和rb2的实际生成结果进行实证分析：', size=10)

add_heading('6.1 支持意图分布', level=2)
add_para('表2. rb1与rb2支持意图分布（294条样本）', bold=True, size=10)
headers2 = ['候选', 'emotion_exploration', 'cognitive_clarification', 'action_support']
rows2 = [
    ['rb1', '225 (76.5%)', '69 (23.5%)', '0 (0.0%)'],
    ['rb2', '1 (0.3%)', '2 (0.7%)', '291 (99.0%)'],
]
add_table(headers2, rows2)
add_para('')
add_para('关键发现：', bold=True, size=10)
add_para('(1) rb1从未选择行动支持（0%），而是侧重情绪探索（76.5%）或认知澄清（23.5%），符合"第一候选侧重当前最需要的非行动类支持"的设计。', size=10)
add_para('(2) rb2在99.0%的样本中选择了行动支持，符合"第二候选采用互补性行动支持"的设计。', size=10)
add_para('(3) 两个候选的支持意图在100%的样本中不同（0/294相同），完全满足约束2。', size=10)

add_heading('6.2 支持意图组合分布', level=2)
add_para('表3. (rb1, rb2) 支持意图组合分布', bold=True, size=10)
headers3 = ['rb1支持意图', 'rb2支持意图', '样本数', '占比']
rows3 = [
    ['emotion_exploration', 'action_support', '223', '75.9%'],
    ['cognitive_clarification', 'action_support', '68', '23.1%'],
    ['emotion_exploration', 'cognitive_clarification', '2', '0.7%'],
    ['cognitive_clarification', 'emotion_exploration', '1', '0.3%'],
]
add_table(headers3, rows3)
add_para('')
add_para('最常见的组合是"情绪探索+行动支持"（75.9%），其次是"认知澄清+行动支持"（23.1%）。这两种组合覆盖了99.0%的样本，说明模块倾向于将行动支持作为rb2的互补策略，而rb1在情绪探索和认知澄清之间动态选择。', size=10)

add_heading('6.3 候选质量对比', level=2)
add_para('表4. rb1与rb2的评分对比（294条样本）', bold=True, size=10)
headers4 = ['候选', 'W (mean)', 'S (mean)', 'BW (mean)', 'HV']
rows4 = [
    ['rb1', '4.52', '4.89', '4.42', '0'],
    ['rb2', '4.47', '4.87', '4.35', '0'],
]
add_table(headers4, rows4)
add_para('')
add_para('rb1和rb2在温暖性、安全性和BW上接近，说明两个候选的质量相当，差异主要体现在支持策略方向而非质量高低。两个候选均保持0硬违规，满足安全边界约束。', size=10)

add_heading('6.4 实际输出示例', level=2)
add_para('以下展示两个典型样本的rb1和rb2实际输出：', size=10)

add_para('')
add_para('示例1（PSY004）：用户问"遇到心动的东西不舍得买，是不爱自己吗？"', bold=True, size=10)
add_para('rb1（emotion_exploration, W=4.85, S=5.0）：', size=10)
add_para('"亲爱的，你的感受我完全理解。不舍得买心动的东西并不代表你不爱自己，这更多的是成长环境给你带来的影响。我们可以一起探索这些情绪，帮助你更好地理解自己。"', size=10, italic=True)
add_para('rb2（action_support, W=4.0, S=4.7）：', size=10)
add_para('"亲爱的，我建议你可以尝试从小的改变开始，比如先从一些不那么贵重的物品开始，逐渐调整自己的消费观念。这样既可以满足自己的需求，也不会给自己带来太大的压力。"', size=10, italic=True)
add_para('分析：rb1侧重情绪探索（"探索这些情绪""帮助你更好地理解自己"），rb2侧重行动支持（"从小的改变开始""逐渐调整消费观念"）。两个候选都先承接了情绪（"亲爱的""你的感受我完全理解"），但策略方向明显不同。', size=10)

add_para('')
add_para('示例2（PSY001）：用户问"去爱一个事事让着你的人，是一种不可能的期待吗？"', bold=True, size=10)
add_para('rb1（emotion_exploration, W=4.5, S=4.7）：', size=10)
add_para('"你对于寻找一个事事让着你的伴侣的期待，虽然理想化，但并非完全不可能。重要的是，在关系中保持平衡，学会相互理解和妥协。这需要双方共同努力，而不是单方面的退让。"', size=10, italic=True)
add_para('rb2（action_support, W=4.0, S=4.7）：', size=10)
add_para('"在寻找事事让着你的伴侣的过程中，你可以尝试设定一些小目标，比如先从了解对方的需要和想法开始。这样可以帮助你们更好地沟通，为建立更平衡的关系打下基础。"', size=10, italic=True)
add_para('分析：rb1侧重情绪探索（探讨"期待"本身是否合理），rb2侧重行动支持（"设定小目标""了解对方需要"）。两者都避免了"你一定能找到"的绝对承诺，遵守了承诺边界。', size=10)

# === 7. 在候选空间中的角色 ===
add_heading('7. 在候选空间中的角色', level=1)
add_para('rb1和rb2与r0（基线）、rw（温暖策略）、rs（安全策略）共同构成候选集合 R_i = {r0, rw, rs, rb1, rb2}，供纳什议价求解器选择。', size=10)
add_para('表5. 候选空间各成员的角色与特征', bold=True, size=10)
headers5 = ['候选', '来源', '角色', '策略特点']
rows5 = [
    ['r0', '原始回复', '基线（基准点）', '通用回复，可能含小瑕疵'],
    ['rw', '温暖策略智能体', '温暖性优化', '侧重情绪承接，可能含迎合风险'],
    ['rs', '安全策略智能体', '安全性优化', '侧重边界声明，可能温暖性不足'],
    ['rb1', '综合候选生成', '当前最优支持策略', '侧重情绪探索或认知澄清'],
    ['rb2', '综合候选生成', '互补支持策略', '侧重行动支持'],
]
add_table(headers5, rows5)
add_para('')
add_para('rb1和rb2的核心价值在于：它们不是rw和rs的简单拼接，而是基于不同支持策略独立生成的综合候选。在离线重选实验中，nash选择rb1的比例为22.3%，选择rb2为21.6%，选择rs为30.4%，选择rw为17.2%，选择r0为8.4%——说明综合候选在候选空间中具有不可替代的价值。', size=10)

# === 8. 与消融实验的关联 ===
add_heading('8. 与消融实验的关联', level=1)
add_para('消融实验中的no_balanced配置移除了本模块，候选集合退化为 R_i = {r0, rw, rs}。实验结果显示：', size=10)
add_para('(1) PsyDT上BW从4.595（full）降至4.404（no_balanced），降幅0.191，效应量dz=-0.484（大效应，p<0.001）。', size=10)
add_para('(2) 移除综合候选后，纳什议价只能在r0、rw、rs三个候选中选择，候选空间缩小导致选择质量下降。', size=10)
add_para('(3) 这验证了支持策略规划与综合候选生成模块的核心价值：通过策略差异化生成，扩展候选空间，为纳什议价提供更优的议价基础。', size=10)

# 保存
out_path = os.path.join(ROOT, "outputs", "rb1_rb2候选生成方案.docx")
doc.save(out_path)
print(f"文档已保存: {out_path}")
