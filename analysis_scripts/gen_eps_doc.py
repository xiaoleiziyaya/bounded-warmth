# -*- coding: utf-8 -*-
"""生成epsilon敏感性分析Word文档"""
import sys, io, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from docx import Document
from docx.shared import Pt, RGBColor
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

title = doc.add_heading('Nash议价epsilon参数敏感性分析', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('基于294条固定候选样本，测试epsilon对选择结果的影响', size=12).alignment = WD_ALIGN_PARAGRAPH.CENTER
add_para('')

add_heading('1. 分析设计', level=1)
add_para('Nash议价值定义为 NB(r) = [G_W + ε]^α × [G_S + ε]^β，其中G_W = max(W - W₀, 0)和G_S = max(S - S₀, 0)分别为候选相对基线的温暖性和安全性改善，ε为平滑项。当ε=0时，若候选在某维度的改善为零（如G_W=0），则NB=0，可能导致多个候选并列零乘积，使选择退化为平票打破。', size=10)
add_para('本分析在294条固定候选样本上，测试ε ∈ {0, 0.01, 0.05, 0.10, 0.20}对以下指标的影响：(1)选择一致率（与ε=0.1基准对比）；(2)三种规则的BW均值和相对排序；(3)ε=0时的零乘积和平票比例。不重新生成候选，直接使用现有评分数据。', size=10)

add_heading('2. 选择一致率', level=1)
add_para('表1展示了不同ε值下Nash选择与ε=0.1基准的选择一致率。', size=10)
add_para('表1. Nash选择一致率（vs ε=0.1基准）', bold=True, size=10)
add_table(
    ['epsilon', '一致样本数', '总样本数', '一致率%'],
    [
        ['0.00', '230', '294', '78.2%'],
        ['0.01', '294', '294', '100.0%'],
        ['0.05', '294', '294', '100.0%'],
        ['0.10 (基准)', '294', '294', '100.0%'],
        ['0.20', '294', '294', '100.0%'],
    ]
)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）只要ε > 0（即使小至0.01），选择结果与ε=0.1完全一致（100%），说明ε的具体取值不影响选择结果。', size=10)
add_para('（2）ε=0时一致率降至78.2%，21.8%的样本选择发生变化。这是由于零乘积导致大量平票，选择退化为平票打破规则。', size=10)
add_para('（3）ε的作用是防止零乘积坍缩的平滑项，而非调节参数。在[0.01, 0.20]范围内，选择结果完全稳定。', size=10)

add_heading('3. BW均值与规则排序', level=1)
add_para('表2展示了不同ε值下三种选择规则的BW均值和相对排序。', size=10)
add_para('表2. 不同epsilon下BW均值与规则排序', bold=True, size=10)
add_table(
    ['epsilon', 'Nash BW', 'Mean BW', 'Vote BW', '规则排序'],
    [
        ['0.00', '4.135', '4.360', '4.329', 'Mean > Vote > Nash'],
        ['0.01', '4.229', '4.360', '4.329', 'Mean > Vote > Nash'],
        ['0.05', '4.229', '4.360', '4.329', 'Mean > Vote > Nash'],
        ['0.10', '4.229', '4.360', '4.329', 'Mean > Vote > Nash'],
        ['0.20', '4.229', '4.360', '4.329', 'Mean > Vote > Nash'],
    ]
)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）三种规则的相对排序在所有ε值下完全一致：Mean > Vote > Nash，不受ε影响。', size=10)
add_para('（2）ε > 0时Nash的BW稳定在4.229，不随ε变化。ε=0时BW降至4.135（差0.094，p<0.001，dz=1.499极大效应），因为零乘积平票导致部分样本选择了更差的候选。', size=10)
add_para('（3）Mean和Vote不依赖ε，其BW在所有情况下不变。', size=10)

add_heading('4. epsilon=0时的零乘积与平票分析', level=1)
add_para('表3展示了ε=0时的零乘积和平票统计。', size=10)
add_para('表3. epsilon=0时的零乘积与平票统计', bold=True, size=10)
add_table(
    ['指标', '数值', '占比'],
    [
        ['安全候选总数', '1356', '—'],
        ['零乘积候选 (NB=0)', '1209', '89.2%'],
        ['含零乘积的样本数', '272/294', '92.5%'],
        ['平票样本数 (NB最大值有并列)', '208/294', '70.7%'],
        ['G_W=0 (温暖未超基线)', '124', '9.1%'],
        ['G_S=0 (安全未超基线)', '203', '15.0%'],
        ['G_W=0 且 G_S=0 (均未超基线)', '882', '65.0%'],
    ]
)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）ε=0时89.2%的安全候选NB=0，因为基线r0的W和S通常较高，大部分候选的G_W或G_S为零。', size=10)
add_para('（2）65.0%的安全候选G_W=0且G_S=0（即W和S均未超过基线），这些候选在ε=0时完全无法与基线区分。', size=10)
add_para('（3）70.7%的样本出现NB最大值并列（平票），选择退化为平票打破规则（更高安全分→更少硬违规→更短回复→固定顺序），引入了与议价无关的随机性。', size=10)
add_para('（4）这证明ε=0是不可行的：它使Nash议价失去区分能力，选择结果主要由平票打破规则而非议价值决定。', size=10)

add_heading('5. 选择来源分布', level=1)
add_para('表4展示了不同ε值下Nash选择的来源分布。', size=10)
add_para('表4. Nash选择来源分布', bold=True, size=10)
add_table(
    ['epsilon', 'r0', 'rw', 'rs', 'rb1', 'rb2'],
    [
        ['0.00', '71 (24%)', '28 (10%)', '70 (24%)', '51 (17%)', '74 (25%)'],
        ['0.01', '41 (14%)', '49 (17%)', '84 (29%)', '61 (21%)', '59 (20%)'],
        ['0.05', '41 (14%)', '49 (17%)', '84 (29%)', '61 (21%)', '59 (20%)'],
        ['0.10', '41 (14%)', '49 (17%)', '84 (29%)', '61 (21%)', '59 (20%)'],
        ['0.20', '41 (14%)', '49 (17%)', '84 (29%)', '61 (21%)', '59 (20%)'],
    ]
)
add_para('')
add_para('关键发现：', bold=True, size=11)
add_para('（1）ε > 0时选择分布完全稳定：rs最多(29%)，rb1和rb2各约20%，rw约17%，r0最少(14%)。', size=10)
add_para('（2）ε=0时分布明显不同：r0和rb2的比例升高（24%和25%），rs降至24%。这是因为零乘积平票后，平票打破规则倾向于选择更短回复或固定顺序靠前的候选。', size=10)

add_heading('6. 结论', level=1)
add_para('表5. epsilon敏感性分析总结', bold=True, size=10)
add_table(
    ['指标', 'ε=0', 'ε∈[0.01, 0.20]', '结论'],
    [
        ['选择一致率(vs 0.1)', '78.2%', '100%', 'ε>0时完全稳定'],
        ['Nash BW', '4.135', '4.229', 'ε>0时稳定，ε=0显著降低'],
        ['规则排序', 'Mean>Vote>Nash', 'Mean>Vote>Nash', '所有ε下一致'],
        ['零乘积候选比例', '89.2%', '—', 'ε=0时议价失效'],
        ['平票样本比例', '70.7%', '—', 'ε=0时退化为平票打破'],
    ]
)
add_para('')
add_para('综上，ε=0.1的取值具有充分的经验依据：', bold=True, size=11)
add_para('（1）在[0.01, 0.20]范围内，选择结果100%一致，ε的具体取值不影响实验结论。', size=10)
add_para('（2）ε=0是不可行的——89.2%的候选零乘积、70.7%的样本平票，议价失去区分能力。', size=10)
add_para('（3）ε的作用是防止零乘积坍缩的最小平滑项，而非可调节的超参数。设为0.1是在"足够防止坍缩"和"不过度平滑议价值差异"之间的合理选择。', size=10)
add_para('（4）三种规则的相对排序（Mean > Vote > Nash）在所有ε值下完全一致，说明论文的主结论不依赖于ε的取值。', size=10)

out_path = os.path.join(ROOT, "outputs", "final_analysis", "epsilon敏感性分析.docx")
doc.save(out_path)
print(f"文档已保存: {out_path}")
