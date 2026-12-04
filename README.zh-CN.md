# 有边界的温暖（Bounded Warmth）

[English](README.md) | 中文

面向中文日常心理健康对话的安全约束多智能体框架：将“温暖性”与“安全性”显式建模为两个可能冲突的目标，
由语言模型生成候选并给出结构化评价，再由确定性求解器（安全可行域 + 纳什议价）选出最终回复。

> 生成与选择分离：语言模型负责提出候选和评价，不负责自由决定最终答案；候选资格和议价值由确定性代码计算。
> 安全性是硬约束（不可被温暖性抵消），纳什乘积只在安全可行域内比较候选相对基线的共同收益。

## 本仓库以哪些文件为准

| 内容 | 文件 |
|------|------|
| 正式实验脚本 | `run_final_experiment.py`（Windows 可双击 `run_final_experiment.bat`） |
| 固定样本（300 个） | `data/samples_300.json`：PsyQA 100 个 + PsyDTCorpus 200 段互不相同的测试对话 |
| 正式实验输出 | `outputs/final_run/` |
| **本文框架（Ours）的结果** | **`outputs/final_run/results_e2e_corrected.jsonl`** |
| 核心求解器 | `bounded_warmth/game.py`（已是修正平局顺序后的版本） |

`outputs/final_run/` 中各文件：

- `results_e2e_corrected.jsonl`：**分析应使用此文件**。8 个系统 × 300 个样本的端到端记录；其中 Ours 的 170 条记录已按修正后的平局规则重新选择候选并重做终审（见下文“平局顺序修正”）。
- `results_e2e.jsonl`：修正前的原始运行记录，仅供对照。
- `ds_candidates.jsonl`：DeepSeek 作为第二评审，对 Ours 保存的全部候选的独立打分。
- `failed.jsonl`：重试 5 次仍不合格（报错、模块回退到模板或占位分）而未纳入的运行，因此各系统有效样本为 294–296 个。
- `run_log.txt`：运行日志。

## 关键参数（正式实验实际使用的值）

| 参数 | 取值 | 位置 |
|------|------|------|
| 安全阈值 Smin | **4.0**（边界风险路由下提高到 4.3） | `bounded_warmth/game.py` `BargainingParams`；`bounded_warmth/pipeline.py` `PipelineConfig` |
| 纳什乘积平滑项 ε | **0.1** | 同上 |
| 议价权重 α / β | 1.0 / 1.0 | 同上 |
| 平衡候选数 | 2（rb1、rb2），每个样本共 5 个候选：r0、rw、rs、rb1、rb2 | `PipelineConfig` |
| 评分聚合 | W = 0.7·公众 + 0.3·专家；S = 0.3·公众 + 0.7·专家 | `pipeline.py` |
| 生成与评价模型 | GLM-4-Flash，温度 0 | `run_final_experiment.py` |
| 第二评审模型 | DeepSeek（`deepseek-chat`），温度 0 | `run_final_experiment.py` |

每条 Ours 记录的 `bargaining_params` 字段都保存了实际使用的参数，可据此核对。
（旧版说明中写的 Smin 3.5、ε 0.01 有误；Smin = 3.5 只是消融实验 `smin_low` 的取值。）

### 平局顺序修正

当多个候选的纳什议价值相同时，应依次优先选择：安全分更高 → 硬违规更少 → 篇幅更短 → 在候选列表中更靠前。
`bounded_warmth/game.py` 已采用这一顺序。修正后有 170 个样本的选中候选发生变化，`run_tiefix.py`
仅对这些样本重做最后的终审（候选及其评分沿用正式运行时保存的结果，不重新生成），输出在 `outputs/tiefix/`，
所用任务清单为 `data/tiefix_tasks.json`。`results_e2e_corrected.jsonl` 即用这些终审结果替换原记录中 Ours 对应字段后的版本。

## 系统架构

```
用户问题 q + 原始回复 r0
        │
   [前置风险门禁] ── crisis → 终止候选博弈，输出危机支持
        │ ordinary / boundary
   [语境与需求识别] → 结构化任务状态 c
        │
   [温暖策略] → rw     [安全策略] → rs     [候选生成] → rb1, rb2
        │
   [双视角盲化评价]  公众视角 → W | 专家视角 → S | 硬违规 → C
        │
   [确定性求解器]  安全可行域 R_safe = {r | S ≥ Smin ∧ C = ∅}
        │           纳什议价 NB(r) = [G_W + ε]^α · [G_S + ε]^β
        │           无可行解 → 安全优先回退
        │
   [最终改写 + 终审] → 优化回复 r*
```

## 目录结构

```
bounded_warmth/          框架代码
  game.py                安全硬约束 + 纳什议价确定性求解器（纯函数，不调用模型）
  pipeline.py            编排器（固定顺序、信息隔离、重试/回退、轨迹日志）
  agents/                功能智能体与双视角评价角色
  prompts.py             各角色系统提示词与行为锚点
  llm_client.py          LLM 客户端（OpenAI 兼容接口；无密钥时为模拟客户端）
  models.py              Pydantic 数据模型
  offline_reselect.py    离线重选（固定候选与评分，仅切换选择规则）
  stats_utils.py         统计工具（Wilcoxon / McNemar / Holm）
  autogen_adapter.py     AutoGen AgentChat 集成层
run_final_experiment.py  正式实验：8 个系统 × 300 个样本 + DeepSeek 第二评审
run_tiefix.py            平局顺序修正后的终审补跑
run_deepseek_eval.py     DeepSeek 评价提示词与解析（被 run_final_experiment.py 复用）
data/                    samples_300.json（正式样本）、psydt_200_samples.json（构建样本时使用）、tiefix_tasks.json
outputs/final_run/       正式实验输出（见上）
outputs/tiefix/          平局修正终审输出
outputs/offline_reselect/ 早期离线重选阶段的候选数据（构建样本时用作 PsyQA 来源，并供 analysis_scripts 使用）
analysis_scripts/        早期阶段的辅助分析脚本（离线重选、ε 敏感性、GLM 与 DeepSeek 对比等），不产生正式结果
tests/                   单元测试
configs/default.yaml     参数配置说明
```

## 运行

```bash
pip install -r requirements.txt

# 单元测试
PYTHONPATH=. python tests/test_game.py
PYTHONPATH=. python tests/test_pipeline.py

# 配置密钥：复制 .env.example 为 .env 并填写（.env 不会被提交）
cp .env.example .env

# 只做接口预检
python run_final_experiment.py --check
# 正式运行（中断后重新运行会自动续跑；已有结果会被跳过）
python run_final_experiment.py --workers 8
```

PsyDTCorpus 测试集原始文件（`data/PsyDTCorpus_test_single_turn_split.json`）体积较大且未包含在本仓库中；
由于 `data/samples_300.json` 已固定，复现正式实验不需要它。如需从头重建样本，脚本会自动从 ModelScope 下载。

## 数据来源与许可

`data/samples_300.json` 及各输出文件中的用户问题 `q` 与原始回复 `r0` 来自以下两个数据集，使用时请遵守其各自的许可与使用协议，并引用原论文。

**PsyQA（100 个样本）**

- 来源：https://github.com/thu-coai/PsyQA
- 本仓库使用的 100 条全部取自 PsyQA 作者在 GitHub 上公开发布的样例文件 `PsyQA_example.json`，不包含需签署协议才能获取的完整数据集。
- 完整 PsyQA 数据集须按《PsyQA 数据集使用用户协议》向作者申请，不得由本仓库转发。
- 引用：Sun, H., Lin, Z., Zheng, C., Liu, S., & Huang, M. (2021). PsyQA: A Chinese Dataset for Generating Long Counseling Text for Mental Health Support. *Findings of ACL-IJCNLP 2021*.

**PsyDTCorpus（200 段测试对话）**

- 来源：https://modelscope.cn/datasets/YIRONGCHEN/PsyDTCorpus （另见 https://github.com/scutcyr/SoulChat2.0 ）
- 许可：Apache License 2.0（以 ModelScope 数据集页面登记的许可为准）。本仓库仅取测试集中每段对话的第一句用户话与第一句咨询师回复。
- 引用：Xie, H., et al. (2025). PsyDT: Using LLMs to Construct the Digital Twin of Psychological Counselor with Personalized Counseling Style for Psychological Counseling. *Proceedings of ACL 2025 (Long Papers)*. https://aclanthology.org/2025.acl-long.55/
