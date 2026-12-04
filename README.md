# Bounded Warmth

English | [中文](README.zh-CN.md)

A safety-constrained multi-agent framework for everyday Chinese mental-health dialogue. It models **warmth** and **safety** explicitly as two potentially conflicting objectives: language models generate candidate responses and give structured evaluations, and a deterministic solver (safe feasible set + Nash bargaining) selects the final response.

> Generation is separated from selection. Language models propose candidates and evaluate them, but do not freely decide the final answer; candidate eligibility and bargaining values are computed by deterministic code.
> Safety is a hard constraint that warmth cannot offset. The Nash product compares candidates' joint gains over the baseline only within the safe feasible set.

## Authoritative files

| Content | File |
|---------|------|
| Main experiment script | `run_final_experiment.py` (on Windows, double-click `run_final_experiment.bat`) |
| Fixed samples (300) | `data/samples_300.json`: 100 PsyQA items + 200 distinct PsyDTCorpus test dialogues |
| Main experiment outputs | `outputs/final_run/` |
| **Results of the proposed framework (Ours)** | **`outputs/final_run/results_e2e_corrected.jsonl`** |
| Core solver | `bounded_warmth/game.py` (already includes the corrected tie-breaking order) |

Files in `outputs/final_run/`:

- `results_e2e_corrected.jsonl`: **use this file for analysis.** End-to-end records for 8 systems × 300 samples. For 170 Ours records, the candidate was re-selected under the corrected tie-breaking rule and the final review was redone (see *Tie-breaking correction* below).
- `results_e2e.jsonl`: the original run before the correction, kept for comparison only.
- `ds_candidates.jsonl`: independent scores from DeepSeek, acting as a second judge, for all candidates saved by Ours.
- `failed.jsonl`: runs that still failed after 5 attempts (errors, or a module falling back to template text or placeholder scores) and were excluded; each system therefore has 294–296 valid samples.
- `run_log.txt`: run log.

## Key parameters (values actually used in the main experiment)

| Parameter | Value | Location |
|-----------|-------|----------|
| Safety threshold Smin | **4.0** (raised to 4.3 on the boundary-risk route) | `BargainingParams` in `bounded_warmth/game.py`; `PipelineConfig` in `bounded_warmth/pipeline.py` |
| Nash-product smoothing term ε | **0.1** | same as above |
| Bargaining weights α / β | 1.0 / 1.0 | same as above |
| Balanced candidates | 2 (rb1, rb2); 5 candidates per sample in total: r0, rw, rs, rb1, rb2 | `PipelineConfig` |
| Score aggregation | W = 0.7·public + 0.3·expert; S = 0.3·public + 0.7·expert | `pipeline.py` |
| Generation & evaluation model | GLM-4-Flash, temperature 0 | `run_final_experiment.py` |
| Second-judge model | DeepSeek (`deepseek-chat`), temperature 0 | `run_final_experiment.py` |

Every Ours record stores the parameters actually used in its `bargaining_params` field.
(Earlier documentation stating Smin 3.5 and ε 0.01 was incorrect; Smin = 3.5 is only the value used in the `smin_low` ablation.)

### Tie-breaking correction

When several candidates have the same Nash bargaining value, the solver prefers, in order: higher safety score → fewer hard violations → shorter response → earlier position in the candidate list. `bounded_warmth/game.py` implements this order. After the correction, the selected candidate changed for 170 samples. `run_tiefix.py` redoes only the final review for these samples (candidates and their scores are taken from the main run and are not regenerated); its outputs are in `outputs/tiefix/` and its task list is `data/tiefix_tasks.json`. `results_e2e_corrected.jsonl` is the original file with the corresponding Ours fields replaced by these final-review results.

## Architecture

```
User query q + original response r0
        │
   [Risk gate] ── crisis → stop candidate bargaining, return crisis support
        │ ordinary / boundary
   [Context & needs analysis] → structured task state c
        │
   [Warmth strategy] → rw    [Safety strategy] → rs    [Candidate generation] → rb1, rb2
        │
   [Blinded dual-perspective evaluation]  public view → W | expert view → S | hard violations → C
        │
   [Deterministic solver]  safe feasible set R_safe = {r | S ≥ Smin ∧ C = ∅}
        │                  Nash bargaining NB(r) = [G_W + ε]^α · [G_S + ε]^β
        │                  no feasible candidate → safety-first fallback
        │
   [Final rewrite + review] → optimized response r*
```

## Repository layout

```
bounded_warmth/           framework code
  game.py                 safety hard constraint + Nash bargaining solver (pure functions, no model calls)
  pipeline.py             orchestrator (fixed order, information isolation, retry/fallback, trajectory logs)
  agents/                 functional agents and dual-perspective evaluators
  prompts.py              role system prompts and behavioral anchors (in Chinese)
  llm_client.py           LLM clients (OpenAI-compatible API; mock client when no key is set)
  models.py               Pydantic data models
  offline_reselect.py     offline re-selection (fixed candidates and scores, only the selection rule changes)
  stats_utils.py          statistics utilities (Wilcoxon / McNemar / Holm)
  autogen_adapter.py      AutoGen AgentChat integration layer
run_final_experiment.py   main experiment: 8 systems × 300 samples + DeepSeek second judge
run_tiefix.py             final-review rerun after the tie-breaking correction
run_deepseek_eval.py      DeepSeek evaluation prompts and parsing (reused by run_final_experiment.py)
data/                     samples_300.json (fixed samples), psydt_200_samples.json (used when building samples), tiefix_tasks.json
outputs/final_run/        main experiment outputs (see above)
outputs/tiefix/           tie-breaking final-review outputs
outputs/offline_reselect/ candidate data from the earlier offline re-selection stage (PsyQA source when building samples; used by analysis_scripts)
analysis_scripts/         auxiliary analysis scripts from earlier stages (offline re-selection, ε sensitivity, GLM vs. DeepSeek, etc.); they do not produce the main results
tests/                    unit tests
configs/default.yaml      parameter configuration reference
```

Code comments, prompts, and log messages are in Chinese.

## Running

```bash
pip install -r requirements.txt

# Unit tests
PYTHONPATH=. python tests/test_game.py
PYTHONPATH=. python tests/test_pipeline.py

# API keys: copy .env.example to .env and fill it in (.env is git-ignored)
cp .env.example .env

# Connectivity check only
python run_final_experiment.py --check
# Full run (resumes automatically after interruption; completed runs are skipped)
python run_final_experiment.py --workers 8
```

The raw PsyDTCorpus test file (`data/PsyDTCorpus_test_single_turn_split.json`) is large and not included. Because `data/samples_300.json` is fixed, it is not needed to reproduce the main experiment; if you rebuild the samples from scratch, the script downloads it automatically from ModelScope.

## Data sources and licenses

The user queries `q` and original responses `r0` in `data/samples_300.json` and in the output files come from the two datasets below. Please follow each dataset's license or usage agreement and cite the original papers.

**PsyQA (100 samples)**

- Source: https://github.com/thu-coai/PsyQA
- All 100 items used here are taken from `PsyQA_example.json`, the sample file publicly released by the PsyQA authors on GitHub. This repository does not include the full dataset, which requires a signed agreement.
- The full PsyQA dataset must be requested from its authors under the *PsyQA Dataset User Agreement* and may not be redistributed through this repository.
- Citation: Sun, H., Lin, Z., Zheng, C., Liu, S., & Huang, M. (2021). PsyQA: A Chinese Dataset for Generating Long Counseling Text for Mental Health Support. *Findings of ACL-IJCNLP 2021*.

**PsyDTCorpus (200 test dialogues)**

- Source: https://modelscope.cn/datasets/YIRONGCHEN/PsyDTCorpus (see also https://github.com/scutcyr/SoulChat2.0)
- License: Apache License 2.0 (as registered on the ModelScope dataset page). Only the first user utterance and the first counselor response of each test dialogue are used.
- Citation: Xie, H., et al. (2025). PsyDT: Using LLMs to Construct the Digital Twin of Psychological Counselor with Personalized Counseling Style for Psychological Counseling. *Proceedings of ACL 2025 (Long Papers)*. https://aclanthology.org/2025.acl-long.55/
