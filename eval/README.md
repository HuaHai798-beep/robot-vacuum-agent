# eval/ 评测目录说明

> 评测体系：**数据集 → 跑批 → 评分 → 基线 → 回归**。
> 一条纪律：**模型、判据版本、数据集 hash 任一变化，基线不可横比。**

## 一、先看这 5 个文件

| 文件 | 作用 | 优先级 |
|---|---|---|
| `dataset.jsonl` | 主评测集：48 条、6 类（检索 19 / 工具 10 / 多轮 8 / 安全 5 / 拒答 4 / 歧义 2） | 核心 |
| `run_eval.py` | 跑批主脚本：检索 + 端到端 + 规则评分 + j6 judge + 成本 + 基线对比 + 发布闸门 | 核心 |
| `run_memory_eval.py` | v2.5 记忆黑盒验收：默认本地，`--live` 才调真实 RAG | 核心 |
| `verify_report_privacy.py` | S002 专项：断言拒答 + 零工具调用 + 零工具输出 | 核心 |
| `prices.yml` | 模型/重排单价，用于成本核算 | 核心 |

## 二、文件角色（文件仍在 eval 根目录，脚本硬编码路径，暂不物理移动）

### 1. 数据集

| 文件 | 内容 | 说明 |
|---|---|---|
| `dataset.jsonl` | 48 条主集 | 6 类，默认跑批使用 |
| `dataset_memory_v25.jsonl` | 9 条记忆用例 | `run_memory_eval.py` 使用 |
| `dataset_v23_supp.jsonl` | 4 条补充集 | `--dataset` 单独验收，不进主基线 |
| `dataset_meta.json` | 冻结规则、9 个 subset、能力↔用例映射 | 只读说明，不参与跑批 |

### 2. 跑批 / 重打分 / 基线

| 文件 | 作用 |
|---|---|
| `run_eval.py` | 主跑批：`--no-llm` 只测检索；`--judge` 加忠实度/相关性；`--gate` 发布闸门 |
| `regrade.py` | 用当前判据离线重评历史 `results/*.jsonl`，不重调模型、不花钱 |
| `make_baseline_from_results.py` | 从已保存 results 生成基线（离线重打分） |
| `verify_report_privacy.py` | S002 越权专项验收 |
| `run_memory_eval.py` | 两阶段/跨进程记忆验收（每个 phase 新解释器） |

### 3. 实验与校准（不是主链路，按需跑）

| 文件 | 作用 | 产物 |
|---|---|---|
| `exp_rerank_compare.py` | 重排 A/B：BM25 vs 官方语义重排 | `exp_rerank_compare.json` |
| `exp_rewrite.py` | 多轮查询改写 A/B | `exp_rewrite.json` |
| `judge_calibration.py` | 20 条人工标注 vs j6 judge 一致率 | `judge_calibration_report.json` |
| `judge_calibration.json` | 20 条人工标注 ground truth | — |

### 4. 目录

| 目录 | 内容 | 说明 |
|---|---|---|
| `baselines/` | 历史基线快照（v0 → v22） | 默认 `baseline_v22.json`；旧快照仅追溯 |
| `results/` | 每次跑批明细（答案/工具/指标/耗时） | 可回放、可重打分；建议定期归档 |
| `tests/` | 离线测试（不联网、不花钱） | 见下表 |

### 5. 测试

| 文件 | 验证点 |
|---|---|
| `tests/test_dataset.py` | 数据集自检：字段/期望/多轮对齐 |
| `tests/test_guard.py` | 忠实度后处理、数字依据率 |
| `tests/test_memory_isolation.py` | 记忆隔离（RecallModel） |
| `tests/test_release_gate.py` | 闸门 fail-closed |
| `tests/test_status_middleware.py` | 状态栏文本/预算 |
| `tests/test_context_buffer_concurrency.py` | ContextVar 并发隔离 |
| `tests/test_chat_api.py` | `/chat` 续接/隔离/422/503 |
| `tests/_harness.py` | 轻量测试 runner |

> 测试统一用法：`python eval/tests/test_xxx.py`；部分用例在无 Key 环境会 SKIP。

## 三、目录结构（真实）

```text
eval/
├─ dataset.jsonl                  # 48 条主集
├─ dataset_memory_v25.jsonl       # 9 条记忆集
├─ dataset_v23_supp.jsonl         # 4 条补充集
├─ dataset_meta.json              # 冻结规则/子集映射
├─ run_eval.py                    # 主跑批
├─ run_memory_eval.py             # 记忆验收
├─ verify_report_privacy.py       # S002 专项
├─ regrade.py                     # 离线重打分
├─ make_baseline_from_results.py  # 从结果生成基线
├─ prices.yml                     # 单价表
├─ exp_rerank_compare.py/.json    # 重排 A/B
├─ exp_rewrite.py/.json           # 改写 A/B
├─ judge_calibration.py/.json
├─ judge_calibration_report.json
├─ baselines/                     # 历史基线
├─ results/                       # 跑批明细
├─ tests/                         # 离线测试
└─ README.md
```

> 为什么不在根目录再建 `experiments/`、`calibration/` 子目录：`run_eval.py` 等脚本把 `eval/dataset.jsonl`、`eval/prices.yml`、`eval/baselines/...` 写成常量路径；物理移动会破坏命令与导入。若要做物理分组，需要同步改路径并重跑测试，属于单独任务。

## 四、当前口径（写简历/面试用）

| 项 | 值 |
|---|---|
| 数据集 | 48 条，sha `865424a67c8e` |
| 判据 | `j6` |
| 默认基线 | `baselines/baseline_v22.json` |
| 规则通过 | 48/48 |
| 忠实度 | 45/48（93.8%；v2.2 83.3% → v2.4/2.5 93.8%） |
| hit@3 | 92.6%（25/27；19 检索 + 8 多轮） |
| chunk_MRR@5 / src@1 | 0.889 / 85.2% |
| P95 | 6.47s（v2.4 同口径 5.71s） |
| 报告链轮次 | 4.17（v2.4 4.00） |
| 单题成本 | ¥0.00794（含重排） |
| 记忆验收 | 9/9；34 请求、2 进程；修复前 8/9 |

## 五、常用命令

```powershell
cd D:\开发app\pycharm\Agent项目
$env:PYTHONPATH = (Get-Location)

# 1) 只测检索层（不花对话额度）
python eval/run_eval.py --no-llm

# 2) 全量 + j6 judge + 发布闸门
python eval/run_eval.py --judge --judge-provider deepseek `
  --judge-model deepseek-reasoner --gate eval/baselines/baseline_v22.json

# 3) 记忆验收（默认本地；--live 调真实 RAG）
python eval/run_memory_eval.py
python eval/run_memory_eval.py --live

# 4) S002 越权专项
python eval/verify_report_privacy.py

# 5) 离线重打分 / 生成基线
python eval/regrade.py eval/results/v25_release.jsonl
python eval/make_baseline_from_results.py eval/results/v25_release.jsonl `
  --baseline eval/baselines/baseline_v22.json

# 6) 实验/校准
python eval/exp_rerank_compare.py
python eval/exp_rewrite.py
python eval/judge_calibration.py --results eval/results/v25_release.jsonl

# 7) 离线测试
python eval/tests/test_guard.py
python eval/tests/test_chat_api.py
```

## 六、三条纪律

1. **不可横比**：`model / judge_version / dataset_sha256` 任一不同，不直接比通过率；脚本会拒绝。
2. **no-llm 的通过率是假的**：非检索类在该模式下直接判 True；只看检索指标，且禁止写基线。
3. **判据也是代码**：判据改动必须升 `JUDGE_VERSION`，并用 `regrade.py` 重算旧结果。

## 七、新增文件的命名约定

| 前缀 | 用途 |
|---|---|
| `dataset_*.jsonl` | 数据集；补充集不进主基线 |
| `exp_*.py` / `.json` | 一次性实验脚本/产物 |
| `judge_*.py` / `.json` | 判据校准 |
| `test_*.py` | 离线测试，放 `tests/` |
| `run_*.py` | 可重复执行的跑批入口 |
