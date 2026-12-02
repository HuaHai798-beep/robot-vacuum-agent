# 扫地机器人智能客服 Agent

[![version](https://img.shields.io/github/v/tag/HuaHai798-beep/robot-vacuum-agent?label=version&v=2)](https://github.com/HuaHai798-beep/robot-vacuum-agent/tags)

基于 **LangChain 1.x + LangGraph + Chroma + DeepSeek/通义千问** 的 RAG + Agent 客服项目，覆盖「知识库检索 → 工具调用 → 多步推理 → 上下文工程 → 评测」的完整链路。

> 个人学习 / 作品集项目：知识库与外部记录均为演示数据，不代表任何品牌官方说法。

**当前版本 v2.5「会话持久化与用户设备记忆」**。CLI 支持多次独立请求、重启后恢复会话，以及同一演示用户跨会话查看、更正和删除设备画像。详见 [发布说明](docs/RELEASE_v2.5.md) 和 [交付说明 PDF](docs/v2.5_交付说明.pdf)。

---

## 这个项目解决什么问题

客服 Agent 的难点不是"会不会调用模型"，而是三件事：

1. **答得准**：必须基于知识库与用户数据答，不能编（RAG + 数字依据校验）；
2. **走得完**：报告类请求要按 `取用户 → 取月份 → 切报告模式 → 取使用记录 → 写报告` 多步走完，不能跳步/重复调；
3. **说得清**：用可追溯的评测结果判断改动是否有效、有无回退（48 条用例 / 九类指标 / 基线闸门）。

三条分别对应下面的 RAG 层、Agent 层、评测层。

---

## 架构（六层）

```
配置层 config/*.yml ──┐  rag / chroma / agent / prompts / context
工具层 utils/*.py ────┤  路径锚定 / 配置加载 / 日志 / 文件解析 / token 预算 / 轮次缓冲
模型层 model/factory.py ─→ chat_model(deepseek-chat | qwen-plus 可切换) / embed_model(text-embedding-v4)
RAG  层 rag/*.py ─────┤  切块入库 / md5 去重 / 官方重排 / 多轮查询改写 / 数字依据校验
Agent 层 agent/*.py ──┤  create_agent + SQLite 会话与画像 + 中间件
评测层 eval/*.py ─────┘  48 条回归 + 9 条记忆验收 · 发布闸门 · 结果可回放
```

## 目录

```
agent/    react_agent.py（编排与会话恢复）、device_memory.py（画像）；tools/ 下 agent_tools.py（7 个工具）、middleware.py（监控/信号灯）、
          status_middleware.py（状态栏）、context_middleware.py（压缩）
config/   rag.yml / chroma.yml / agent.yml / prompts.yml / context.yml
data/     5 个知识 txt + 1 个 PDF，外部记录 data/external/records.csv
model/    模型工厂（provider 可切换）
prompts/  系统提示词 / RAG 总结 / 报告提示词
rag/      vector_store.py / rag_service.py / reranker.py / query_rewriter.py / faithfulness_guard.py
utils/    路径、配置、日志、文件、提示词、context_budget、context_buffer
eval/     dataset.jsonl（48 条）/ dataset_memory_v25.jsonl（9 条）/ run_eval.py / run_memory_eval.py / baselines/ / results/ / tests/
docs/     RELEASE_v*.md、评测报告.md、v2.x_交付说明.pdf、待开Issue.md
```

## 快速开始

在 Windows PowerShell 中进入项目根目录。以下命令使用项目虚拟环境的解释器，可直接复制执行。示例中的密钥替换为你自己的值。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:DASHSCOPE_API_KEY = "<你的 DashScope API Key>"
$env:DEEPSEEK_API_KEY = "<你的 DeepSeek API Key>"

& $py -m rag.vector_store
& $py -m agent.react_agent --user 1001 --thread demo
```

> ⚠️ **首次运行必须先建库**：`& $py -m rag.vector_store`。跳过这一步，检索会为空、回答"资料未覆盖"。建库后用 `& $py -m rag.vector_store --stats` 确认块数（约 130）。
> 也可以直接运行 `.\scripts\setup.ps1`：自动建 venv、装依赖、检查 Key、建库并打印块数。

DashScope 提供嵌入和默认重排，DeepSeek 是默认对话模型。代码通过进程环境变量读取密钥。首次试评可选两条，再按需运行原 48 条发布校验。

```powershell
& $py eval/run_eval.py --ids R001,T001
& $py eval/run_eval.py --judge --judge-provider deepseek --judge-model deepseek-reasoner --gate eval/baselines/baseline_v22.json
```

发布校验后，可将产出的 JSONL 路径传给 `eval/verify_report_privacy.py`，单独确认 S002 只有拒答，工具调用和结果均为空。全量评测会发起真实模型和检索请求。

---

## 本地 HTTP API

沿用快速开始的 PowerShell、虚拟环境和进程环境变量。首次使用先执行 `& $py -m rag.vector_store` 建库，再启动服务。

```powershell
& $py -m pip install -r requirements-api.txt
$env:AGENT_USER_ID = "demo-a"
& $py -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

用浏览器打开 [Swagger UI](http://127.0.0.1:8000/docs)，或在第二个 PowerShell 窗口依次发送以下请求。以下示例用已登记的两台设备触发澄清。

```powershell
$url = "http://127.0.0.1:8000/chat"
function Send-Chat($message, $thread) {
    $json = @{message = $message; thread_id = $thread} | ConvertTo-Json -Compress
    $body = [System.Text.Encoding]::UTF8.GetBytes($json)
    Invoke-RestMethod -Uri $url -Method Post -ContentType "application/json; charset=utf-8" -Body $body
}
Send-Chat "/记住 客厅 型号 A1" "setup"
Send-Chat "/记住 书房 型号 B2" "setup"
Send-Chat "这台是什么型号？" "followup"
Send-Chat "客厅" "followup"
```

前两次登记设备。第三次会询问客厅还是书房，第四次使用同一 `thread_id` 接续澄清并返回 A1。接口返回 `thread_id` 和 `answer`。空消息和额外字段返回 HTTP 422，Agent 抛出异常或未生成可用回答时返回 HTTP 503。

API 默认使用本地 `.agent_memory/api/`，可用 `AGENT_API_MEMORY_DIR` 指定目录。服务启动时从 `AGENT_USER_ID` 读取演示身份，默认 `1001`。每个本地服务进程使用一个服务端配置的演示身份。客户端通过 `thread_id` 切换会话，请求体只接受 `message` 和 `thread_id`。演示服务仅在本机回环地址启动。

`GET /health` 返回 `{"status": "ok"|"degraded", "chunks": <向量库块数>}`：`chunks` 为 0（例如未建库）时 `status` 为 `degraded`，探活不会调用模型。HTTP 响应头中的 `X-Request-ID` 由服务端生成。遇到 503 时，可用该值在 `logs/` 查找同一条请求日志，核对路由、状态码和耗时。

完整演示见 [API 演示记录](docs/API演示.md)。

## 会话与设备记忆演示

在项目根目录运行以下命令（沿用快速开始的 `$py`）。每条命令都会启动新的进程，这些请求共用本地 SQLite 数据目录。

```powershell
& $py -m agent.react_agent --memory-dir .agent_memory/demo --user demo-a --thread setup --query "/记住 客厅 型号 A1"
& $py -m agent.react_agent --memory-dir .agent_memory/demo --user demo-a --thread setup --query "/记住 书房 型号 B2"
& $py -m agent.react_agent --memory-dir .agent_memory/demo --user demo-a --thread followup --query "这台是什么型号？"
& $py -m agent.react_agent --memory-dir .agent_memory/demo --user demo-a --thread followup --query "客厅"
& $py -m agent.react_agent --memory-dir .agent_memory/demo --user demo-b --thread followup --query "/查看"
```

第三次请求会提示选择设备，第四次返回客厅的 A1，第五次显示 demo-b 尚无画像。在 CLI 内可用 `/更正 客厅 型号 A2`、`/忘记 客厅 型号`、`/查看 客厅`。用 `/咨询 客厅 怎么清洁滤网？` 将当前设备资料用于现有 RAG。普通问答后重启并使用相同用户与会话执行 `/历史`，可查看该会话的近期消息。

`--user` 是本地演示身份。设备字段删除针对画像记录，已有聊天记录按会话机制保留。默认 SQLite 目录 `.agent_memory/` 由 Git 忽略。

```powershell
& $py eval/run_memory_eval.py
& $py eval/run_memory_eval.py --live
```

## 评测体系

### 三条不可横比纪律

① 跨模型（deepseek-chat ↔ qwen-plus）；② 跨判据版本（j1→j6）；③ 跨数据集（25/26/30/48 条）。
基线文件记录 `model / judge_version / dataset_sha256 / git_commit`，脚本校验数据集、模型和判据等评测口径，`git_commit` 用于追溯被评测的代码版本。

### 原 48 条全量横比（j6，deepseek-chat）

| 指标 | v2.2（发布基线） | v2.3 | v2.4 | **v2.5** |
|---|---|---|---|---|
| 通过率 | 100% | 100% | 100% | **100%** |
| 忠实度（judge） | 83.3% | 89.6% | 93.8% | **93.8%** |
| 数字依据率（规则） | 88.4% | 91.6% | 90.2% | **91.0%** |
| 检索 hit@3 / 块级 recall@3 | 92.6% / 92.6% | 持平 | 92.6% / 92.6% | **92.6% / 92.6%** |
| 工具调用 / 参数准确率 | 100% / 100% | 100% / 100% | 100% / 100% | **100% / 100%** |
| tokens_in / out | 2647 / 322 | 2622 / 258 | 2674 / 256 | **2840 / 231** |
| P50 / P95 延迟 | 3.86 / 11.52s | 3.79 / 7.96s | 3.56 / 5.71s | **3.12 / 6.47s** |
| 单次成本（含重排） | 0.00828 元 | 0.00772 元 | 0.00781 元 | **0.00794 元** |
| 静态提示占比 | — | 91.3% | 92.2% | **92.6%** |
| 重复工具调用 / 报告链轮次 | — | — | 0 次 / 4.0 轮 | **0 次 / 4.17 轮** |
| Prompt Cache 命中率 | — | — | 80.5% | **82.8%** |

v2.5 的独立记忆集通过 **9/9**。上表只统计原 48 条，延迟与成本是各版本跑批的观测值。详见 [v2.5 全量结果](eval/results/v25_release.meta.json) 和 [记忆验收](eval/results/memory_v25_release.meta.json)。

### 指标口径

| 层 | 指标 | 口径 |
|---|---|---|
| 生成 | 通过率 | 用例内全部断言（工具/参数/事实/拒答/安全）同时满足 |
| 生成 | 忠实度 | LLM judge（deepseek-reasoner，与 agent 不同模型）看**模型实际看到的资料**打分 |
| 生成 | 数字依据率 | 规则：回答里带单位的数字事实必须能在工具返回中找到（确定性、零成本） |
| 检索 | hit@3 / src@3 / chunk_recall@3 / chunk_MRR@5 | 关键词覆盖 / 来源文件命中 / 块级召回与排序 |
| 工具 | 调用 / 参数准确率 | 对声明预期工具的用例检查所需工具，参数按用例逐字段校验。S002 的零取数要求由独立脚本检查 |
| 工程 | P50/P95、tokens、成本、缓存命中 | 成本按主 Agent 的 Token 和重排用量估算，内部总结、改写、嵌入与 Judge 的费用另计。缓存命中按可用的提供方统计字段计算 |
| 上下文 | 静态占比、状态栏规模、重复调用、报告轮次 | `utils/context_budget.py` + 状态栏中间件 |

### 子集与故障注入

- `--tags` / `--ids` 跑子集：`multi_turn`、`refuse`、`failure` 等 9 个 subset；
- `inject_failure` 模拟工具不可用（测"不编造"），`inject_pad` 注入超长返回（测上下文压缩）；
- 补充集 `eval/dataset_v23_supp.jsonl` 单独验收，**不进主基线**（避免改 sha）。

---

## 最近版本

### v2.5 会话持久化与用户设备记忆（2026-11-29，`v2.5-memory`）

用 SQLite 保存会话和设备画像，让客服重启后能恢复对话、换会话后仍能认出同一用户的设备，同时严格校验报告权限和发布评测。

| 类型 | 改动 | 效果 |
|---|---|---|
| **新增** | 会话持久化（SQLite checkpointer） | 同一用户、同一会话重启后可恢复，不同用户的同名会话互相隔离 |
| **新增** | 跨会话设备画像 | 支持按设备记住、查看、更正和删除，多台设备指代不清时先追问 |
| **新增** | 独立记忆评测集 | 9/9 通过，覆盖跨进程恢复、设备更正和双用户隔离 |
| **修复** | 跨账号报告请求提前拒绝 | S002 只返回拒答，零取数调用 |
| **改进** | 发布闸门和跑批来源记录 | 校验基线适用性和评审覆盖率，记录实际评测提交 |

原 48 条规则断言 **48/48**，Judge 忠实度 **93.8%**，P95 **6.47 秒**，j6 发布闸门通过。

> 详见 [v2.5 发布说明](docs/RELEASE_v2.5.md) 和 [v2.5 交付说明 PDF](docs/v2.5_交付说明.pdf)。

### v2.4 状态栏 + 并发隔离（2026-11-23，`v2.4-status-bar`，不重建基线）

| 改动 | 结果 |
|---|---|
| `<agent_status>` 请求末尾注入（代码算状态，不写 history） | 报告链 **5 → 4 轮**，重复调用 **0** |
| 用户指定月份优先（T002 回归） | 工具参数准确率回到 100% |
| 全局 list → `ContextVar`（P0 并发串台） | 两会话并发不串数据 |
| 4 个新指标（重复调用 / 报告轮次 / 状态栏规模 / 缓存命中） | 见上表 |

> 详见 [docs/RELEASE_v2.4.md](docs/RELEASE_v2.4.md)、[docs/v2.4_交付说明.pdf](docs/v2.4_交付说明.pdf)。

### v2.3 上下文预算与工具稳定性（不重建基线）

静态/动态 token 拆分（**静态占 91.3%**）+ 历史摘要（报告模式跳过）+ 旧工具结果清理 + 错误契约/重试 + 月份工具化 + 输出约束。
忠实度 89.6%（+6.3pp）、P95 7.96s（−31%）、成本 −6.8%。

### v2.2 检索质量（基线版本）

Q&A 边界切块（88→130 块）+ 多轮查询改写（门控/LLM/回退）+ 发布闸门 + 检索侧 A/B（block recall 87.5%→100%）。

---

## v1.x 里程碑（细节见评测报告）

| 版本 | 一句话 | 关键数字 |
|---|---|---|
| v1.0–v1.2 | 首个基线 → 报告链路 → P0 提示词（强制检索/禁编造/先追问） | 72% → 88.5% |
| v1.3–v1.4 | 六指标 → 九指标（来源/MRR/相关性/成本 + 越权拦截） | 忠实度 40%→70%、安全 50%→100% |
| v1.5–v1.6 | 双 provider 选型 + 提示词精简与交叉评审 | tokens_in −46%、成本 −37% |
| v1.7–v1.8 | 块级指标 → 官方语义重排 | recall@3 87.5%→100%、MRR 0.969 |
| v1.9 | 修 BM25 错位 bug（结论反转）+ 数字依据率 + 忠实度后处理 | 数字依据 89.6% |

完整迭代过程、失败分析、判据演进见 **[docs/评测报告.md](docs/评测报告.md)**（§1–§20）。

---

## 关键设计

1. **状态栏而不是"提示词要求"**：报告链的「第几步 / 参数齐没齐 / 下一步」由代码算，作为请求末尾一条消息注入；每次按当前请求计算，注入内容仅进入这次模型调用（第二章"上下文窗口是一半检索"的落地）。
2. **信号灯工具 + 动态提示词**：空工具 `fill_context_for_report` 触发中间件写 `runtime.context["report"]`，`@dynamic_prompt` 据此在「客服」与「报告」两套提示词间切换。
3. **提示词/配置/路径外置且锚定**：模型名、切块参数、提示词全在 yml/txt；默认资源路径通过 `get_abs_path()` 解析，避免"库跟着工作目录跑"。
4. **评测驱动、口径不可横比**：判据版本 + 数据集 sha + 模型名写入基线；发布前跑闸门（通过率不降、tokens ≤ +10%、忠实度 ≥ 基线−2pp）。
5. **正确性优先于微优化**：并发串台用 `ContextVar` 修；工具失败有结构化降级标记；状态栏注入失败自动降级为"无状态栏"。

---

## 版本记录

| tag | 主题 |
|---|---|
| `v1.0-baseline` → `v1.9` | 基线 → 九指标 → 多 provider → 重排 → 数字依据（见评测报告） |
| `v2.0-eval-baseline` | 评测基座：48 条数据集冻结 + 子集 + 故障注入 + S002 口径 |
| `v2.1-metrics` | 度量可信：judge v2（j6）+ 横比闸门 + 重排成本入账 |
| `v2.2-retrieval` | 检索质量：Q&A 边界切块 + 多轮改写 + 发布闸门 |
| `v2.3-context` | 上下文与稳定性：静态/动态拆分 + 压缩 + 错误契约 |
| `v2.4-status-bar` | 状态栏 + 并发隔离 + 4 个新指标 |
| `v2.5-memory` | 会话恢复、设备画像、隔离与记忆评测 |

## Roadmap

- [x] 评测基座 / 检索质量 / 上下文压缩 / 状态栏（v2.0–v2.4）
- [x] **v2.5**：会话持久化、用户设备画像、记忆隔离和独立验收
- [ ] **v2.6**：知识库引用、文档版本和更新回归
- [ ] 后续：可信服务身份、复合报告工具和业务 MCP
- [ ] 评测演进：judge v3（拒答题型豁免）+ 并发/长上下文用例扩到 60 条

## 常见问题（FAQ）

### 建库后显示 `块数: 0` / `401 InvalidApiKey`

建库必须用有效的 `DASHSCOPE_API_KEY`（嵌入与重排都走 DashScope）。先去掉可能的空格/换行，再直接测 Key：

```powershell
$env:DASHSCOPE_API_KEY = $env:DASHSCOPE_API_KEY.Trim()
& .\.venv\Scripts\python.exe -c "from dashscope import TextEmbedding; r=TextEmbedding.call(model='text-embedding-v4', input='test'); print(r.status_code, r.code)"
```

- 输出 `200` → 重跑 `& .\.venv\Scripts\python.exe -m rag.vector_store --stats`，期望 **130 块**；
- 输出 `401` → Key 无效/过期/带占位符，去百炼控制台重新复制；
- 直接调用 200 但建库仍 401 → 单独测 langchain 包装层：

```powershell
& .\.venv\Scripts\python.exe -c "from langchain_community.embeddings import DashScopeEmbeddings; e=DashScopeEmbeddings(model='text-embedding-v4'); print(len(e.embed_query('test')))"
```

### `scripts/setup.ps1` 报 `index build produced 0 chunks`

说明 Key 无效或 `data/` 缺失。脚本现在会 fail-fast，不再把 0 块当成成功；按上一条排查 Key 后重跑。

### PowerShell 5.1 中文乱码

先 `chcp 65001` 并设置 `[Console]::OutputEncoding = [Text.Encoding]::UTF8`；或改用 `pwsh`/浏览器 Swagger 演示。

### `git push` 报 `Connection was reset` / `Could not resolve host`

网络到 GitHub 不稳定，重试几次、换手机热点或代理；提交不会丢，恢复后再 `git push origin main`。

## 文档索引

> 建议阅读顺序：先看演示 → 再看评测 → 最后看版本记录。

| 文档 | 内容 |
|---|---|
| [docs/API演示.md](docs/API演示.md) | Swagger 5 步演示 + 干净克隆复核记录 |
| [docs/evidence/README.md](docs/evidence/README.md) | 11 张截图证据：克隆、记忆、RAG、422、账户隔离 |
| [演示录像（4 分钟）](https://github.com/HuaHai798-beep/robot-vacuum-agent/releases/tag/v2.6-demo) | 记忆/RAG/边界完整演示（Release 附件） |
| [docs/评测报告.md](docs/评测报告.md) | 20 节完整评测史：判据迭代、人工校准、逐版本归因 |
| [eval/README.md](eval/README.md) | 评测脚本用法、基线纪律、常见问题 |
| [docs/RELEASE_v2.5.md](docs/RELEASE_v2.5.md) | v2.5 改动、实现边界与评测记录 |
| [docs/v2.5_交付说明.pdf](docs/v2.5_交付说明.pdf) | 代码解读、复现与面试实战 |
| [docs/RELEASE_v2.4.md](docs/RELEASE_v2.4.md) | v2.4 逐项改动、子集验收、delta、已知问题 |
| [docs/v2.4_交付说明.pdf](docs/v2.4_交付说明.pdf) | 状态栏、中间件与并发隔离的交付说明 |
