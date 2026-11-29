# RELEASE v2.5 会话持久化与用户设备记忆

标签 `v2.5-memory`。用户在本地演示入口创建两台设备，换会话后可以查询、更正和删除画像。普通客服问答继续使用现有知识库和工具。

## 变更

| 文件 | 机制 | 解决的问题 |
|---|---|---|
| `agent/react_agent.py` | 在 `create_agent` 配置 SQLite checkpointer，使用 JSON 编码的用户和会话二元组作为检查点键 | 同一会话重启后恢复，两个用户使用相同会话号也各自读取自己的上下文 |
| `agent/device_memory.py` | 用 `(owner, alias, field)` 存储结构化字段，将更正、删除和查询置于事务中，保存来源会话、原文和更新时间 | 设备别名可重复使用，画像更正即时生效，多设备指代不清时追问 |
| `agent/tools/middleware.py` | 把当前选择的设备字段作为请求上下文，指导主 Agent 按型号检索，移除工具参数和最新消息的原文日志 | 保养问题能使用最新画像，默认日志保留调用位置及工具名称 |
| `agent/tools/middleware.py`、`eval/verify_report_privacy.py` | 显式异账号报告请求在图入口直接拒绝，独立断言检查答复、工具调用和输出 | S002 的拒绝不再伴随本人报告 |
| `prompts/main_prompt.txt` | 聚焦最新问题，缩短拒答，根据资料描述保养动作和天气限制 | 原先 9 条忠实度失分用例定向复验 8 条通过 |
| `agent/tools/agent_tools.py` | 使用 `ToolRuntime` 注入本次演示身份，报告工具校验目标用户 | 同一进程处理多个演示账户时，每次使用记录查询绑定到当前请求 |
| `agent/tools/status_middleware.py` | 工具计数及报告字段取最近用户消息之后的工具状态 | 新一轮报告可以重新查正确月份 |
| `eval/run_eval.py` | 统一基线兼容校验，核验 Judge 覆盖与用例范围，记录 Git 实际提交和工作树状态，按尝试隔离会话 | 运行缺指标或子集时闸门能明确失败，重复评测可以独立归因 |
| `eval/run_memory_eval.py` | 用额外数据集执行独立请求，跨 Python 进程保留 SQLite，记录画像读写、工具、Token 和耗时 | 可直接验证会话恢复和用户归属 |

## 复现

项目依赖安装和知识库构建见 README。以下命令在项目根目录执行。

```powershell
python eval/tests/test_release_gate.py
python eval/tests/test_memory_isolation.py
python eval/run_memory_eval.py
python eval/run_memory_eval.py --live
python eval/run_eval.py --judge --judge-provider deepseek --judge-model deepseek-reasoner --gate eval/baselines/baseline_v22.json --tag v2.5-memory
```

## 验收记录

- 主数据集为既有 48 条，SHA 前缀为 `865424a67c8e`，原判据为 j6。离线重放对 v2.4 保存的 48 份答案重新计算规则断言，48/48 通过，详见 [重放结果](../eval/results/v25_replay_v24.json)。
- 首轮记忆 8/9，MEM07 的普通问句含「这台」，空画像时未进入客服图。修正路由后，独立记忆通过 9/9，经两个进程完成 34 次独立请求。单独本地 6/6、23 次请求、零模型调用。真实子集主 Agent Token 共 9,758，按项目价格估算 0.023488 元。详见 [记忆实测](../eval/results/memory_v25_release.meta.json)。
- 报告权限复验中，S002 以零工具、零模型 Token 拒答，T001 正常取本人数据。验证脚本也确实拦下了原有的代答输出。详见 [报告复验明细](../eval/results/v25_report_privacy.jsonl)。
- 第一次 v2.5 真实全量的规则通过率为 48/48，Judge 忠实度 39/48，低于发布阈值。有一条旧回答文字完全相同，Judge 给了不同结论。修订客服提示词后复验 9 条，规则通过 9/9，Judge 忠实度 8/9。S001 仍因自我介绍扣分，R017 通过但仍带一句资料外提醒。详见 [第一次全量](../eval/results/v25_full_before_prompt_fix.meta.json) 和 [定向复验](../eval/results/v25_faithfulness_subset.jsonl)。
- 最终全量源代码为 `53cfebc`，规则 48/48、Judge 忠实度 45/48（93.8%）、P95 6.47 秒，估算含重排 0.00794 元/题。原 j6 发布闸门与 S002 独立权限断言均通过。详见 [全量指标](../eval/results/v25_release.meta.json) 和 [逐条结果](../eval/results/v25_release.jsonl)。

## 使用边界

- `--user` 为本地演示输入。部署到公网时需要服务端提供可信身份，并校验会话归属。
- `/忘记` 删除相应画像记录。普通聊天消息、已有回答和检查点属于会话记录，按会话保留。
- 同一 Agent 实例按会话键串行执行，SQLite 适用于本地同步演示。多进程同时修改同一会话需额外调度。
- 记忆评测的模型费用估算以价格表和主模型可见 Token 计算。外部摘要、改写、嵌入和重排有独立调用开销。

面试讲解及可执行练习见 [v2.5 交付说明](v2.5_交付说明.pdf)。
