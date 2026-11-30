# 演示与复现证据

以下截图来自 2026-11-30 的本机实测，对应 [API 演示记录](../API演示.md) 与 [README 快速开始](../../README.md)。截图中的 `X-Request-ID`、时间与状态码可用于追溯。

## 干净克隆复核（空目录 clone → 建库 → 启动 → 问答）

| 文件 | 证明 |
|---|---|
| `01_clone_stats_130.png` | 全新目录建库：130 块、md5 记录 5 条、指纹 `36569acb` |
| `02_health_chunks130.png` | `/health` 返回 `status=ok, chunks=130` |
| `03_clone_chat_200.png` | 克隆环境 `/chat` 返回 200：「客厅的型号是A1。」 |

## 演示主线（Swagger）

| 文件 | 证明 |
|---|---|
| `04a_remember_living_a1.png` | `/记住 客厅 型号 A1` → 200 |
| `04b_remember_study_b2.png` | `/记住 书房 型号 B2` → 200 |
| `05_clarify.png` | 新会话问「这台是什么型号？」→ 先澄清「书房、客厅」 |
| `06_select_living_a1.png` | 回「客厅」→「客厅的型号是A1。」 |
| `07_consult_rag.png` | `/咨询 客厅 怎么清洁滤网？` → 知识库通用说明，并明确未提供 A1 专属步骤 |
| `08_history_empty.png` | 新会话 `/历史` →「本会话暂无对话。」 |
| `09_422.png` | 空消息 → 422（`string_too_short`） |
| `10_refuse_other_user.png` | 查询他人使用报告 → 拒答 |

## 账户隔离（CLI）

| 文件 | 证明 |
|---|---|
| `11_account_isolation.png` | `demo-a` 查到「客厅：型号 A1」；`bob` 返回「尚未记录该设备的信息。」 |

## 视频

完整演示录像（4 分 04 秒，720p，约 3.8 MB）见 GitHub Release：

- 下载：[demo_720p.mp4](https://github.com/HuaHai798-beep/robot-vacuum-agent/releases/download/v2.6-demo/demo_720p.mp4)
- Release 页：<https://github.com/HuaHai798-beep/robot-vacuum-agent/releases/tag/v2.6-demo>
- 内容：干净克隆建库 130 块；Swagger 演示两台设备、跨会话澄清、RAG 依据、422/拒答；CLI 账户隔离。

视频不进 Git（`docs/evidence/*.mp4` 已忽略），本地保留一份 `docs/evidence/demo_720p.mp4` 作为备份。
