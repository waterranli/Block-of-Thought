# Block of Thought

[![Model 赛道第三名 (2026)](https://img.shields.io/badge/AI%20Agent%20for%20Minecraft%202026-Model%20%E8%B5%9B%E9%81%93%E7%AC%AC%E4%B8%89%E5%90%8D-gold)](#)
[![Hugging Face LoRA](https://img.shields.io/badge/Hugging%20Face-Block--of--Thought--27B--LoRA-yellow)](https://huggingface.co/waterma/Block-of-Thought-27B-LoRA)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[English](README.md) | **中文文档**

**Block of Thought** 是一个面向 **Minecraft Java Edition** 的自主大模型 Agent 系统，结合了 **LLM-First 自主决策**、**8 个高层语义技能**、**三维空间与长期记忆**、**闭环安全与结果校验**，以及基于 **Qwen3.8-27B 两阶段蒸馏微调的 LoRA 模型**（本地 `Q8_0` + MTP-3 加速推理）。

> 🏆 **2026 年 AI Agent for Minecraft 开发大赛 · Model 赛道第三名**

---

## 核心特性

- **LLM-First 决策，无硬编码通关脚本**：资源推进、下矿深度、工具合成、战斗与避险均由语言模型以严格结构化 JSON（`thought` / `plan` / `memory` / `skill` / `args`）自主规划输出。
- **8 个高层语义技能**：将高层规划与底层方块物理/寻路解耦，提供 `gather_block`、`craft_chain`、`smelt_item`、`mine_down`、`explore_move`、`combat_engage`、`interact_world`、`scan_surroundings` 八类技能原语。
- **闭环结果校验与多层防死循环**：所有技能均返回经游戏状态核实的结构化结果（实际获得物品、位移、错误码），不假设动作必然成功；策略层内置自适应温度采样与多级循环检测（同参复读、同类动作坐标漂移、零收益往返循环）。
- **紧凑空间感知与工作记忆**：将局部 3D 方块几何、地形风险、背包、成就与持久化地标记忆压缩进固定上下文预算，充分适配本地 `llama.cpp` 前缀 KV 缓存（`--cache-prompt`）。
- **两阶段蒸馏的 27B LoRA 模型**：基于 `Qwen3.8-27B` 在注意力层、GDN 层与 MLP 层全量 12 类线性投影上进行 LoRA（`r=32, alpha=64`）微调，可在单张 48 GB 显存 GPU 上以 `Q8_0` GGUF + MTP-3 高速运行。

---

## 系统架构

```mermaid
flowchart LR
  A["Minecraft Java 服务器<br/>(mc-agent-api)"] --> B["紧凑观测与<br/>三维空间记忆"]
  B --> C["LLM-First 决策策略<br/>(Qwen3.8-27B LoRA)"]
  C --> D["8 个高层<br/>语义技能"]
  D --> E["反射安全与<br/>结果闭环校验"]
  E --> A
```

*说明：`harness/agent_v4` 保留了历史目录名，内部包含演进后的 V5/V6 完整实现。*

---

## 模型开源

配套 LoRA 权重已同步发布至 Hugging Face：

- **Hugging Face 模型库**：[`waterma/Block-of-Thought-27B-LoRA`](https://huggingface.co/waterma/Block-of-Thought-27B-LoRA)
- **基座模型**：`Qwen/Qwen3.8-27B`（版本 `37561816e66b5b9153b1b64c10968c18c1e6f4a0`）
- **LoRA 配置**：`r=32`、`alpha=64`、`dropout=0.05`，覆盖 12 类投影层（`q/k/v/o_proj`、`in_proj_qkv/z/a/b`、`out_proj`、`gate/up/down_proj`）
- **两阶段蒸馏训练**：第一阶段基于多局教师轨迹进行 QLoRA SFT（`1,500` micro-steps），第二阶段在高纯度精选轨迹上退火微调（`1,000` micro-steps，1.0 epoch）
- **本地部署方式**：合并导出为 `Q8_0` GGUF 后，通过 `llama-server` 开启 `--cache-prompt` 与 `--spec-type draft-mtp --spec-draft-n-max 3` 提供服务

本代码仓库不包含模型权重、原始训练数据及内部实验日志。合并导出与本地推理启动细节见 [docs/deployment.md](docs/deployment.md)。

---

## 快速开始（Linux / macOS）

### 环境要求
- Python 3.11+
- 兼容 [mc-agent-api](https://github.com/Zyzzyva0381/mc-agent-api) 的 Minecraft HTTP 服务与合法授权的机器人账号
- 本地 `llama.cpp` 推理服务（详见 [docs/deployment.md](docs/deployment.md)）

### 1. 安装依赖并运行离线单元测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/harness"
python -m unittest discover -s harness/agent_v4 -t harness -p 'test_*.py'
python -m agent_v4.run --help
```

### 2. 只读身份核验（默认不执行游戏动作）

将 API Token 存入仅本人可读的文件（`chmod 600`），设置 `MC_API_URL`、`MC_TOKEN_FILE`、`MC_SERVER` 与 `MC_USERNAME`：

```bash
python -m agent_v4.run \
  --api-url "$MC_API_URL" \
  --token-file "$MC_TOKEN_FILE" \
  --expect-server "$MC_SERVER" \
  --expect-username "$MC_USERNAME"
```

### 3. 启动实时运行

确保本地 `llama-server` 已在 `127.0.0.1:18792` 就绪后，显式传入 `--confirm-live-actions` 并设置时间上限：

```bash
python -m agent_v4.run \
  --api-url "$MC_API_URL" \
  --token-file "$MC_TOKEN_FILE" \
  --expect-server "$MC_SERVER" \
  --expect-username "$MC_USERNAME" \
  --confirm-live-actions \
  --provider local-qwen27b \
  --max-seconds 600
```

> **安全说明**：所有运行均受墙钟时间、决策步数与 API 调用预算严格限制，程序不会主动登出机器人会话。运行轨迹可能包含服务器或账号信息，对外分享前请先脱敏检查。

---

## 说明与边界

- 本仓库为赛后整理发布的开源版本，提供了通用启动入口 `agent_v4.run`，并移除了私有实验调度脚本与内部凭据。
- 模型与 Harness 围绕同一套 V5/V6 提示词与 8 技能协议协同设计，并非通用聊天模型。
- 离线单元测试基于 Mock 环境验证代码逻辑，不代表真实服务器表现。

---

## 开源协议与致谢

- **协议**：自研代码采用 [Apache-2.0 协议](LICENSE)；第三方依赖保留各自原有许可，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **上游接口**：基于 [mc-agent-api](https://github.com/Zyzzyva0381/mc-agent-api) 构建。
- 本项目为团队协作成果，非 Minecraft 官方产品。
