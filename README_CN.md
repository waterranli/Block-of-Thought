# Block of Thought

Minecraft 自主 Agent，获得 2026 年 AI Agent for Minecraft 开发大赛 Model 赛道第三名。项目采用 LLM-First 决策、高层语义技能、空间记忆、结构化结果反馈和安全检查。

本仓库为赛后整理版本：基于 `5343874`，包含决赛入口工作树改动，并新增通用部署入口。尚未核实与正式决赛运行版本完全一致。

安装、测试及启动命令见 [README](README.md)，模型推理部署见 [部署说明](docs/deployment.md)。需要自行部署或获得授权访问 [mc-agent-api](https://github.com/Zyzzyva0381/mc-agent-api) 兼容服务。默认只读验证，显式确认后才执行游戏动作。

模型为 Qwen3.8-27B LoRA；单独发布 Adapter，仓库不包含完整权重、GGUF、Benchmark、原始数据及内部日志。模型链接将在授权和发布后补充。

自研代码采用 Apache-2.0，第三方材料保留原许可。团队贡献者名单公开前确认。单元测试不代表真实环境性能已经复现。
