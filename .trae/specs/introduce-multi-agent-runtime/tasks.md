# Tasks
- [x] Task 1: 定义多代理运行时的数据模型与配置入口
  - [x] SubTask 1.1: 为 Task、WorkerResult、任务事件、预算与角色权限定义统一 schema
  - [x] SubTask 1.2: 在配置层增加多代理开关、最大并发数、预算和隔离策略配置
  - [x] SubTask 1.3: 为新 schema 和配置解析补充单元测试

- [x] Task 2: 从现有单 Agent loop 中抽离 Coordinator 与 Worker Runtime
  - [x] SubTask 2.1: 将 `BaseAgent` 中的主循环调度逻辑与单步执行逻辑拆分
  - [x] SubTask 2.2: 保留当前单 agent 默认执行路径，确保 CLI 兼容
  - [x] SubTask 2.3: 为串行模式下的 Coordinator -> Worker 闭环补充回归测试

- [x] Task 3: 实现 Task Board、状态机与原子认领协议
  - [x] SubTask 3.1: 新增任务状态流转、依赖检查和可运行任务筛选
  - [x] SubTask 3.2: 实现原子认领接口，避免多个 Worker 重复执行同一任务
  - [x] SubTask 3.3: 为状态迁移、阻塞任务和抢占冲突编写测试

- [x] Task 4: 实现 Worker 独立上下文、结构化回传与消息总线
  - [x] SubTask 4.1: 为 Worker 构建独立上下文和按角色最小授权工具集
  - [x] SubTask 4.2: 实现 `summary/evidence/diff/risks_or_notes` 结构化回传协议
  - [x] SubTask 4.3: 实现澄清、取消、心跳等基础消息类型并补充测试

- [x] Task 5: 引入隔离工作区与 merge gate
  - [x] SubTask 5.1: 优先支持 `git worktree/branch` 的 Worker 隔离工作区
  - [x] SubTask 5.2: 在不支持 Git worktree 时退化为目录沙箱 + patch 交付
  - [x] SubTask 5.3: 为代码任务接入测试、lint、类型检查等验证门禁，并把报告挂回任务工件

- [x] Task 6: 增加受控并行、预算降级与可观测性
  - [x] SubTask 6.1: 支持 `max_parallel_workers` 并限制非并发安全任务串行执行
  - [x] SubTask 6.2: 为 Worker 增加 token、工具调用数、耗时和触达文件数预算
  - [x] SubTask 6.3: 在轨迹记录和 CLI 中展示 `trace_id`、`task_id`、`worker_id`、状态迁移和降级原因
  - [x] SubTask 6.4: 为并行执行、预算失败和降级流程补充测试

- [x] Task 7: 修复多代理配置验证测试的依赖兼容问题
  - [x] SubTask 7.1: 修复 `tests/utils/test_config.py` 收集失败；失败原因是 `trae_agent/utils/llm_clients/anthropic_client.py` 导入的 `anthropic.types.tool_union_param.TextEditor20250429` 在当前安装版本中不存在
  - [x] SubTask 7.2: 调整依赖版本约束或添加兼容导入逻辑，恢复 `PYTHONPATH=/workspace python -m pytest tests/utils/test_config.py -q`

# Task Dependencies
- Task 2 depends on Task 1
- Task 3 depends on Task 1
- Task 4 depends on Task 2 and Task 3
- Task 5 depends on Task 4
- Task 6 depends on Task 3, Task 4 and Task 5
- Task 7 depends on Task 1
