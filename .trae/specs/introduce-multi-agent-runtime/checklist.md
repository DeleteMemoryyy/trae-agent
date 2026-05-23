- [x] 已定义多代理运行时的核心 schema，包括 Task、WorkerResult、任务事件、预算和角色权限
- [x] 已为配置层增加多代理开关、并发上限、预算和隔离策略，且保持旧配置兼容
- [x] 已保留当前单 agent CLI 默认执行路径，并支持切换到 Coordinator + Worker 模式
- [x] 已实现 Task Board、依赖检查、状态机和原子认领，避免重复领任务
- [x] 已实现 Worker 独立上下文、最小授权工具集和结构化回传协议
- [x] 已支持至少一种隔离工作区方案，并能把 diff 或 patch 作为任务工件回传
- [x] 已在任务完成前接入 merge gate，并将验证报告挂回任务工件
- [x] 已支持受控并行与超预算降级，且非并发安全任务不会被并行派发
- [x] 已在轨迹或 CLI 中记录 `trace_id`、`task_id`、`worker_id` 和关键状态迁移
- [x] 已补充覆盖串行兼容、任务认领、结构化回传、验证门禁和预算降级的测试

## 验证记录
- 代码核对覆盖 `trae_agent/utils/multi_agent.py`、`trae_agent/agent/runtime.py`、`trae_agent/agent/trae_agent.py`、`trae_agent/utils/config.py`、`trae_agent/utils/trajectory_recorder.py` 与 `trae_agent/utils/cli/simple_console.py`。
- `PYTHONPATH=/workspace python -m pytest tests/utils/test_multi_agent.py tests/agent/test_trae_agent.py -q` 通过，覆盖 Task Board、原子认领、结构化回传、merge gate、受控并行、预算降级与轨迹记录。
- 已执行独立配置解析脚本，确认 `multi_agent.enabled`、`max_parallel_workers`、预算与隔离策略可正确解析。
- 已重新验证 `Task 7` 兼容性修复：`trae_agent/utils/llm_clients/anthropic_client.py` 通过兼容导入同时支持 `ToolTextEditor20250429Param` 与旧版 `TextEditor20250429`，恢复了当前环境下的 Anthropic 客户端导入。
- `PYTHONPATH=/workspace python -m pytest tests/utils/test_config.py -q` 通过，确认配置测试已不再因 `anthropic.types.tool_union_param.TextEditor20250429` 缺失而在收集阶段失败。
- 上述两组 pytest 命令均仅产生 `PytestConfigWarning: Unknown config option: asyncio_mode` 警告，不影响本次 Task 7 与 checklist 的通过结论，但仍建议后续统一校准 pytest 插件或配置项。
