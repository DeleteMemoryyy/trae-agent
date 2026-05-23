# 多代理运行时演进 Spec

## Why
当前项目采用单 Agent loop，`BaseAgent` 同时承担计划、执行、状态推进、工具回填和轨迹记录，长任务下容易出现上下文污染、吞吐不足和验证不稳定。需要在保留现有单 agent 可用性的前提下，增量演进为可调度、可隔离、可验证的多代理协作架构。

## What Changes
- 新增 `Coordinator + Worker` 的最小可行多代理运行时，并保留单 agent 执行路径
- 新增 Task Board，统一维护任务状态机、依赖关系、认领协议和交付物索引
- 新增 Worker 结构化回传协议，仅向 Lead/Coordinator 回传摘要、证据、diff 和验证结果
- 新增受控并行能力，包括最大并发数、原子认领、任务预算和超时降级
- 新增隔离工作区能力，优先支持 `git worktree/branch`，无法使用时退化为目录沙箱 + patch
- 新增 merge gate，将测试、lint、类型检查等验证挂接到任务完成前的统一门禁
- 扩展配置、轨迹记录和 CLI 展示，使其支持多代理角色、任务链路和并行执行可观测性

## Impact
- Affected specs: agent runtime, task orchestration, tool execution policy, configuration, trajectory recording, CLI observability, verification pipeline
- Affected code: `trae_agent/agent/base_agent.py`、`trae_agent/agent/trae_agent.py`、`trae_agent/agent/agent_basics.py`、`trae_agent/tools/base.py`、`trae_agent/tools/bash_tool.py`、`trae_agent/utils/config.py`、`trae_agent/utils/trajectory_recorder.py`、`trae_agent/utils/cli/cli_console.py`、相关测试目录

## ADDED Requirements
### Requirement: Coordinator 驱动的多代理编排
系统 SHALL 提供一个 Coordinator 运行时，负责把用户目标拆分为可执行任务、调度 Worker 执行、处理澄清消息并合成最终结果。

#### Scenario: 串行兼容模式
- **WHEN** 用户启用多代理运行时但将并发上限配置为 `1`
- **THEN** 系统仍通过 Coordinator 生成任务并串行调度单个 Worker
- **THEN** 最终结果与现有单 agent 执行链路保持兼容，便于灰度迁移

#### Scenario: 受控并行调度
- **WHEN** Task Board 中存在多个无依赖且可并行的任务
- **THEN** Coordinator 按 `max_parallel_workers` 上限并行派发 Worker
- **THEN** 对写入范围冲突或声明为非并发安全的任务保持串行

### Requirement: Task Board 作为共享事实源
系统 SHALL 维护统一的 Task Board，持久化任务元数据、依赖关系、负责人、状态机和交付物引用，并支持原子认领。

#### Scenario: Worker 原子认领任务
- **WHEN** 两个 Worker 同时尝试认领同一个 `todo` 任务
- **THEN** 只有一个 Worker 成功将任务状态推进为 `claimed`
- **THEN** 另一个 Worker 必须重新拉取 Task Board 并选择其他可执行任务

#### Scenario: 依赖未满足时阻塞执行
- **WHEN** 某任务的 `blocked_by` 中存在未完成任务
- **THEN** Task Board 将该任务视为不可运行
- **THEN** Coordinator 不会将其派发给 Worker

### Requirement: Worker 独立上下文与结构化回传
系统 SHALL 为每个 Worker 提供独立上下文窗口与最小授权工具集，并要求 Worker 仅以结构化结果包回传结论、证据、diff 和风险说明。

#### Scenario: Worker 完成实现任务
- **WHEN** Worker 完成代码修改并执行本任务要求的验证
- **THEN** Worker 回传至少包含 `task_id`、`worker_id`、`status`、`summary`、`evidence`、`diff` 和 `risks_or_notes`
- **THEN** Coordinator 只消费结构化字段，不回灌完整对话和长日志

#### Scenario: Worker 请求澄清
- **WHEN** Worker 缺少依赖信息、接口契约或环境前提而无法继续
- **THEN** Worker 通过消息总线发送结构化澄清请求
- **THEN** Coordinator 返回澄清答复并保留任务上下文边界

### Requirement: 隔离工作区与可回滚交付
系统 SHALL 为每个写入型 Worker 提供隔离工作区，并保留足够的交付物信息以支持合并、失败回滚和问题定位。

#### Scenario: 使用 git worktree 隔离
- **WHEN** 运行环境支持 Git worktree
- **THEN** 平台为 Worker 创建独立 `worktree/branch`
- **THEN** Worker 的所有文件修改、命令执行和验证都限定在该隔离工作区中

#### Scenario: 无 Git 时退化为 patch 交付
- **WHEN** 运行环境不可用 Git worktree 或仓库不允许新建 worktree
- **THEN** Worker 在独立目录沙箱中完成改动并生成 patch
- **THEN** Coordinator 使用 patch 作为后续 merge gate 的输入工件

### Requirement: Merge Gate 验证门禁
系统 SHALL 在任务从 `needs_review` 进入 `done` 前执行统一验证门禁，并把验证报告挂回任务工件。

#### Scenario: 代码任务通过门禁
- **WHEN** Worker 提交包含代码改动的交付物
- **THEN** merge gate 至少执行任务声明要求的测试、lint、类型检查中的一种有效验证
- **THEN** 只有在验证通过后任务才能进入 `done`

#### Scenario: 纯文档任务跳过代码验证
- **WHEN** 任务被显式标记为纯文档或不涉及可执行代码
- **THEN** merge gate 可以跳过代码验证
- **THEN** 系统必须记录跳过原因并将其附加到任务工件

### Requirement: 预算、超时与降级策略
系统 SHALL 为每个 Worker 设置可配置预算上限，并在超预算或工具失败时触发显式降级策略。

#### Scenario: 超预算失败快返
- **WHEN** Worker 超过 `max_tokens`、`max_tool_calls`、`max_wall_time` 或 `max_files_touched`
- **THEN** 平台终止该 Worker 的继续执行
- **THEN** Task Board 将任务更新为 `failed`，并保留已收集的部分结论与证据

#### Scenario: 降级为串行执行
- **WHEN** 系统检测到连续冲突、验证失败或并行预算过高
- **THEN** Coordinator 可以将后续调度降级为单 Worker 串行模式
- **THEN** 该降级决策会被记录到轨迹和任务事件中

### Requirement: 多代理可观测性
系统 SHALL 为一次用户请求提供贯穿 Coordinator 与 Worker 的统一追踪信息，并记录任务生命周期、工具调用和成本指标。

#### Scenario: 追踪多代理链路
- **WHEN** 一次请求触发多个 Worker 执行
- **THEN** 所有相关轨迹都共享同一个 `trace_id`
- **THEN** 每条任务事件都包含 `task_id`、`worker_id`、状态迁移和关键时间戳

#### Scenario: 输出截断与审计
- **WHEN** 工具输出超出平台设置的安全上限
- **THEN** 平台对输出进行截断并记录截断信息
- **THEN** Coordinator 和 Worker 不会因为超长日志而污染主上下文

## MODIFIED Requirements
### Requirement: 任务执行循环
系统 SHALL 将现有单 Agent 执行循环改造为“Coordinator 调度 + Worker 执行”的可扩展运行时，但必须保留当前单 agent CLI 入口和默认执行体验。

#### Scenario: 维持现有 CLI 兼容性
- **WHEN** 用户继续使用当前 `trae-cli run` 或 `interactive` 命令且未显式启用多代理特性
- **THEN** 系统默认沿用现有单 agent 行为
- **THEN** 旧配置文件和旧工具集仍可继续运行

#### Scenario: 启用多代理模式
- **WHEN** 用户或配置显式启用多代理运行时
- **THEN** 系统在不破坏原有任务输入输出契约的前提下切换到 Coordinator + Worker 调度流程
- **THEN** 任务结果、错误信息和轨迹文件仍可被现有 CLI 和测试框架消费
