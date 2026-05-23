# Multi-Agent Architecture Migration Spec

## Why
当前单 Agent Loop 存在上下文污染、吞吐不足、任务难拆解与验证等问题。通过增量演进到 Lead/Coordinator + Worker 的多代理协作架构，可以在不推翻现有架构的前提下，解决上述痛点，实现高吞吐、隔离与可验证交付。

## What Changes
- 引入 Task Board（任务板）用于多 Agent 共享任务状态。
- 将原有的单 Agent Loop 拆分为 Coordinator (Lead) 和 Worker 角色。
- 实现 Worker 结构化回传机制，避免长日志和无关上下文污染 Lead。
- 引入工作区隔离（Workspace Isolation），使用 Git worktree/branch。
- 添加 Merge Gate（合并门禁），确保代码合并前通过测试或静态检查。
- 增加预算与降级机制（Token/Tool calls/Time 限制）。

## Impact
- Affected specs: 任务分发逻辑、工具调用执行流程。
- Affected code: 核心 Agent Loop 代码、任务状态管理、Git 工作区管理。

## ADDED Requirements
### Requirement: Task Board
系统 SHALL 提供任务板功能，支持任务的创建、认领、状态流转（todo -> claimed -> in_progress -> needs_review -> done）和依赖管理。

#### Scenario: 任务认领
- **WHEN** Worker 请求新任务
- **THEN** 系统返回一个状态为 todo 且无未完成依赖的任务，并原子性地将其状态更新为 claimed，分配给该 Worker。

### Requirement: Workspace Isolation
系统 SHALL 为每个 Worker 提供独立的工作区。

#### Scenario: 并行开发
- **WHEN** Worker 认领任务并开始执行
- **THEN** 系统自动为该任务创建独立的 Git branch/worktree，Worker 的所有改动仅在该工作区生效。

### Requirement: Structured Result Return
Worker SHALL 将执行结果结构化回传。

#### Scenario: 任务完成
- **WHEN** Worker 完成任务
- **THEN** 返回包含 summary、evidence、diff 和 risks_or_notes 的 JSON 结构，而非完整对话日志。

### Requirement: Merge Gate
系统 SHALL 在任务代码合并前进行验证。

#### Scenario: 合并代码
- **WHEN** 任务状态流转至 needs_review
- **THEN** 系统触发测试与静态检查，仅在验证通过后才允许合并回主干。

## MODIFIED Requirements
### Requirement: Agent Loop
原有的单循环结构修改为 Lead 调度循环。Lead 负责规划、生成任务并下发到 Task Board，监控 Worker 进度，并合成最终结果。