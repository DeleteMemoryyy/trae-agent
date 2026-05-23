from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

from trae_agent.agent.agent_basics import AgentExecution, AgentState, AgentStepState
from trae_agent.tools.base import ToolExecutor
from trae_agent.tools.docker_tool_executor import DockerToolExecutor
from trae_agent.utils.multi_agent import (
    BusMessageType,
    IsolatedWorkspace,
    IsolationStrategy,
    MergeGate,
    MessageBus,
    RolePermission,
    Task,
    TaskArtifact,
    TaskBoard,
    TaskEvent,
    TaskStatus,
    TaskType,
    WorkerBudget,
    WorkerBudgetUsage,
    WorkerContext,
    WorkerContextFactory,
    WorkerResult,
    WorkerResultStatus,
    WorkspaceIsolationManager,
)

if TYPE_CHECKING:
    from trae_agent.agent.base_agent import BaseAgent


class WorkerRuntime:
    """Execute the agent loop for a single worker."""

    def __init__(
        self,
        agent: "BaseAgent",
        *,
        worker_id: str = "worker-1",
        task: Task | None = None,
        isolation_manager: WorkspaceIsolationManager | None = None,
        budget: WorkerBudget | None = None,
    ) -> None:
        self._agent = agent
        self._worker_id = worker_id
        self._task = task
        self._trace_id = "trace-1"
        self._message_bus = MessageBus(trace_id=self._trace_id)
        self._context_factory = WorkerContextFactory(trace_id=self._trace_id)
        self._task_board: TaskBoard | None = None
        self.worker_context: WorkerContext | None = None
        self.worker_result: WorkerResult | None = None
        self.isolated_workspace: IsolatedWorkspace | None = None
        task_budget = task.budget if task is not None else None
        self.budget = budget or task_budget or getattr(
            getattr(agent, "_multi_agent_config", None),
            "budget",
            WorkerBudget(),
        )
        self.budget_usage = WorkerBudgetUsage()
        self.failure_reason: str | None = None
        self._original_tools = list(agent.tools)
        self._original_tool_caller = agent._tool_caller
        self._isolation_manager = isolation_manager or WorkspaceIsolationManager()
        self._original_project_path = getattr(agent, "project_path", None)

    def attach_coordination(
        self,
        *,
        trace_id: str,
        task_board: TaskBoard | None = None,
        message_bus: MessageBus | None = None,
    ) -> None:
        self._trace_id = trace_id
        self._task_board = task_board
        self._message_bus = message_bus or MessageBus(trace_id=trace_id)
        self._context_factory = WorkerContextFactory(trace_id=trace_id)

    async def execute(self) -> AgentExecution:
        start_time = time.time()
        execution = AgentExecution(task=self._agent.task, steps=[])
        execution.agent_state = AgentState.RUNNING
        task = self._task or Task(
            task_id=f"{self._worker_id}-task",
            title=self._agent.task[:80] or f"{self._worker_id}-task",
            description=self._agent.task,
        )
        self._task = task

        self._prepare_workspace(task)
        self.worker_context = self._context_factory.build_context(
            task=task,
            worker_id=self._worker_id,
            initial_messages=self._scoped_initial_messages(),
            available_tool_names=[tool.get_name() for tool in self._agent.tools],
        )
        self._apply_least_privilege_tools()

        if self._task_board is not None:
            if task.task_id not in self._task_board.tasks:
                self._task_board.add_task(task)
            if task.status is TaskStatus.TODO:
                self._task_board.claim_task(task.task_id, self._worker_id)
            if task.status in {TaskStatus.TODO, TaskStatus.CLAIMED}:
                self._task_board.transition_task(
                    task.task_id,
                    TaskStatus.IN_PROGRESS,
                    worker_id=self._worker_id,
                )
        else:
            task.assigned_worker_id = self._worker_id
            task.status = TaskStatus.IN_PROGRESS

        self._publish_heartbeat(step_number=0, status="started")
        messages = list(self.worker_context.messages)
        step_number = 1
        last_step_number = 0

        try:
            while step_number <= self._agent.max_steps:
                budget_failure = self._check_budget(execution, start_time)
                if budget_failure is not None:
                    execution.final_result = f"Worker budget exceeded: {budget_failure}"
                    execution.agent_state = AgentState.ERROR
                    self.failure_reason = budget_failure
                    if self._task is not None:
                        self._task.status = TaskStatus.FAILED
                    break

                cancellation_reason = self._consume_cancellation_reason()
                if cancellation_reason is not None:
                    execution.final_result = f"Task canceled: {cancellation_reason}"
                    execution.agent_state = AgentState.ERROR
                    self._task.status = TaskStatus.CANCELED
                    break

                last_step_number = step_number
                self._publish_heartbeat(step_number=step_number, status="running")
                step, messages = await self._agent.execute_step(step_number, messages, execution)
                if self.worker_context is not None:
                    self.worker_context.messages = list(messages)
                budget_failure = self._check_budget(execution, start_time)
                if budget_failure is not None:
                    execution.final_result = f"Worker budget exceeded: {budget_failure}"
                    execution.agent_state = AgentState.ERROR
                    self.failure_reason = budget_failure
                    if self._task is not None:
                        self._task.status = TaskStatus.FAILED
                    break
                if execution.agent_state in {AgentState.COMPLETED, AgentState.ERROR}:
                    break
                if step.state == AgentStepState.ERROR:
                    break
                step_number += 1

            if last_step_number >= self._agent.max_steps and not execution.success:
                execution.final_result = "Task execution exceeded maximum steps without completion."
                execution.agent_state = AgentState.ERROR

            execution.execution_time = time.time() - start_time
            self.worker_result = self._build_worker_result(execution)
            if self._should_route_through_merge_gate(self.worker_result):
                self.worker_result.status = WorkerResultStatus.NEEDS_REVIEW
            execution.metadata.update(
                {
                    "trace_id": self._trace_id,
                    "task_id": self._task.task_id if self._task else None,
                    "worker_id": self._worker_id,
                    "budget_usage": self.budget_usage.to_metadata(),
                    "failure_reason": self.failure_reason,
                }
            )

            if self._task_board is not None:
                self._task_board.submit_worker_result(self.worker_result)
            elif self._task is not None:
                self._task.summary = execution.final_result
                self._task.status = _worker_result_status_to_task_status(self.worker_result.status)
        finally:
            self._restore_tools()
            self._restore_project_path()
            if self._task_board is None:
                self.cleanup_workspace()

        execution.execution_time = time.time() - start_time
        return execution

    def _apply_least_privilege_tools(self) -> None:
        if self.worker_context is None or self._task is None:
            return
        permission = self._task.required_permission or RolePermission.least_privilege(
            self._task.role,
            task_type=self._task.task_type,
        )
        self._task.required_permission = permission
        filtered_tools = [
            tool for tool in self._original_tools if self.worker_context.allows_tool(tool.get_name())
        ]
        self._agent._tools = filtered_tools
        filtered_executor = ToolExecutor(filtered_tools)
        if getattr(self._agent, "docker_manager", None):
            docker_manager = self._agent.docker_manager
            self._agent._tool_caller = DockerToolExecutor(
                original_executor=filtered_executor,
                docker_manager=docker_manager,
                docker_tools=["bash", "str_replace_based_edit_tool", "json_edit_tool"],
                host_workspace_dir=getattr(self._agent, "project_path", None),
                container_workspace_dir=docker_manager.container_workspace,
            )
            return
        self._agent._tool_caller = filtered_executor

    def _restore_tools(self) -> None:
        self._agent._tools = self._original_tools
        self._agent._tool_caller = self._original_tool_caller

    def cleanup_workspace(self) -> None:
        if self.isolated_workspace is None:
            return
        self.isolated_workspace.cleanup()
        self.isolated_workspace = None

    def _publish_heartbeat(self, *, step_number: int, status: str) -> None:
        if self._task is None:
            return
        message = self._message_bus.heartbeat(
            task_id=self._task.task_id,
            worker_id=self._worker_id,
            step_number=step_number,
            status=status,
        )
        if self._task_board is not None:
            self._task_board.record_worker_message(message)

    def _consume_cancellation_reason(self) -> str | None:
        if self._task is None:
            return None
        cancellation_requests = self._message_bus.list_messages(task_id=self._task.task_id)
        for message in reversed(cancellation_requests):
            if message.message_type is not BusMessageType.CANCELLATION_REQUEST:
                continue
            reason = str(message.payload.get("reason", "canceled"))
            acknowledgement = self._message_bus.acknowledge_cancellation(
                task_id=self._task.task_id,
                worker_id=self._worker_id,
                request_message_id=message.message_id,
                reason=reason,
            )
            if self._task_board is not None:
                self._task_board.record_worker_message(acknowledgement)
            return reason
        return None

    def _build_worker_result(self, execution: AgentExecution) -> WorkerResult:
        if self._task is None:
            raise ValueError("worker task is not initialized")
        result_status = WorkerResultStatus.COMPLETED
        if self._task.status is TaskStatus.CANCELED:
            result_status = WorkerResultStatus.CANCELED
        elif not execution.success:
            result_status = WorkerResultStatus.FAILED

        self.budget_usage.wall_time_seconds = execution.execution_time
        evidence = [
            f"steps={len(execution.steps)}",
            f"execution_time={execution.execution_time:.3f}s",
            "budget_usage="
            + ",".join(
                f"{name}={value}"
                for name, value in self.budget_usage.to_metadata().items()
            ),
        ]
        if execution.total_tokens is not None:
            evidence.append(str(execution.total_tokens))
        diff = self._capture_diff()
        self.budget_usage.files_touched = _count_touched_files(diff)
        risks_or_notes: list[str] = []
        artifacts = []
        if self.isolated_workspace is not None:
            artifacts.append(
                self._build_workspace_artifact(
                    self.isolated_workspace,
                    description="Worker isolated workspace",
                )
            )
            if self.isolated_workspace.uses_patch_delivery:
                artifacts.append(
                    self._build_patch_artifact(
                        diff,
                        strategy=self.isolated_workspace.strategy,
                    )
                )
        if self.worker_context is not None:
            risks_or_notes.append(
                "allowed_tools=" + ",".join(sorted(self.worker_context.allowed_tools))
            )
        if self.isolated_workspace is not None:
            risks_or_notes.append(
                f"isolation={self.isolated_workspace.strategy.value}:{self.isolated_workspace.workspace_path}"
            )
        if execution.agent_state is AgentState.ERROR and execution.final_result:
            risks_or_notes.append(execution.final_result)
        if self.failure_reason is not None:
            risks_or_notes.append(f"budget_exceeded={self.failure_reason}")
        summary = execution.final_result
        if not summary:
            summary = (
                "Task completed without an explicit final summary."
                if execution.success
                else "Task failed without an explicit final summary."
            )

        return WorkerResult(
            task_id=self._task.task_id,
            worker_id=self._worker_id,
            status=result_status,
            summary=summary,
            evidence=evidence,
            diff=diff,
            risks_or_notes=risks_or_notes,
            artifacts=artifacts,
            budget_usage=WorkerBudgetUsage(
                total_tokens=self.budget_usage.total_tokens,
                tool_calls=self.budget_usage.tool_calls,
                wall_time_seconds=self.budget_usage.wall_time_seconds,
                files_touched=self.budget_usage.files_touched,
            ),
            failure_reason=self.failure_reason,
        )

    def _check_budget(self, execution: AgentExecution, start_time: float) -> str | None:
        if not self.budget.has_any_limit():
            return None
        self.budget_usage.total_tokens = _usage_to_total_tokens(execution)
        self.budget_usage.tool_calls = sum(len(step.tool_calls or []) for step in execution.steps)
        self.budget_usage.wall_time_seconds = time.time() - start_time
        self.budget_usage.files_touched = _count_touched_files(self._capture_diff())
        exceeded = self.budget.first_exceeded_limit(self.budget_usage)
        if exceeded is None:
            return None
        _, message = exceeded
        return message

    def _prepare_workspace(self, task: Task) -> None:
        permission = task.required_permission or RolePermission.least_privilege(
            task.role,
            task_type=task.task_type,
        )
        task.required_permission = permission
        if not permission.can_write_workspace:
            return
        source_path = getattr(self._agent, "project_path", "")
        if not source_path:
            return
        multi_agent_config = getattr(self._agent, "_multi_agent_config", None)
        strategy = IsolationStrategy.GIT_WORKTREE
        fallback_strategy = IsolationStrategy.DIRECTORY_SANDBOX
        if multi_agent_config is not None:
            strategy = multi_agent_config.isolation.strategy
            fallback_strategy = multi_agent_config.isolation.fallback_strategy
        self.isolated_workspace = self._isolation_manager.prepare_workspace(
            source_path=source_path,
            worker_id=self._worker_id,
            task_id=task.task_id,
            strategy=strategy,
            fallback_strategy=fallback_strategy,
        )
        if hasattr(self._agent, "project_path"):
            self._agent.project_path = self.isolated_workspace.workspace_path

    def _restore_project_path(self) -> None:
        if self._original_project_path is None:
            return
        if hasattr(self._agent, "project_path"):
            self._agent.project_path = self._original_project_path

    def _scoped_initial_messages(self):
        messages = deepcopy(self._agent.initial_messages)
        if self.isolated_workspace is None:
            return messages
        original_project_path = self._original_project_path
        workspace_path = self.isolated_workspace.workspace_path
        if not original_project_path or original_project_path == workspace_path:
            return messages
        for message in messages:
            if message.content:
                message.content = message.content.replace(original_project_path, workspace_path)
        return messages

    def _capture_diff(self) -> str:
        if self.isolated_workspace is not None:
            return self._isolation_manager.capture_diff(self.isolated_workspace)
        get_git_diff = getattr(self._agent, "get_git_diff", None)
        if callable(get_git_diff):
            return str(get_git_diff())
        return ""

    def _should_route_through_merge_gate(self, result: WorkerResult) -> bool:
        return (
            self._task_board is not None
            and self._task is not None
            and result.status is WorkerResultStatus.COMPLETED
            and self._task.task_type is not TaskType.DOCUMENTATION
            and bool(result.diff.strip())
        )

    def _build_workspace_artifact(
        self,
        workspace: IsolatedWorkspace,
        *,
        description: str,
    ):
        return TaskArtifact(
            kind="workspace",
            uri=f"workspace://{self._task.task_id}",
            description=description,
            metadata={
                "strategy": workspace.strategy.value,
                "path": workspace.workspace_path,
                "source_path": workspace.original_path,
            },
        )

    def _build_patch_artifact(
        self,
        patch: str,
        *,
        strategy: IsolationStrategy,
    ):
        return TaskArtifact(
            kind="patch",
            uri=f"worker-result://{self._task.task_id}/patch",
            metadata={
                "content": patch,
                "strategy": strategy.value,
            },
        )


class CoordinatorRuntime:
    """Coordinate a controlled parallel Coordinator -> Worker execution loop."""

    def __init__(
        self,
        agent: "BaseAgent",
        *,
        worker_runtime_factory: Callable[..., WorkerRuntime] = WorkerRuntime,
        merge_gate_factory: Callable[[], MergeGate] | None = None,
        task_board_factory: Callable[[str], TaskBoard] | None = None,
    ) -> None:
        self._agent = agent
        self._worker_runtime_factory = worker_runtime_factory
        self._merge_gate_factory = merge_gate_factory or MergeGate
        self._task_board_factory = task_board_factory or TaskBoard
        self._worker_sequence = 0
        self._degraded_to_serial = False
        self._degradation_reasons: list[str] = []

    async def execute(self) -> AgentExecution:
        trace_id = f"trace-{uuid4().hex[:12]}"
        task_board = self._task_board_factory(trace_id)
        message_bus = MessageBus(trace_id=trace_id)
        root_task = self._ensure_root_task(task_board)
        max_parallel_workers = getattr(
            getattr(self._agent, "_multi_agent_config", None),
            "max_parallel_workers",
            1,
        )
        if self._agent.trajectory_recorder:
            self._agent.trajectory_recorder.set_trace_context(
                trace_id=trace_id,
                max_parallel_workers=max_parallel_workers,
            )

        all_steps = []
        final_result_parts: list[str] = []
        overall_success = True
        all_runtimes: list[WorkerRuntime] = []
        try:
            while True:
                runnable_tasks = task_board.get_runnable_tasks()
                if not runnable_tasks:
                    break

                dispatch_limit = 1 if self._degraded_to_serial else max_parallel_workers
                dispatch_tasks = runnable_tasks[:dispatch_limit]
                runtimes = [
                    self._create_worker_runtime(
                        task=task,
                        trace_id=trace_id,
                        task_board=task_board,
                        message_bus=message_bus,
                        parallel_batch=len(dispatch_tasks) > 1,
                    )
                    for task in dispatch_tasks
                ]
                all_runtimes.extend(runtimes)
                executions = await asyncio.gather(*(runtime.execute() for runtime in runtimes))
                for runtime, execution in zip(runtimes, executions, strict=True):
                    all_steps.extend(execution.steps)
                    if execution.final_result:
                        worker_result = getattr(runtime, "worker_result", None)
                        runtime_task = getattr(runtime, "_task", None) or getattr(runtime, "task", None)
                        task_id = (
                            worker_result.task_id
                            if worker_result is not None
                            else getattr(runtime_task, "task_id", "unknown-task")
                        )
                        final_result_parts.append(
                            f"{task_id}: {execution.final_result}"
                        )
                    if worker_result is not None:
                        await self._finalize_worker_result(
                            runtime=runtime,
                            task_board=task_board,
                            task=task_board.get_task(worker_result.task_id),
                            execution=execution,
                        )
                        if worker_result.failure_reason is not None:
                            self._degrade_to_serial(
                                task_board=task_board,
                                task_id=worker_result.task_id,
                                reason=worker_result.failure_reason,
                            )
                    overall_success = overall_success and execution.success

                if self._degraded_to_serial and len(dispatch_tasks) > 1:
                    self._degrade_to_serial(
                        task_board=task_board,
                        task_id=root_task.task_id,
                        reason="parallel batch completed under degraded serial scheduling",
                    )

            if any(task.status is TaskStatus.NEEDS_REVIEW for task in task_board.list_tasks()):
                overall_success = False
            if any(task.status is TaskStatus.FAILED for task in task_board.list_tasks()):
                overall_success = False
            if any(
                task.status not in {TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.CANCELED}
                for task in task_board.list_tasks()
            ):
                overall_success = False

            agent_state = AgentState.COMPLETED if overall_success else AgentState.ERROR
            final_result = "\n".join(final_result_parts) if final_result_parts else root_task.summary
            execution = AgentExecution(
                task=self._agent.task,
                steps=all_steps,
                final_result=final_result,
                success=overall_success,
                agent_state=agent_state,
            )
            execution.metadata.update(
                {
                    "trace_id": trace_id,
                    "max_parallel_workers": max_parallel_workers,
                    "degraded_to_serial": self._degraded_to_serial,
                    "degradation_reasons": list(self._degradation_reasons),
                    "task_events": [_serialize_task_event(event) for event in task_board.get_task_events()],
                }
            )
            if self._agent.trajectory_recorder:
                self._agent.trajectory_recorder.set_trace_context(
                    trace_id=trace_id,
                    max_parallel_workers=max_parallel_workers,
                    degraded_to_serial=self._degraded_to_serial,
                )
                self._agent.trajectory_recorder.record_task_events(task_board.get_task_events())
            return execution
        finally:
            for runtime in all_runtimes:
                cleanup_workspace = getattr(runtime, "cleanup_workspace", None)
                if callable(cleanup_workspace):
                    cleanup_workspace()

    def _ensure_root_task(self, task_board: TaskBoard) -> Task:
        if task_board.tasks:
            try:
                return task_board.get_task("root-task")
            except KeyError:
                return next(iter(task_board.tasks.values()))
        root_task = Task(
            task_id="root-task",
            title=self._agent.task[:80] or "root-task",
            description=self._agent.task,
        )
        task_board.add_task(root_task)
        return root_task

    def _create_worker_runtime(
        self,
        *,
        task: Task,
        trace_id: str,
        task_board: TaskBoard,
        message_bus: MessageBus,
        parallel_batch: bool,
    ) -> WorkerRuntime:
        self._worker_sequence += 1
        worker_id = f"worker-{self._worker_sequence}"
        worker_agent = self._build_worker_agent(task=task, allow_clone=parallel_batch)
        runtime_kwargs = {
            "worker_id": worker_id,
            "task": task,
        }
        if self._worker_runtime_factory is WorkerRuntime:
            runtime_kwargs["budget"] = task.budget or getattr(
                getattr(self._agent, "_multi_agent_config", None),
                "budget",
                None,
            )
        runtime = self._worker_runtime_factory(worker_agent, **runtime_kwargs)
        attach_coordination = getattr(runtime, "attach_coordination", None)
        if callable(attach_coordination):
            attach_coordination(
                trace_id=trace_id,
                task_board=task_board,
                message_bus=message_bus,
            )
        return runtime

    def _build_worker_agent(self, *, task: Task, allow_clone: bool):
        if not allow_clone or self._worker_runtime_factory is not WorkerRuntime:
            return self._agent
        agent_class = self._agent.__class__
        cloned_agent = agent_class(
            self._agent._agent_config,
            docker_config=getattr(self._agent, "docker_config", None),
            docker_keep=getattr(self._agent, "docker_keep", True),
        )
        task_args = dict(getattr(self._agent, "_task_extra_args", {}))
        if hasattr(cloned_agent, "new_task") and task_args:
            cloned_agent.new_task(self._agent.task, task_args)
        return cloned_agent

    async def _finalize_worker_result(
        self,
        *,
        runtime: WorkerRuntime,
        task_board: TaskBoard,
        task: Task,
        execution: AgentExecution,
    ) -> None:
        worker_result = runtime.worker_result
        if worker_result is None:
            return
        if task.status is TaskStatus.NEEDS_REVIEW:
            merge_gate = self._merge_gate_factory()
            report = merge_gate.verify(
                task=task,
                source_path=getattr(self._agent, "project_path", ""),
                worker_result=worker_result,
                workspace=getattr(runtime, "isolated_workspace", None),
            )
            task_board.record_verification_report(
                task.task_id,
                report,
                worker_id="coordinator",
            )
            worker_result.verification_report = report.render()
            task_board.transition_task(
                task.task_id,
                TaskStatus.DONE if report.passed else TaskStatus.FAILED,
                worker_id="coordinator",
                message=report.summary,
            )
            if not report.passed:
                execution.success = False
                execution.agent_state = AgentState.ERROR
                execution.final_result = report.summary

    def _degrade_to_serial(self, *, task_board: TaskBoard, task_id: str, reason: str) -> None:
        if reason in self._degradation_reasons:
            return
        self._degraded_to_serial = True
        self._degradation_reasons.append(reason)
        task_board.record_degradation(
            task_id=task_id,
            reason=reason,
            worker_id="coordinator",
            metadata={"mode": "serial"},
        )


def _worker_result_status_to_task_status(status: WorkerResultStatus) -> TaskStatus:
    status_map = {
        WorkerResultStatus.COMPLETED: TaskStatus.DONE,
        WorkerResultStatus.NEEDS_REVIEW: TaskStatus.NEEDS_REVIEW,
        WorkerResultStatus.FAILED: TaskStatus.FAILED,
        WorkerResultStatus.CANCELED: TaskStatus.CANCELED,
    }
    return status_map[status]


def _usage_to_total_tokens(execution: AgentExecution) -> int:
    if execution.total_tokens is None:
        return 0
    usage = execution.total_tokens
    return (
        usage.input_tokens
        + usage.output_tokens
        + usage.cache_creation_input_tokens
        + usage.cache_read_input_tokens
        + usage.reasoning_tokens
    )


def _count_touched_files(diff: str) -> int:
    touched_files: set[str] = set()
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                touched_files.add(parts[3].removeprefix("b/"))
        elif line.startswith("+++ b/"):
            touched_files.add(line.removeprefix("+++ b/"))
    return len(touched_files)


def _serialize_task_event(event: TaskEvent) -> dict[str, object]:
    return {
        "event_type": event.event_type.value,
        "trace_id": event.trace_id,
        "task_id": event.task_id,
        "worker_id": event.worker_id,
        "from_status": event.from_status.value if event.from_status else None,
        "to_status": event.to_status.value if event.to_status else None,
        "message": event.message,
        "timestamp": event.timestamp,
        "metadata": dict(event.metadata),
    }
