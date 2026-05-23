import os
import subprocess
import tempfile
import unittest
from threading import Barrier, Thread

from trae_agent.utils.llm_clients.llm_basics import LLMMessage
from trae_agent.utils.multi_agent import (
    AgentRole,
    BusMessageType,
    IsolationStrategy,
    MergeGate,
    MessageBus,
    RolePermission,
    Task,
    TaskArtifact,
    TaskBoard,
    TaskEvent,
    TaskEventType,
    TaskStatus,
    TaskType,
    WorkerBudget,
    WorkerBudgetUsage,
    WorkerContextFactory,
    WorkerResult,
    WorkerResultStatus,
    WorkspaceIsolationManager,
)
from trae_agent.utils.trajectory_recorder import TrajectoryRecorder


class TestMultiAgentSchema(unittest.TestCase):
    def test_worker_budget_limit_detection(self):
        self.assertFalse(WorkerBudget().has_any_limit())
        self.assertTrue(WorkerBudget(max_tool_calls=1).has_any_limit())

    def test_worker_budget_reports_first_exceeded_limit(self):
        budget = WorkerBudget(max_tokens=10, max_tool_calls=2)
        usage = WorkerBudgetUsage(total_tokens=11, tool_calls=1)
        exceeded = budget.first_exceeded_limit(usage)

        self.assertIsNotNone(exceeded)
        assert exceeded is not None
        self.assertEqual(exceeded[0], "max_tokens")
        self.assertIn("actual=11", exceeded[1])

    def test_role_permission_supports_explicit_and_wildcard_tools(self):
        reviewer = RolePermission(role=AgentRole.REVIEWER, allowed_tools=["bash", "task_done"])
        coordinator = RolePermission(role=AgentRole.COORDINATOR, allowed_tools=["*"])

        self.assertTrue(reviewer.allows_tool("bash"))
        self.assertFalse(reviewer.allows_tool("edit"))
        self.assertTrue(coordinator.allows_tool("edit"))

    def test_task_schema_tracks_budget_permissions_and_artifacts(self):
        permission = RolePermission(
            role=AgentRole.WORKER,
            allowed_tools=["bash", "str_replace_based_edit_tool"],
            can_write_workspace=True,
        )
        task = Task(
            task_id="task-1",
            title="实现配置解析",
            description="补充多代理配置解析逻辑",
            role=AgentRole.WORKER,
            task_type=TaskType.IMPLEMENTATION,
            status=TaskStatus.CLAIMED,
            blocked_by=["task-0"],
            concurrent_safe=False,
            workspace_scope=["trae_agent/utils/config.py"],
            budget=WorkerBudget(max_tokens=4000, max_files_touched=3),
            required_permission=permission,
            assigned_worker_id="worker-1",
            artifacts=[TaskArtifact(kind="patch", uri="artifacts/task-1.patch")],
        )

        self.assertEqual(task.task_id, "task-1")
        self.assertEqual(task.status, TaskStatus.CLAIMED)
        self.assertEqual(task.budget.max_files_touched, 3)
        self.assertFalse(task.concurrent_safe)
        self.assertTrue(task.required_permission.allows_tool("bash"))
        self.assertEqual(task.artifacts[0].kind, "patch")

    def test_worker_result_and_task_event_are_structured(self):
        result = WorkerResult(
            task_id="task-2",
            worker_id="worker-7",
            status=WorkerResultStatus.NEEDS_REVIEW,
            summary="实现已完成，等待合并门禁",
            evidence=["tests/utils/test_config.py 通过"],
            diff="diff --git a/file b/file",
            risks_or_notes=["仍需补充 integration test"],
        )
        event = TaskEvent(
            event_type=TaskEventType.NEEDS_REVIEW,
            trace_id="trace-1",
            task_id="task-2",
            worker_id="worker-7",
            from_status=TaskStatus.IN_PROGRESS,
            to_status=TaskStatus.NEEDS_REVIEW,
            message="提交结构化回传结果",
        )

        self.assertTrue(result.is_terminal())
        self.assertEqual(result.evidence[0], "tests/utils/test_config.py 通过")
        self.assertEqual(event.trace_id, "trace-1")
        self.assertEqual(event.to_status, TaskStatus.NEEDS_REVIEW)

    def test_worker_result_validation_requires_structured_fields(self):
        result = WorkerResult(
            task_id="task-3",
            worker_id="worker-9",
            status=WorkerResultStatus.COMPLETED,
            summary="",
            evidence=[],
            diff=None,
        )

        with self.assertRaisesRegex(ValueError, "summary is required"):
            result.validate()

    def test_worker_context_factory_isolates_messages_and_filters_tools(self):
        initial_messages = [LLMMessage(role="system", content="system prompt")]
        task = Task(
            task_id="task-ctx",
            title="只允许最小工具集",
            description="验证 worker 独立上下文",
            required_permission=RolePermission(
                role=AgentRole.WORKER,
                allowed_tools=["bash", "task_done"],
            ),
        )
        factory = WorkerContextFactory(trace_id="trace-ctx")

        context = factory.build_context(
            task=task,
            worker_id="worker-1",
            initial_messages=initial_messages,
            available_tool_names=["bash", "str_replace_based_edit_tool", "task_done"],
        )

        self.assertEqual(context.allowed_tools, ["bash", "task_done"])
        self.assertTrue(context.allows_tool("bash"))
        self.assertFalse(context.allows_tool("str_replace_based_edit_tool"))
        self.assertEqual(len(initial_messages), 1)
        context.messages[0].content = "mutated in worker"
        self.assertEqual(initial_messages[0].content, "system prompt")
        self.assertIn("task_id=task-ctx", context.messages[-1].content or "")

    def test_message_bus_supports_heartbeat_clarification_and_cancellation(self):
        bus = MessageBus(trace_id="trace-bus")

        heartbeat = bus.heartbeat(
            task_id="task-bus",
            worker_id="worker-1",
            step_number=2,
            status="running",
        )
        clarification = bus.request_clarification(
            task_id="task-bus",
            worker_id="worker-1",
            question="缺少 API 契约，是否继续？",
        )
        response = bus.resolve_clarification(
            task_id="task-bus",
            worker_id=None,
            request_message_id=clarification.message_id,
            answer="继续，按 v2 契约实现",
        )
        cancellation = bus.request_cancellation(task_id="task-bus", reason="用户终止")

        self.assertEqual(heartbeat.message_type, BusMessageType.HEARTBEAT)
        self.assertEqual(response.reply_to, clarification.message_id)
        self.assertTrue(bus.has_pending_cancellation(task_id="task-bus"))

        acknowledgement = bus.acknowledge_cancellation(
            task_id="task-bus",
            worker_id="worker-1",
            request_message_id=cancellation.message_id,
            reason="已停止执行",
        )

        self.assertEqual(
            acknowledgement.message_type,
            BusMessageType.CANCELLATION_ACKNOWLEDGEMENT,
        )
        self.assertFalse(bus.has_pending_cancellation(task_id="task-bus"))

    def test_task_board_blocks_tasks_until_dependencies_are_done(self):
        board = TaskBoard(trace_id="trace-1")
        board.add_task(
            Task(
                task_id="task-1",
                title="先完成基础模块",
                description="基础依赖任务",
            )
        )
        board.add_task(
            Task(
                task_id="task-2",
                title="依赖 task-1 的实现",
                description="存在前置依赖",
                blocked_by=["task-1"],
            )
        )

        self.assertEqual(board.get_task("task-2").status, TaskStatus.BLOCKED)
        self.assertEqual([task.task_id for task in board.get_runnable_tasks()], ["task-1"])

        board.transition_task("task-1", TaskStatus.CLAIMED, worker_id="worker-1")
        board.transition_task("task-1", TaskStatus.IN_PROGRESS, worker_id="worker-1")
        board.transition_task("task-1", TaskStatus.DONE, worker_id="worker-1")

        runnable_task_ids = [task.task_id for task in board.get_runnable_tasks()]
        self.assertEqual(runnable_task_ids, ["task-2"])
        self.assertEqual(board.get_task("task-2").status, TaskStatus.TODO)
        self.assertTrue(board.dependencies_satisfied("task-2"))

        ready_events = [
            event
            for event in board.get_task_events("task-2")
            if event.event_type is TaskEventType.READY
        ]
        self.assertEqual(len(ready_events), 1)

    def test_task_board_rejects_invalid_state_transition(self):
        board = TaskBoard(trace_id="trace-1")
        board.add_task(
            Task(
                task_id="task-1",
                title="实现状态机",
                description="测试非法状态迁移",
            )
        )

        with self.assertRaisesRegex(ValueError, "Invalid task transition"):
            board.transition_task("task-1", TaskStatus.DONE, worker_id="worker-1")

    def test_task_board_claim_is_atomic_under_contention(self):
        board = TaskBoard(trace_id="trace-1")
        board.add_task(
            Task(
                task_id="task-1",
                title="需要原子认领的任务",
                description="两个 worker 同时竞争",
            )
        )
        barrier = Barrier(3)
        results: list[tuple[str, bool]] = []

        def attempt_claim(worker_id: str) -> None:
            barrier.wait()
            results.append((worker_id, board.claim_task("task-1", worker_id)))

        threads = [
            Thread(target=attempt_claim, args=("worker-1",)),
            Thread(target=attempt_claim, args=("worker-2",)),
        ]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join()

        successful_claims = [worker_id for worker_id, claimed in results if claimed]
        failed_claims = [worker_id for worker_id, claimed in results if not claimed]

        self.assertEqual(len(successful_claims), 1)
        self.assertEqual(len(failed_claims), 1)
        self.assertEqual(board.get_task("task-1").status, TaskStatus.CLAIMED)
        self.assertEqual(board.get_task("task-1").assigned_worker_id, successful_claims[0])

        claim_events = [
            event
            for event in board.get_task_events("task-1")
            if event.event_type is TaskEventType.CLAIMED
        ]
        self.assertEqual(len(claim_events), 1)

    def test_task_board_filters_conflicting_active_tasks(self):
        board = TaskBoard(trace_id="trace-1")
        board.add_task(
            Task(
                task_id="task-1",
                title="修改 config",
                description="抢占 config.py",
                workspace_scope=["trae_agent/utils/config.py"],
            )
        )
        board.add_task(
            Task(
                task_id="task-2",
                title="也修改 config",
                description="与 task-1 冲突",
                workspace_scope=["trae_agent/utils/config.py"],
            )
        )

        self.assertTrue(board.claim_task("task-1", "worker-1"))
        self.assertEqual(board.get_runnable_tasks(), [])
        self.assertFalse(board.claim_task("task-2", "worker-2"))

    def test_task_board_submits_structured_worker_result(self):
        board = TaskBoard(trace_id="trace-submit")
        board.add_task(
            Task(
                task_id="task-structured",
                title="提交结构化结果",
                description="验证 summary/evidence/diff/risks_or_notes",
            )
        )
        self.assertTrue(board.claim_task("task-structured", "worker-1"))
        board.transition_task("task-structured", TaskStatus.IN_PROGRESS, worker_id="worker-1")

        board.submit_worker_result(
            WorkerResult(
                task_id="task-structured",
                worker_id="worker-1",
                status=WorkerResultStatus.NEEDS_REVIEW,
                summary="实现完成，待 review",
                evidence=["pytest tests/utils/test_multi_agent.py 通过"],
                diff="diff --git a/file b/file",
                risks_or_notes=["需要合并前复核接口兼容性"],
                verification_report="1 passed",
            )
        )

        task = board.get_task("task-structured")
        self.assertEqual(task.status, TaskStatus.NEEDS_REVIEW)
        self.assertEqual(task.summary, "实现完成，待 review")
        artifact_kinds = [artifact.kind for artifact in task.artifacts]
        self.assertIn("diff", artifact_kinds)
        self.assertIn("verification_report", artifact_kinds)

    def test_task_board_records_budget_usage_and_degradation_events(self):
        board = TaskBoard(trace_id="trace-budget")
        board.add_task(
            Task(
                task_id="task-budget",
                title="预算失败任务",
                description="验证预算与降级观测",
            )
        )
        board.transition_task("task-budget", TaskStatus.CLAIMED, worker_id="worker-1")
        board.transition_task("task-budget", TaskStatus.IN_PROGRESS, worker_id="worker-1")

        board.submit_worker_result(
            WorkerResult(
                task_id="task-budget",
                worker_id="worker-1",
                status=WorkerResultStatus.FAILED,
                summary="预算超限",
                evidence=["tokens 超过阈值"],
                diff="",
                budget_usage=WorkerBudgetUsage(
                    total_tokens=101,
                    tool_calls=3,
                    wall_time_seconds=1.2,
                    files_touched=2,
                ),
                failure_reason="tokens exceeded budget: actual=101, limit=100",
            )
        )
        board.record_degradation(
            task_id="task-budget",
            reason="tokens exceeded budget: actual=101, limit=100",
            worker_id="coordinator",
            metadata={"mode": "serial"},
        )

        task = board.get_task("task-budget")
        self.assertEqual(task.status, TaskStatus.FAILED)
        artifact_kinds = [artifact.kind for artifact in task.artifacts]
        self.assertIn("budget_usage", artifact_kinds)
        degraded_events = [
            event
            for event in board.get_task_events("task-budget")
            if event.event_type is TaskEventType.DEGRADED
        ]
        self.assertEqual(len(degraded_events), 1)
        self.assertEqual(degraded_events[0].metadata["mode"], "serial")

    def test_workspace_isolation_manager_falls_back_to_sandbox_and_applies_patch(self):
        with tempfile.TemporaryDirectory() as source_dir:
            source_file = os.path.join(source_dir, "app.py")
            with open(source_file, "w", encoding="utf-8") as file:
                _ = file.write("VALUE = 1\n")

            manager = WorkspaceIsolationManager()
            workspace = manager.prepare_workspace(
                source_path=source_dir,
                worker_id="worker-1",
                task_id="task-patch",
                strategy=IsolationStrategy.GIT_WORKTREE,
                fallback_strategy=IsolationStrategy.DIRECTORY_SANDBOX,
            )
            self.assertEqual(workspace.strategy, IsolationStrategy.DIRECTORY_SANDBOX)

            sandbox_file = os.path.join(workspace.workspace_path, "app.py")
            with open(sandbox_file, "w", encoding="utf-8") as file:
                _ = file.write("VALUE = 2\n")

            patch_text = manager.capture_diff(workspace)
            self.assertIn("-VALUE = 1", patch_text)
            self.assertIn("+VALUE = 2", patch_text)

            gate_workspace = manager.create_gate_workspace(
                source_path=source_dir,
                task_id="task-patch",
                patch=patch_text,
            )
            try:
                with open(
                    os.path.join(gate_workspace.workspace_path, "app.py"),
                    encoding="utf-8",
                ) as file:
                    self.assertEqual(file.read(), "VALUE = 2\n")
                with open(source_file, encoding="utf-8") as file:
                    self.assertEqual(file.read(), "VALUE = 1\n")
            finally:
                gate_workspace.cleanup()
                workspace.cleanup()

    def test_merge_gate_runs_verification_and_task_board_records_report(self):
        with tempfile.TemporaryDirectory() as workspace_dir:
            with open(os.path.join(workspace_dir, "pyproject.toml"), "w", encoding="utf-8") as file:
                _ = file.write("[project]\nname = 'demo'\n")
            os.makedirs(os.path.join(workspace_dir, "tests"), exist_ok=True)

            commands: list[tuple[str, str]] = []

            def command_runner(command: str, cwd: str | None, stdin: str | None = None):
                commands.append((command, cwd or ""))
                if command == "pytest":
                    return subprocess.CompletedProcess(
                        args=command,
                        returncode=0,
                        stdout="1 passed",
                        stderr="",
                    )
                return subprocess.CompletedProcess(
                    args=command,
                    returncode=0,
                    stdout="ok",
                    stderr="",
                )

            gate = MergeGate(command_runner=command_runner)  # type: ignore[arg-type]
            task = Task(
                task_id="task-gate",
                title="运行 merge gate",
                description="验证测试门禁",
            )
            result = WorkerResult(
                task_id="task-gate",
                worker_id="worker-1",
                status=WorkerResultStatus.NEEDS_REVIEW,
                summary="实现完成，等待 gate",
                evidence=["patched app.py"],
                diff="diff --git a/app.py b/app.py",
            )

            report = gate.verify(task=task, source_path=workspace_dir, worker_result=result)
            self.assertTrue(report.passed)
            self.assertEqual(commands, [("pytest", workspace_dir)])

            board = TaskBoard(trace_id="trace-gate")
            board.add_task(task)
            board.transition_task("task-gate", TaskStatus.CLAIMED, worker_id="worker-1")
            board.transition_task("task-gate", TaskStatus.IN_PROGRESS, worker_id="worker-1")
            board.transition_task("task-gate", TaskStatus.NEEDS_REVIEW, worker_id="worker-1")
            board.record_verification_report("task-gate", report, worker_id="coordinator")

            verification_events = [
                event
                for event in board.get_task_events("task-gate")
                if event.event_type is TaskEventType.VERIFIED
            ]
            self.assertEqual(len(verification_events), 1)
            self.assertEqual(board.get_task("task-gate").artifacts[-1].kind, "verification_report")

    def test_trajectory_recorder_persists_trace_and_task_events(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trajectory_path = os.path.join(temp_dir, "trajectory.json")
            recorder = TrajectoryRecorder(trajectory_path)
            recorder.start_recording(
                task="实现 Task6",
                provider="anthropic",
                model="claude",
                max_steps=5,
            )
            recorder.set_trace_context(
                trace_id="trace-task6",
                max_parallel_workers=2,
                degraded_to_serial=True,
            )
            recorder.record_task_events(
                [
                    TaskEvent(
                        event_type=TaskEventType.STARTED,
                        trace_id="trace-task6",
                        task_id="task-1",
                        worker_id="worker-1",
                        from_status=TaskStatus.CLAIMED,
                        to_status=TaskStatus.IN_PROGRESS,
                        message="worker started",
                    ),
                    TaskEvent(
                        event_type=TaskEventType.DEGRADED,
                        trace_id="trace-task6",
                        task_id="task-1",
                        worker_id="coordinator",
                        message="tokens exceeded budget",
                        metadata={"mode": "serial"},
                    ),
                ]
            )
            recorder.finalize_recording(
                success=False,
                final_result="预算超限",
                metadata={"trace_id": "trace-task6"},
            )

            with open(trajectory_path, encoding="utf-8") as file:
                content = file.read()

            self.assertIn('"trace_id": "trace-task6"', content)
            self.assertIn('"max_parallel_workers": 2', content)
            self.assertIn('"degraded_to_serial": true', content)
            self.assertIn('"event_type": "degraded"', content)


if __name__ == "__main__":
    unittest.main()
