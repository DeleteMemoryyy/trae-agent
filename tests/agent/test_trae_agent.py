# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import asyncio
import time
import unittest
from unittest.mock import MagicMock, patch

from trae_agent.agent.agent_basics import (
    AgentError,
    AgentExecution,
    AgentState,
    AgentStep,
    AgentStepState,
)
from trae_agent.agent.runtime import CoordinatorRuntime, WorkerRuntime
from trae_agent.agent.trae_agent import TraeAgent
from trae_agent.tools.base import Tool, ToolExecResult, ToolExecutor
from trae_agent.utils.config import Config
from trae_agent.utils.legacy_config import LegacyConfig
from trae_agent.utils.llm_clients.llm_basics import LLMMessage, LLMResponse
from trae_agent.utils.llm_clients.llm_basics import LLMUsage
from trae_agent.utils.multi_agent import (
    AgentRole,
    MergeGateReport,
    RolePermission,
    Task,
    TaskBoard,
    TaskStatus,
    WorkerBudget,
    WorkerResult,
    WorkerResultStatus,
)


class TestTraeAgentExtended(unittest.TestCase):
    def setUp(self):
        test_config = {
            "default_provider": "anthropic",
            "max_steps": 20,
            "model_providers": {
                "anthropic": {
                    "model": "claude-sonnet-4-20250514",
                    "api_key": "test-dummy-api-key",  # dummy api key
                    "max_tokens": 4096,
                    "temperature": 0.5,
                    "top_p": 1,
                    "top_k": 0,
                    "parallel_tool_calls": False,
                    "max_retries": 10,
                }
            },
        }
        self.config = Config.create_from_legacy_config(legacy_config=LegacyConfig(test_config))

        # Avoid create real LLMClient instance to avoid actual API calls
        self.llm_client_patcher = patch("trae_agent.agent.base_agent.LLMClient")
        mock_llm_client = self.llm_client_patcher.start()
        mock_llm_client.return_value.client = MagicMock()

        if self.config.trae_agent:
            self.agent = TraeAgent(self.config.trae_agent)
        else:
            self.fail("trae_agent config is None")
        self.test_project_path = "/test/project"
        self.test_patch_path = "/test/patch.diff"

    def build_agent(self, extra_config: dict | None = None) -> TraeAgent:
        test_config = {
            "default_provider": "anthropic",
            "max_steps": 20,
            "model_providers": {
                "anthropic": {
                    "model": "claude-sonnet-4-20250514",
                    "api_key": "test-dummy-api-key",
                    "max_tokens": 4096,
                    "temperature": 0.5,
                    "top_p": 1,
                    "top_k": 0,
                    "parallel_tool_calls": False,
                    "max_retries": 10,
                }
            },
        }
        if extra_config:
            test_config.update(extra_config)
        config = Config.create_from_legacy_config(legacy_config=LegacyConfig(test_config))
        if config.trae_agent is None:
            self.fail("trae_agent config is None")
        return TraeAgent(config.trae_agent)

    def tearDown(self):
        self.llm_client_patcher.stop()

    def test_new_task_initialization(self):
        with self.assertRaises(AgentError):
            self.agent.new_task("test", {})  # Missing required params

        valid_args = {
            "project_path": self.test_project_path,
            "issue": "Test issue",
            "base_commit": "abc123",
            "must_patch": "true",
            "patch_path": self.test_patch_path,
        }
        self.agent.new_task("test-task", valid_args)

        self.assertEqual(self.agent.project_path, self.test_project_path)
        self.assertEqual(self.agent.must_patch, "true")
        self.assertEqual(len(self.agent.tools), 4)
        self.assertTrue(any(tool.get_name() == "bash" for tool in self.agent.tools))

    @patch("subprocess.check_output")
    @patch("os.chdir")
    @patch("os.path.isdir", return_value=True)
    def test_git_diff_generation(self, mock_isdir, mock_chdir, mock_subprocess):
        mock_subprocess.return_value = b"test diff"
        self.agent.project_path = self.test_project_path

        diff = self.agent.get_git_diff()
        self.assertEqual(diff, "test diff")
        mock_subprocess.assert_called_with(["git", "--no-pager", "diff"])

    def test_patch_filtering(self):
        test_patch = """diff --git a/tests/test_example.py b/tests/test_example.py
--- a/tests/test_example.py
+++ b/tests/test_example.py
@@ -5,6 +5,7 @@
     def test_example(self):
         assert True
"""
        filtered = self.agent.remove_patches_to_tests(test_patch)
        self.assertEqual(filtered, "")

    def test_task_completion_detection(self):
        mock_response = MagicMock(spec=LLMResponse)

        # Test empty patch scenario
        self.agent.must_patch = "true"
        self.assertFalse(self.agent._is_task_completed(mock_response))

        # Test valid patch scenario
        with patch.object(self.agent, "get_git_diff", return_value="valid patch"):
            self.assertTrue(self.agent._is_task_completed(mock_response))

    def test_tool_initialization(self):
        tools = [
            "bash",
            "str_replace_based_edit_tool",
            "sequentialthinking",
            "task_done",
        ]
        self.agent.new_task("test", {"project_path": self.test_project_path}, tools)
        tool_names = [tool.get_name() for tool in self.agent.tools]

        self.assertEqual(len(self.agent.tools), len(tools))
        self.assertIn("bash", tool_names)
        self.assertIn("str_replace_based_edit_tool", tool_names)
        self.assertIn("sequentialthinking", tool_names)
        self.assertIn("task_done", tool_names)

    def test_protected_attributes_access_restrictions(self):
        """Test that protected attributes cannot be accessed directly from outside the class."""

        # Test that accessing protected attributes raises AttributeError
        with self.assertRaises(AttributeError):
            self.agent.llm_client = 5

        with self.assertRaises(AttributeError):
            self.agent.max_steps = None

        with self.assertRaises(AttributeError):
            self.agent.model_config = False

        with self.assertRaises(AttributeError):
            self.agent.initial_messages = "random"

        with self.assertRaises(AttributeError):
            _ = self.agent.tool_caller

    def test_public_property_access_allowed(self):
        """Test that public properties can be accessed properly."""

        # Test that public properties work correctly
        self.assertIsNotNone(self.agent.llm_client)
        self.assertIsNone(self.agent.cli_console)

        # Test that public property setters work
        from trae_agent.utils.cli import CLIConsole

        mock_console = MagicMock(spec=CLIConsole)
        self.agent.set_cli_console(mock_console)
        self.assertEqual(self.agent.cli_console, mock_console)

    def test_create_runtime_defaults_to_worker_runtime(self):
        runtime = self.agent.create_runtime()
        self.assertIsInstance(runtime, WorkerRuntime)

    def test_create_runtime_uses_coordinator_when_multi_agent_enabled(self):
        multi_agent_enabled = self.build_agent(
            {
                "multi_agent": {
                    "enabled": True,
                    "max_parallel_workers": 1,
                }
            }
        )
        runtime = multi_agent_enabled.create_runtime()
        self.assertIsInstance(runtime, CoordinatorRuntime)

    def test_coordinator_runtime_runs_single_worker_in_serial_mode(self):
        self.agent.task = "拆出 coordinator 与 worker runtime"
        observed: dict[str, object] = {}

        class StubWorkerRuntime:
            def __init__(self, agent, *, worker_id="worker-1", task=None):
                observed["agent"] = agent
                observed["worker_id"] = worker_id
                observed["task"] = task

            async def execute(self):
                task = observed["task"]
                assert task is not None
                observed["task_status_before"] = task.status
                task.status = TaskStatus.DONE
                return AgentExecution(
                    task=self.agent.task,
                    steps=[],
                    final_result="done",
                    success=True,
                    agent_state=AgentState.COMPLETED,
                )

            @property
            def agent(self):
                return observed["agent"]

        runtime = CoordinatorRuntime(self.agent, worker_runtime_factory=StubWorkerRuntime)
        execution = asyncio.run(runtime.execute())

        self.assertTrue(execution.success)
        self.assertEqual(observed["worker_id"], "worker-1")
        self.assertEqual(observed["task_status_before"], TaskStatus.TODO)
        self.assertEqual(observed["task"].description, self.agent.task)

    def test_worker_runtime_enforces_least_privilege_and_structured_result(self):
        class StubTool(Tool):
            def __init__(self, name: str):
                super().__init__()
                self._name = name

            def get_name(self) -> str:
                return self._name

            def get_description(self) -> str:
                return self._name

            def get_parameters(self):
                return []

            async def execute(self, arguments):
                return ToolExecResult(output=str(arguments), error_code=0)

        class StubAgent:
            def __init__(self):
                self.task = "实现最小授权"
                self.max_steps = 1
                self.initial_messages = [LLMMessage(role="system", content="system prompt")]
                self._tools = [
                    StubTool("bash"),
                    StubTool("str_replace_based_edit_tool"),
                    StubTool("task_done"),
                ]
                self._tool_caller = ToolExecutor(self._tools)
                self.docker_manager = None
                self.observed_tool_names: list[str] = []

            @property
            def tools(self):
                return self._tools

            async def execute_step(self, step_number, messages, execution):
                self.observed_tool_names = [tool.get_name() for tool in self._tools]
                execution.success = True
                execution.final_result = "worker finished"
                execution.agent_state = AgentState.COMPLETED
                return AgentStep(step_number, AgentStepState.COMPLETED), messages

            def get_git_diff(self):
                return "diff --git a/file b/file"

        task = Task(
            task_id="task-runtime",
            title="最小授权",
            description="只允许 bash 和 task_done",
            required_permission=RolePermission(
                role=AgentRole.WORKER,
                allowed_tools=["bash", "task_done"],
            ),
        )
        stub_agent = StubAgent()
        runtime = WorkerRuntime(stub_agent, task=task)
        execution = asyncio.run(runtime.execute())

        self.assertTrue(execution.success)
        self.assertEqual(stub_agent.observed_tool_names, ["bash", "task_done"])
        self.assertIsNotNone(runtime.worker_context)
        self.assertEqual(runtime.worker_context.allowed_tools, ["bash", "task_done"])
        self.assertIsNotNone(runtime.worker_result)
        self.assertEqual(runtime.worker_result.status, WorkerResultStatus.COMPLETED)
        self.assertEqual(runtime.worker_result.to_payload()["summary"], "worker finished")
        self.assertEqual(task.status, TaskStatus.DONE)

    def test_coordinator_runtime_merges_only_after_gate_passes(self):
        self.agent.task = "实现 merge gate"
        observed: dict[str, object] = {}

        class StubWorkerRuntime:
            def __init__(self, agent, *, worker_id="worker-1", task=None, isolation_manager=None):
                self.agent = agent
                self.worker_id = worker_id
                self.task = task
                self.task_board = None
                self.worker_result = None
                self.isolated_workspace = None
                observed["cleanup_called"] = False

            def attach_coordination(self, *, trace_id, task_board=None, message_bus=None):
                observed["trace_id"] = trace_id
                self.task_board = task_board

            async def execute(self):
                assert self.task is not None
                assert self.task_board is not None
                self.task_board.claim_task(self.task.task_id, self.worker_id)
                self.task_board.transition_task(
                    self.task.task_id,
                    TaskStatus.IN_PROGRESS,
                    worker_id=self.worker_id,
                )
                self.worker_result = WorkerResult(
                    task_id=self.task.task_id,
                    worker_id=self.worker_id,
                    status=WorkerResultStatus.NEEDS_REVIEW,
                    summary="worker finished",
                    evidence=["pytest will run in merge gate"],
                    diff="diff --git a/app.py b/app.py",
                )
                self.task_board.submit_worker_result(self.worker_result)
                observed["board"] = self.task_board
                return AgentExecution(
                    task=self.agent.task,
                    steps=[],
                    final_result="worker finished",
                    success=True,
                    agent_state=AgentState.COMPLETED,
                )

            def cleanup_workspace(self):
                observed["cleanup_called"] = True

        class PassingMergeGate:
            def verify(self, *, task, source_path, worker_result, workspace=None):
                observed["merge_gate_task"] = task.task_id
                observed["merge_gate_source_path"] = source_path
                observed["merge_gate_diff"] = worker_result.diff
                return MergeGateReport(
                    passed=True,
                    summary="Merge gate passed.",
                    workspace_path=source_path,
                )

        runtime = CoordinatorRuntime(
            self.agent,
            worker_runtime_factory=StubWorkerRuntime,
            merge_gate_factory=PassingMergeGate,
        )
        execution = asyncio.run(runtime.execute())

        self.assertTrue(execution.success)
        self.assertTrue(observed["cleanup_called"])
        board = observed["board"]
        assert isinstance(board, TaskBoard)
        self.assertEqual(board.get_task("root-task").status, TaskStatus.DONE)
        self.assertEqual(observed["merge_gate_task"], "root-task")
        artifact_kinds = [artifact.kind for artifact in board.get_task("root-task").artifacts]
        self.assertIn("verification_report", artifact_kinds)

    def test_worker_runtime_fails_fast_when_budget_is_exceeded(self):
        class BudgetAgent:
            def __init__(self):
                self.task = "预算失败"
                self.max_steps = 2
                self.initial_messages = [LLMMessage(role="system", content="system prompt")]
                self._tools = []
                self._tool_caller = ToolExecutor(self._tools)
                self.docker_manager = None

            @property
            def tools(self):
                return self._tools

            async def execute_step(self, step_number, messages, execution):
                execution.total_tokens = LLMUsage(input_tokens=8, output_tokens=5)
                return AgentStep(step_number, AgentStepState.COMPLETED), messages

            def get_git_diff(self):
                return "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"

        task = Task(
            task_id="budget-task",
            title="预算失败",
            description="触发 token 预算超限",
            budget=WorkerBudget(max_tokens=10),
        )
        runtime = WorkerRuntime(BudgetAgent(), task=task)

        execution = asyncio.run(runtime.execute())

        self.assertFalse(execution.success)
        self.assertEqual(execution.agent_state, AgentState.ERROR)
        self.assertIn("Worker budget exceeded", execution.final_result or "")
        self.assertIsNotNone(runtime.worker_result)
        assert runtime.worker_result is not None
        self.assertEqual(runtime.worker_result.status, WorkerResultStatus.FAILED)
        self.assertEqual(runtime.worker_result.budget_usage.total_tokens, 13)
        self.assertEqual(task.status, TaskStatus.FAILED)

    def test_coordinator_runtime_runs_parallel_batches_with_trace_metadata(self):
        self.agent.task = "并行执行多个任务"
        board_tasks = [
            Task(task_id="task-1", title="任务 1", description="实现 1"),
            Task(task_id="task-2", title="任务 2", description="实现 2"),
        ]
        observed: dict[str, object] = {"starts": [], "ends": []}

        class StubWorkerRuntime:
            def __init__(self, agent, *, worker_id="worker-1", task=None):
                self.agent = agent
                self.worker_id = worker_id
                self.task = task
                self.task_board = None
                self.worker_result = None
                self.isolated_workspace = None

            def attach_coordination(self, *, trace_id, task_board=None, message_bus=None):
                observed["trace_id"] = trace_id
                self.task_board = task_board

            async def execute(self):
                assert self.task is not None
                assert self.task_board is not None
                observed["starts"].append((self.task.task_id, time.monotonic()))
                self.task_board.claim_task(self.task.task_id, self.worker_id)
                self.task_board.transition_task(
                    self.task.task_id, TaskStatus.IN_PROGRESS, worker_id=self.worker_id
                )
                await asyncio.sleep(0.05)
                self.worker_result = WorkerResult(
                    task_id=self.task.task_id,
                    worker_id=self.worker_id,
                    status=WorkerResultStatus.COMPLETED,
                    summary=f"{self.task.task_id} done",
                    evidence=["ok"],
                    diff="",
                )
                self.task_board.submit_worker_result(self.worker_result)
                observed["ends"].append((self.task.task_id, time.monotonic()))
                return AgentExecution(
                    task=self.agent.task,
                    steps=[],
                    final_result=f"{self.task.task_id} done",
                    success=True,
                    agent_state=AgentState.COMPLETED,
                )

            def cleanup_workspace(self):
                return None

        def build_task_board(trace_id: str) -> TaskBoard:
            board = TaskBoard(trace_id=trace_id)
            for task in board_tasks:
                board.add_task(
                    Task(task_id=task.task_id, title=task.title, description=task.description)
                )
            return board

        self.agent._multi_agent_config.max_parallel_workers = 2
        runtime = CoordinatorRuntime(
            self.agent,
            worker_runtime_factory=StubWorkerRuntime,
            task_board_factory=build_task_board,
        )

        started_at = time.monotonic()
        execution = asyncio.run(runtime.execute())
        elapsed = time.monotonic() - started_at

        self.assertTrue(execution.success)
        self.assertLess(elapsed, 0.09)
        self.assertIsInstance(execution.metadata.get("trace_id"), str)
        self.assertEqual(execution.metadata.get("max_parallel_workers"), 2)
        task_events = execution.metadata.get("task_events")
        assert isinstance(task_events, list)
        self.assertGreaterEqual(len(task_events), 4)

    def test_coordinator_runtime_degrades_to_serial_after_budget_failure(self):
        self.agent.task = "预算失败后降级串行"
        observed: dict[str, object] = {"starts": []}
        task_order = ["task-1", "task-2", "task-3", "task-4"]

        class StubWorkerRuntime:
            def __init__(self, agent, *, worker_id="worker-1", task=None):
                self.agent = agent
                self.worker_id = worker_id
                self.task = task
                self.task_board = None
                self.worker_result = None
                self.isolated_workspace = None

            def attach_coordination(self, *, trace_id, task_board=None, message_bus=None):
                self.task_board = task_board

            async def execute(self):
                assert self.task is not None
                assert self.task_board is not None
                observed["starts"].append((self.task.task_id, time.monotonic()))
                self.task_board.claim_task(self.task.task_id, self.worker_id)
                self.task_board.transition_task(
                    self.task.task_id, TaskStatus.IN_PROGRESS, worker_id=self.worker_id
                )
                await asyncio.sleep(0.05)
                failure_reason = None
                status = WorkerResultStatus.COMPLETED
                summary = f"{self.task.task_id} done"
                if self.task.task_id == "task-1":
                    failure_reason = "tokens exceeded budget: actual=101, limit=100"
                    status = WorkerResultStatus.FAILED
                    summary = "预算超限"
                self.worker_result = WorkerResult(
                    task_id=self.task.task_id,
                    worker_id=self.worker_id,
                    status=status,
                    summary=summary,
                    evidence=["ok"],
                    diff="",
                    failure_reason=failure_reason,
                )
                self.task_board.submit_worker_result(self.worker_result)
                return AgentExecution(
                    task=self.agent.task,
                    steps=[],
                    final_result=summary,
                    success=status is WorkerResultStatus.COMPLETED,
                    agent_state=(
                        AgentState.COMPLETED
                        if status is WorkerResultStatus.COMPLETED
                        else AgentState.ERROR
                    ),
                )

            def cleanup_workspace(self):
                return None

        def build_task_board(trace_id: str) -> TaskBoard:
            board = TaskBoard(trace_id=trace_id)
            for task_id in task_order:
                board.add_task(Task(task_id=task_id, title=task_id, description=task_id))
            return board

        self.agent._multi_agent_config.max_parallel_workers = 2
        runtime = CoordinatorRuntime(
            self.agent,
            worker_runtime_factory=StubWorkerRuntime,
            task_board_factory=build_task_board,
        )

        started_at = time.monotonic()
        execution = asyncio.run(runtime.execute())
        elapsed = time.monotonic() - started_at

        self.assertFalse(execution.success)
        self.assertTrue(execution.metadata.get("degraded_to_serial"))
        self.assertIn(
            "tokens exceeded budget: actual=101, limit=100",
            execution.metadata.get("degradation_reasons", []),
        )
        self.assertGreater(elapsed, 0.14)


if __name__ == "__main__":
    unittest.main()
