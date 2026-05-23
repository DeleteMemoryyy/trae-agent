import os
import tempfile
import unittest
from datetime import timezone
from unittest.mock import AsyncMock, MagicMock, patch

from trae_agent.agent.agent_basics import AgentExecution, AgentState, AgentStep, AgentStepState
from trae_agent.agent.coordinator import CoordinatorAgent
from trae_agent.agent.task_board import (
    Task,
    TaskArtifacts,
    TaskBoard,
    TaskStatus,
    WorkerResult,
    WorkerResultDiff,
    WorkerResultEvidence,
)
from trae_agent.agent.worker import WorkerAgent
from trae_agent.tools.base import ToolCall, ToolResult
from trae_agent.utils.config import Config
from trae_agent.utils.legacy_config import LegacyConfig


class TestMultiAgentArtifacts(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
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
        self.config = Config.create_from_legacy_config(legacy_config=LegacyConfig(test_config))

        self.llm_client_patcher = patch("trae_agent.agent.base_agent.LLMClient")
        mock_llm_client = self.llm_client_patcher.start()
        mock_llm_client.return_value.client = MagicMock()

        if self.config.trae_agent is None:
            self.fail("trae_agent config is None")
        self.agent_config = self.config.trae_agent

    def tearDown(self):
        self.llm_client_patcher.stop()

    def test_worker_generate_worker_result_collects_real_artifacts(self):
        worker = WorkerAgent(self.agent_config, worker_id="worker-1")
        task = Task(title="Implement change", description="Add worker artifacts")
        worker._current_task = task
        worker.branch_name = "worker/worker-1/T-demo"
        worker.worktree_path = "/tmp/worker-demo"
        worker.project_path = worker.worktree_path

        step = AgentStep(
            step_number=1,
            state=AgentStepState.COMPLETED,
            tool_calls=[ToolCall(name="bash", call_id="call-1", arguments={"command": "pytest -q"})],
            tool_results=[
                ToolResult(
                    call_id="call-1",
                    name="bash",
                    success=True,
                    result="2 passed in 0.10s",
                    error="",
                )
            ],
        )
        execution = AgentExecution(
            task="Implement change",
            steps=[step],
            final_result="Task completed",
            success=True,
            agent_state=AgentState.COMPLETED,
        )

        with patch.object(worker, "get_changed_files_count", return_value=2):
            result = worker.generate_worker_result(execution, "diff --git a/a.py b/a.py")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.artifacts.branch, worker.branch_name)
        self.assertEqual(result.artifacts.worktree_path, worker.worktree_path)
        self.assertEqual(result.artifacts.diff, "diff --git a/a.py b/a.py")
        self.assertIn("pytest -q", result.evidence.commands)
        self.assertIn("2 passed in 0.10s", result.evidence.outputs[0])
        self.assertIn("[PASS]", result.artifacts.test_report or "")
        self.assertEqual(result.diff.files_changed, 2)

    def test_task_board_apply_result_persists_artifacts(self):
        board = TaskBoard()
        task = Task(title="Persist artifacts", description="Store worker output")
        board.upsert([task])

        evidence = WorkerResultEvidence(commands=["pytest -q"], outputs=["2 passed"])
        result = WorkerResult(
            task_id=task.id,
            worker_id="worker-1",
            status="completed",
            summary=["done"],
            evidence=evidence,
            diff=WorkerResultDiff(
                branch="worker/worker-1/T-demo",
                files_changed=1,
                patch="diff --git a/a.py b/a.py",
            ),
            artifacts=TaskArtifacts(
                worktree_path="/tmp/worker-demo",
                branch="worker/worker-1/T-demo",
                diff="diff --git a/a.py b/a.py",
                test_report="$ pytest -q\n[PASS]\n2 passed",
                evidence=evidence,
            ),
        )

        board.apply_result(result)
        saved_task = board.get_task(task.id)

        self.assertIsNotNone(saved_task)
        self.assertEqual(saved_task.status, TaskStatus.NEEDS_REVIEW)
        self.assertEqual(saved_task.artifacts.branch, "worker/worker-1/T-demo")
        self.assertEqual(saved_task.artifacts.worktree_path, "/tmp/worker-demo")
        self.assertEqual(saved_task.artifacts.diff, "diff --git a/a.py b/a.py")
        self.assertEqual(saved_task.artifacts.test_report, "$ pytest -q\n[PASS]\n2 passed")
        self.assertEqual(saved_task.artifacts.evidence.commands, ["pytest -q"])

    def test_task_board_uses_timezone_aware_utc_timestamps(self):
        task = Task(title="Aware timestamps", description="Use UTC tz-aware datetime")

        self.assertEqual(task.created_at.tzinfo, timezone.utc)
        self.assertEqual(task.updated_at.tzinfo, timezone.utc)

        board = TaskBoard()
        board.upsert([task])
        saved_task = board.get_task(task.id)

        self.assertIsNotNone(saved_task)
        self.assertEqual(saved_task.updated_at.tzinfo, timezone.utc)

    def test_coordinator_merge_gate_runs_validation_and_persists_report(self):
        board = TaskBoard()
        coordinator = CoordinatorAgent(self.agent_config, board)

        with tempfile.TemporaryDirectory() as tempdir:
            coordinator.extra_args = {
                "project_path": tempdir,
                "validation_command": 'python -c "print(\'merge gate ok\')"',
            }
            task = Task(title="Review worker result", description="Run merge gate")
            task.artifacts = TaskArtifacts(
                worktree_path=tempdir,
                branch="worker/worker-1/T-demo",
                diff="diff --git a/a.py b/a.py",
            )
            board.upsert([task])

            passed = coordinator._merge_gate(task)
            saved_task = board.get_task(task.id)

            self.assertTrue(passed)
            self.assertIsNotNone(saved_task)
            self.assertIn("merge gate ok", saved_task.artifacts.test_report or "")
            self.assertTrue(
                os.path.exists(os.path.join(tempdir, "artifacts", "test_report.txt"))
            )

    async def test_run_worker_task_uses_real_git_diff(self):
        board = TaskBoard()
        coordinator = CoordinatorAgent(self.agent_config, board)
        task = Task(title="Collect diff", description="Use worker diff")
        board.upsert([task])

        execution = AgentExecution(
            task="Collect diff",
            steps=[],
            final_result="Task completed",
            success=True,
            agent_state=AgentState.COMPLETED,
        )
        evidence = WorkerResultEvidence(commands=["pytest -q"], outputs=["2 passed"])
        worker_result = WorkerResult(
            task_id=task.id,
            worker_id="worker-1",
            status="completed",
            summary=["done"],
            evidence=evidence,
            diff=WorkerResultDiff(
                branch="worker/worker-1/T-demo",
                files_changed=1,
                patch="real diff",
            ),
            artifacts=TaskArtifacts(
                worktree_path="/tmp/worker-demo",
                branch="worker/worker-1/T-demo",
                diff="real diff",
                test_report="$ pytest -q\n[PASS]\n2 passed",
                evidence=evidence,
            ),
        )

        worker = MagicMock(spec=WorkerAgent)
        worker.execute_task = AsyncMock(return_value=execution)
        worker.get_git_diff.return_value = "real diff"
        worker.generate_worker_result.return_value = worker_result

        await coordinator._run_worker_task(worker)

        worker.generate_worker_result.assert_called_once_with(execution, "real diff")
        saved_task = board.get_task(task.id)
        self.assertIsNotNone(saved_task)
        self.assertEqual(saved_task.artifacts.diff, "real diff")
