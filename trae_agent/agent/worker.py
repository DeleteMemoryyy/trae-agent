# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Worker Agent for executing individual tasks."""

import contextlib
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from typing import override

from trae_agent.agent.agent_basics import AgentExecution, AgentState
from trae_agent.agent.base_agent import BaseAgent
from trae_agent.agent.task_board import (
    Task,
    TaskArtifacts,
    WorkerResult,
    WorkerResultDiff,
    WorkerResultEvidence,
)
from trae_agent.tools.base import ToolCall, ToolResult
from trae_agent.utils.config import TraeAgentConfig
from trae_agent.utils.llm_clients.llm_basics import LLMMessage


class WorkerAgent(BaseAgent):
    """Worker Agent that executes specific tasks assigned by the Coordinator."""

    def __init__(
        self,
        agent_config: TraeAgentConfig,
        worker_id: str,
        docker_config: dict | None = None,
        docker_keep: bool = True,
    ):
        super().__init__(
            agent_config=agent_config, docker_config=docker_config, docker_keep=docker_keep
        )
        self.worker_id = worker_id
        self._current_task: Task | None = None
        self.repo_path: str = ""
        self.project_path: str = ""
        self.worktree_path: str | None = None
        self.branch_name: str | None = None
        self.budget = {
            "max_wall_time": 300,
            "max_tokens": 8000,
            "max_tool_calls": 20,
        }

    @override
    async def execute_task(self):
        """Execute task with budget constraints."""
        import asyncio

        try:
            # Wrap execution with a timeout based on budget
            execution = await asyncio.wait_for(
                super().execute_task(),
                timeout=self.budget.get("max_wall_time", 300),
            )

            # Simple token/tool budget check (could be enforced during step execution)
            total_tokens = 0
            if execution.total_tokens:
                total_tokens = execution.total_tokens.input_tokens + execution.total_tokens.output_tokens
            if total_tokens > self.budget.get("max_tokens", 8000):
                execution.success = False
                execution.final_result = "Failed: Exceeded token budget"

            if len(execution.steps) > self.budget.get("max_tool_calls", 20):
                execution.success = False
                execution.final_result = "Failed: Exceeded tool calls budget"

            return execution
        except asyncio.TimeoutError:
            execution = AgentExecution(task=self._task, steps=[])
            execution.success = False
            execution.agent_state = AgentState.ERROR
            execution.final_result = "Failed: Exceeded max wall time budget"
            return execution

    @override
    def new_task(
        self,
        task: str,
        extra_args: dict[str, str] | None = None,
        tool_names: list[str] | None = None,
    ):
        """Not directly used by Worker. Use assign_task instead."""
        pass

    def assign_task(self, task: Task, extra_args: dict[str, str]):
        """Assign a specific task from the Task Board to this worker."""
        self._current_task = task
        self._task = f"Task: {task.title}\nDescription: {task.description}"
        self.repo_path = extra_args.get("project_path", "")
        self.project_path = self.repo_path

        # Prepare Git Worktree Isolation
        self._prepare_worktree()

        self._initial_messages = []
        self._initial_messages.append(
            LLMMessage(
                role="system",
                content="You are a Worker Agent. Your job is to complete the assigned task using the provided tools. "
                "When finished, call 'task_done'. Do not provide chatty logs, only structure your final response."
            )
        )

        user_message = f"[Project root path]:\n{self.project_path}\n\n[Assigned Task]:\n{self._task}\n"
        self._initial_messages.append(LLMMessage(role="user", content=user_message))

    def _prepare_worktree(self):
        """Prepare a separate git worktree for this worker."""
        if not self.repo_path or not self._current_task:
            return

        try:
            repo_root = subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=self.repo_path,
                text=True,
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            return

        self.repo_path = repo_root
        branch_suffix = uuid.uuid4().hex[:8]
        self.branch_name = f"worker/{self.worker_id}/{self._current_task.id}-{branch_suffix}"
        self.worktree_path = os.path.join(
            tempfile.gettempdir(),
            f"trae_agent_{self.worker_id}_{self._current_task.id}_{branch_suffix}",
        )

        if os.path.exists(self.worktree_path):
            shutil.rmtree(self.worktree_path, ignore_errors=True)

        try:
            subprocess.run(
                ["git", "worktree", "add", "-b", self.branch_name, self.worktree_path, "HEAD"],
                cwd=self.repo_path,
                check=True,
                capture_output=True,
                text=True,
            )
            self.project_path = self.worktree_path
        except subprocess.CalledProcessError:
            self.worktree_path = None
            self.branch_name = None

    def cleanup_worktree(self):
        """Clean up the worktree after the task is done."""
        if not self.repo_path or not self.worktree_path:
            return

        try:
            subprocess.run(
                ["git", "worktree", "remove", "--force", self.worktree_path],
                cwd=self.repo_path,
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError:
            pass
        finally:
            if self.branch_name:
                with contextlib.suppress(subprocess.CalledProcessError):
                    subprocess.run(
                        ["git", "branch", "-D", self.branch_name],
                        cwd=self.repo_path,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
            self.worktree_path = None
            self.branch_name = None
            self.project_path = self.repo_path

    def get_git_diff(self) -> str:
        """Get the actual git diff from the worker's project path."""
        if not self.project_path or not os.path.isdir(self.project_path):
            return ""

        try:
            return subprocess.check_output(
                ["git", "--no-pager", "diff", "--binary"],
                cwd=self.project_path,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return ""

    def get_changed_files_count(self) -> int:
        """Get the number of changed files in the worker's project path."""
        if not self.project_path or not os.path.isdir(self.project_path):
            return 0

        try:
            output = subprocess.check_output(
                ["git", "--no-pager", "diff", "--name-only"],
                cwd=self.project_path,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return 0

        return len([line for line in output.splitlines() if line.strip()])

    def generate_worker_result(self, execution: AgentExecution, git_diff: str) -> WorkerResult:
        """Parse execution output and git diff to generate a structured WorkerResult."""
        content = execution.final_result or "Task execution completed."
        evidence, test_report = self._collect_evidence(execution)
        artifacts = TaskArtifacts(
            worktree_path=self.worktree_path,
            branch=self.branch_name,
            diff=git_diff,
            test_report=test_report,
            evidence=evidence,
        )

        diff = WorkerResultDiff(
            branch=self.branch_name,
            files_changed=self.get_changed_files_count(),
            patch=git_diff,
        )

        return WorkerResult(
            task_id=self._current_task.id if self._current_task else "unknown",
            worker_id=self.worker_id,
            status="completed" if execution.success else "failed",
            summary=[content],
            evidence=evidence,
            diff=diff,
            artifacts=artifacts,
            risks_or_notes=[],
        )

    def _collect_evidence(self, execution: AgentExecution) -> tuple[WorkerResultEvidence, str]:
        commands: list[str] = []
        outputs: list[str] = []
        test_chunks: list[str] = []

        for step in execution.steps:
            for tool_call, tool_result in self._iter_bash_records(step.tool_calls, step.tool_results):
                command = str(tool_call.arguments.get("command", "")).strip()
                output = self._format_tool_output(tool_result)
                commands.append(command)
                outputs.append(output)
                if self._looks_like_test_command(command):
                    test_chunks.append(self._build_test_chunk(command, tool_result, output))

        evidence = WorkerResultEvidence(commands=commands, outputs=outputs)
        if test_chunks:
            return evidence, "\n\n".join(test_chunks)
        if commands:
            return evidence, "No explicit verification command detected during worker execution."
        return evidence, "Worker did not record any bash command output."

    def _iter_bash_records(
        self,
        tool_calls: list[ToolCall] | None,
        tool_results: list[ToolResult] | None,
    ) -> list[tuple[ToolCall, ToolResult]]:
        if not tool_calls or not tool_results:
            return []

        bash_records: list[tuple[ToolCall, ToolResult]] = []
        for index, tool_call in enumerate(tool_calls):
            normalized_name = tool_call.name.lower().replace("_", "")
            if normalized_name != "bash" or index >= len(tool_results):
                continue
            bash_records.append((tool_call, tool_results[index]))
        return bash_records

    def _format_tool_output(self, tool_result: ToolResult) -> str:
        chunks = [chunk for chunk in [tool_result.result, tool_result.error] if chunk]
        return "\n".join(chunks).strip()

    def _looks_like_test_command(self, command: str) -> bool:
        return bool(
            re.search(
                r"\b(pytest|python\s+-m\s+pytest|python\s+-m\s+unittest|tox|nox|make test|"
                r"npm test|pnpm test|yarn test|go test|cargo test)\b",
                command,
            )
        )

    def _build_test_chunk(self, command: str, tool_result: ToolResult, output: str) -> str:
        status = "PASS" if tool_result.success else "FAIL"
        return f"$ {command}\n[{status}]\n{output}".strip()

    @override
    async def cleanup_mcp_clients(self) -> None:
        """Clean up MCP clients if any."""
        pass
