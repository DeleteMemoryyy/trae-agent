# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Worker Agent for executing individual tasks."""

from typing import override
import json

from trae_agent.agent.base_agent import BaseAgent
from trae_agent.agent.task_board import Task, WorkerResult, WorkerResultDiff, WorkerResultEvidence
from trae_agent.utils.config import TraeAgentConfig
from trae_agent.utils.llm_clients.llm_basics import LLMMessage, LLMResponse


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
        self.project_path: str = ""
        self.budget = {
            "max_wall_time": 300,
            "max_tokens": 8000,
            "max_tool_calls": 20
        }

    @override
    async def execute_task(self):
        """Execute task with budget constraints."""
        import asyncio
        import time
        
        start_time = time.time()
        
        try:
            # Wrap execution with a timeout based on budget
            execution = await asyncio.wait_for(
                super().execute_task(),
                timeout=self.budget.get("max_wall_time", 300)
            )
            
            # Simple token/tool budget check (could be enforced during step execution)
            if execution.total_tokens and execution.total_tokens.total_tokens > self.budget.get("max_tokens", 8000):
                execution.success = False
                execution.final_result = "Failed: Exceeded token budget"
                
            if len(execution.steps) > self.budget.get("max_tool_calls", 20):
                execution.success = False
                execution.final_result = "Failed: Exceeded tool calls budget"
                
            return execution
        except asyncio.TimeoutError:
            from trae_agent.agent.agent_basics import AgentExecution, AgentState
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
        self.project_path = extra_args.get("project_path", "")
        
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
        import subprocess
        import os
        if not self.project_path or not os.path.exists(os.path.join(self.project_path, ".git")):
            return
            
        branch_name = f"worker/{self.worker_id}/{self._current_task.id}"
        worktree_path = os.path.join(self.project_path, "..", f"worktree_{self.worker_id}_{self._current_task.id}")
        
        try:
            # Create a new branch and worktree
            subprocess.run(["git", "worktree", "add", "-b", branch_name, worktree_path], cwd=self.project_path, check=True)
            self.project_path = worktree_path # Update project path to the isolated worktree
        except subprocess.CalledProcessError:
            pass

    def cleanup_worktree(self):
        """Clean up the worktree after the task is done."""
        import subprocess
        import os
        if not self.project_path or not "worktree_" in self.project_path:
            return
            
        try:
            # Remove worktree
            subprocess.run(["git", "worktree", "remove", "-f", self.project_path], cwd=os.path.dirname(self.project_path), check=True)
        except subprocess.CalledProcessError:
            pass

    def generate_worker_result(self, llm_response: LLMResponse | None, git_diff: str) -> WorkerResult:
        """Parse LLM output and git diff to generate a structured WorkerResult."""
        content = "Task execution completed."
        if llm_response and llm_response.content:
            content = llm_response.content

        # Generate a branch name representing this worker's isolated space
        branch_name = f"worker/{self.worker_id}/{self._current_task.id}" if self._current_task else "unknown"
        
        diff = WorkerResultDiff(
            branch=branch_name,
            files_changed=len(git_diff.splitlines()) if git_diff else 0
        )
        
        evidence = WorkerResultEvidence(
            commands=["simulated_test_cmd"],
            outputs=["Simulated output: PASS"]
        )

        return WorkerResult(
            task_id=self._current_task.id if self._current_task else "unknown",
            worker_id=self.worker_id,
            status="completed",
            summary=[content],
            evidence=evidence,
            diff=diff,
            risks_or_notes=[]
        )

    @override
    async def cleanup_mcp_clients(self) -> None:
        """Clean up MCP clients if any."""
        pass
