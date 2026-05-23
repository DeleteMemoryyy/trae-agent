# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Coordinator Agent for planning and scheduling tasks."""

import asyncio
from typing import override
import json

from trae_agent.agent.base_agent import BaseAgent
from trae_agent.agent.task_board import TaskBoard, Task, TaskStatus, WorkerResult
from trae_agent.agent.worker import WorkerAgent
from trae_agent.utils.config import TraeAgentConfig
from trae_agent.utils.llm_clients.llm_basics import LLMMessage


class CoordinatorAgent(BaseAgent):
    """Coordinator Agent that plans tasks, assigns them to workers, and synthesizes results."""

    def __init__(
        self,
        agent_config: TraeAgentConfig,
        task_board: TaskBoard,
        docker_config: dict | None = None,
        docker_keep: bool = True,
    ):
        super().__init__(
            agent_config=agent_config, docker_config=docker_config, docker_keep=docker_keep
        )
        self.task_board = task_board
        self.agent_config = agent_config
        self.max_parallel_workers = 1  # For phase 1: serial
        self.extra_args: dict = {}

    @override
    def new_task(
        self,
        task: str,
        extra_args: dict[str, str] | None = None,
        tool_names: list[str] | None = None,
    ):
        self._task = task
        self.extra_args = extra_args or {}
        
        self._initial_messages = []
        self._initial_messages.append(
            LLMMessage(
                role="system",
                content="You are a Coordinator Agent. Your job is to break down the user goal into a list of tasks. "
                "Output ONLY a JSON array of task objects with 'title' and 'description'."
            )
        )
        self._initial_messages.append(LLMMessage(role="user", content=f"Goal: {task}"))

    async def generate_plan_and_tasks(self) -> list[Task]:
        """Use LLM to generate an initial plan and create tasks."""
        llm_response = self._llm_client.chat(self._initial_messages, self._model_config, [])
        content = llm_response.content or "[]"
        
        # Simple fallback/mocking if parsing fails
        tasks = []
        try:
            # Attempt to parse JSON from response
            import re
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                for item in parsed:
                    tasks.append(Task(title=item.get("title", "Task"), description=item.get("description", "")))
            else:
                raise ValueError("No JSON array found")
        except Exception:
            # Fallback to single task representing the whole goal
            tasks.append(Task(title="Implement goal", description=self._task))
            
        return tasks

    def _merge_gate(self, task: Task) -> bool:
        """Merge Gate: Validates if the task's artifacts meet the requirements before merging."""
        # Simulated Merge Gate
        # In a real implementation, we would run tests/linting on the worker's branch/worktree
        import subprocess
        
        # Check if there is evidence
        if not task.artifacts or not task.artifacts.diff:
            return False
            
        # Example validation: running pytest (mocked here)
        # result = subprocess.run(["pytest"], cwd=task.artifacts.worktree_path)
        # return result.returncode == 0
        
        return True # For demonstration, assume passed

    @override
    async def execute_task(self):
        """Execute the multi-agent loop."""
        import time
        start_time = time.time()
        
        # 1. Plan to tasks
        tasks = await self.generate_plan_and_tasks()
        self.task_board.upsert(tasks)
        
        self.max_parallel_workers = 3  # Set parallel workers limit

        # 2. Coordinator loop
        while not self.task_board.all_done():
            runnable_tasks = self.task_board.pick_runnable(
                worker_id="coordinator", # Used as a lock mechanism
                limit=self.max_parallel_workers
            )
            
            if runnable_tasks:
                worker_tasks = []
                for i, task in enumerate(runnable_tasks):
                    worker_id = f"worker-{i+1}"
                    task.owner = worker_id # Real owner
                    
                    worker = WorkerAgent(
                        agent_config=self.agent_config,
                        worker_id=worker_id,
                        docker_config=self.docker_config,
                        docker_keep=self.docker_keep
                    )
                    
                    # Apply budget configuration
                    worker.budget = {
                        "max_wall_time": 300, # 5 minutes
                        "max_tokens": 10000,
                        "max_tool_calls": 20
                    }
                    
                    worker.assign_task(task, self.extra_args)
                    worker_tasks.append(self._run_worker_task(worker))
                    
                # Run workers in parallel
                await asyncio.gather(*worker_tasks)
                
            # Synthesize Phase (Merge Gate Simulation)
            if self.task_board.any_needs_review():
                for t in self.task_board.get_all_tasks():
                    if t.status == TaskStatus.NEEDS_REVIEW:
                        if self._merge_gate(t):
                            self.task_board.update_status(t.id, TaskStatus.DONE)
                        else:
                            self.task_board.update_status(t.id, TaskStatus.FAILED)
                        
            # Check for timeout or budget (simplified)
            if time.time() - start_time > 600:
                # Fallback to degradation or fail fast
                for t in self.task_board.get_all_tasks():
                    if t.status not in [TaskStatus.DONE, TaskStatus.FAILED]:
                        self.task_board.update_status(t.id, TaskStatus.FAILED)
                break
                
            await asyncio.sleep(1)
            
        # Synthesize final answer
        final_summary = "Multi-Agent Execution Completed.\nTasks Done:\n"
        for t in self.task_board.get_all_tasks():
            final_summary += f"- {t.title}: {t.status.value}\n"
            
        from trae_agent.agent.agent_basics import AgentExecution, AgentState
        execution_result = AgentExecution(task=self._task, steps=[])
        execution_result.success = True
        execution_result.final_result = final_summary
        execution_result.agent_state = AgentState.COMPLETED
        return execution_result

    async def _run_worker_task(self, worker: WorkerAgent):
        """Execute a worker and collect its result."""
        try:
            execution = await worker.execute_task()
            last_response = execution.steps[-1].llm_response if execution.steps else None
            git_diff = "" # Simulated git diff
            worker_result = worker.generate_worker_result(last_response, git_diff)
            self.task_board.apply_result(worker_result)
        finally:
            # Always clean up the worktree
            worker.cleanup_worktree()

    @override
    async def cleanup_mcp_clients(self) -> None:
        pass
