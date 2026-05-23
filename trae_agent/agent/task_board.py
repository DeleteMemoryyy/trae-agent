import json
import uuid
import datetime
from enum import Enum
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
import threading

class TaskStatus(str, Enum):
    TODO = "todo"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"
    NEEDS_REVIEW = "needs_review"
    DONE = "done"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELED = "canceled"

class TaskArtifacts(BaseModel):
    worktree_path: Optional[str] = None
    branch: Optional[str] = None
    diff: Optional[str] = None
    test_report: Optional[str] = None

class Task(BaseModel):
    id: str = Field(default_factory=lambda: f"T-{uuid.uuid4().hex[:8]}")
    title: str
    description: str
    status: TaskStatus = TaskStatus.TODO
    priority: str = "P1"
    owner: Optional[str] = None
    role: str = "worker"
    tags: List[str] = Field(default_factory=list)
    created_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    updated_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    blocked_by: List[str] = Field(default_factory=list)
    blocks: List[str] = Field(default_factory=list)
    artifacts: TaskArtifacts = Field(default_factory=TaskArtifacts)
    
class WorkerResultDiff(BaseModel):
    type: str = "git"
    base: str = "main"
    branch: str
    files_changed: int = 0

class WorkerResultEvidence(BaseModel):
    commands: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)

class WorkerResult(BaseModel):
    task_id: str
    worker_id: str
    status: str
    summary: List[str]
    evidence: WorkerResultEvidence = Field(default_factory=WorkerResultEvidence)
    diff: WorkerResultDiff
    risks_or_notes: List[str] = Field(default_factory=list)

class TaskBoard:
    def __init__(self):
        self._tasks: Dict[str, Task] = {}
        self._lock = threading.Lock()
        
    def upsert(self, tasks: List[Task]):
        with self._lock:
            for task in tasks:
                task.updated_at = datetime.datetime.utcnow()
                self._tasks[task.id] = task
                self._update_blocked_status()
                
    def _update_blocked_status(self):
        for task in self._tasks.values():
            if task.status in [TaskStatus.TODO, TaskStatus.BLOCKED]:
                is_blocked = False
                for dep_id in task.blocked_by:
                    dep_task = self._tasks.get(dep_id)
                    if not dep_task or dep_task.status != TaskStatus.DONE:
                        is_blocked = True
                        break
                
                if is_blocked and task.status == TaskStatus.TODO:
                    task.status = TaskStatus.BLOCKED
                elif not is_blocked and task.status == TaskStatus.BLOCKED:
                    task.status = TaskStatus.TODO

    def pick_runnable(self, worker_id: str, limit: int = 1) -> List[Task]:
        picked = []
        with self._lock:
            for task in self._tasks.values():
                if len(picked) >= limit:
                    break
                if task.status == TaskStatus.TODO and task.owner is None:
                    # Atomic claim
                    task.owner = worker_id
                    task.status = TaskStatus.CLAIMED
                    task.updated_at = datetime.datetime.utcnow()
                    picked.append(task)
        return picked

    def apply_result(self, result: WorkerResult):
        with self._lock:
            task = self._tasks.get(result.task_id)
            if task:
                task.updated_at = datetime.datetime.utcnow()
                if result.status == "completed":
                    task.status = TaskStatus.NEEDS_REVIEW
                else:
                    task.status = TaskStatus.FAILED
                
                if result.diff:
                    task.artifacts.diff = result.diff.model_dump_json()

    def update_status(self, task_id: str, status: TaskStatus):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = status
                task.updated_at = datetime.datetime.utcnow()
                self._update_blocked_status()

    def all_done(self) -> bool:
        with self._lock:
            if not self._tasks:
                return False
            return all(task.status in [TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.CANCELED] for task in self._tasks.values())
            
    def any_needs_review(self) -> bool:
        with self._lock:
            return any(task.status == TaskStatus.NEEDS_REVIEW for task in self._tasks.values())

    def get_task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            return self._tasks.get(task_id)

    def get_all_tasks(self) -> List[Task]:
        with self._lock:
            return list(self._tasks.values())
