import datetime
import threading
import uuid
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


class TaskStatus(str, Enum):
    TODO = "todo"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"
    NEEDS_REVIEW = "needs_review"
    DONE = "done"
    BLOCKED = "blocked"
    FAILED = "failed"
    CANCELED = "canceled"

class WorkerResultEvidence(BaseModel):
    commands: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)


class TaskArtifacts(BaseModel):
    worktree_path: Optional[str] = None
    branch: Optional[str] = None
    diff: Optional[str] = None
    test_report: Optional[str] = None
    evidence: Optional[WorkerResultEvidence] = None


class Task(BaseModel):
    id: str = Field(default_factory=lambda: f"T-{uuid.uuid4().hex[:8]}")
    title: str
    description: str
    status: TaskStatus = TaskStatus.TODO
    priority: str = "P1"
    owner: Optional[str] = None
    role: str = "worker"
    tags: List[str] = Field(default_factory=list)
    created_at: datetime.datetime = Field(default_factory=utc_now)
    updated_at: datetime.datetime = Field(default_factory=utc_now)
    blocked_by: List[str] = Field(default_factory=list)
    blocks: List[str] = Field(default_factory=list)
    artifacts: TaskArtifacts = Field(default_factory=TaskArtifacts)


class WorkerResultDiff(BaseModel):
    type: str = "git"
    base: str = "main"
    branch: Optional[str] = None
    files_changed: int = 0
    patch: Optional[str] = None

class WorkerResult(BaseModel):
    task_id: str
    worker_id: str
    status: str
    summary: List[str]
    evidence: WorkerResultEvidence = Field(default_factory=WorkerResultEvidence)
    diff: WorkerResultDiff
    artifacts: TaskArtifacts = Field(default_factory=TaskArtifacts)
    risks_or_notes: List[str] = Field(default_factory=list)

class TaskBoard:
    def __init__(self):
        self._tasks: Dict[str, Task] = {}
        self._lock = threading.Lock()
        
    def upsert(self, tasks: List[Task]):
        with self._lock:
            for task in tasks:
                task.updated_at = utc_now()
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
                    task.updated_at = utc_now()
                    picked.append(task)
        return picked

    def apply_result(self, result: WorkerResult):
        with self._lock:
            task = self._tasks.get(result.task_id)
            if task:
                task.updated_at = utc_now()
                task.owner = result.worker_id
                if result.status == "completed":
                    task.status = TaskStatus.NEEDS_REVIEW
                else:
                    task.status = TaskStatus.FAILED

                self._merge_artifacts(task, result.artifacts)
                if result.diff.branch:
                    task.artifacts.branch = result.diff.branch
                if result.diff.patch:
                    task.artifacts.diff = result.diff.patch
                if result.evidence.commands or result.evidence.outputs:
                    task.artifacts.evidence = result.evidence

    def update_artifacts(self, task_id: str, artifacts: TaskArtifacts):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                self._merge_artifacts(task, artifacts)
                task.updated_at = utc_now()

    def update_status(self, task_id: str, status: TaskStatus):
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = status
                task.updated_at = utc_now()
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

    def _merge_artifacts(self, task: Task, artifacts: TaskArtifacts):
        for field_name, value in artifacts.model_dump(exclude_none=True).items():
            if field_name == "evidence":
                task.artifacts.evidence = WorkerResultEvidence(**value)
            else:
                setattr(task.artifacts, field_name, value)
