import os
import shlex
import shutil
import subprocess
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from threading import Lock, RLock
from typing import Callable
from uuid import uuid4

from trae_agent.utils.llm_clients.llm_basics import LLMMessage


class AgentRole(StrEnum):
    COORDINATOR = "coordinator"
    LEAD = "lead"
    WORKER = "worker"
    REVIEWER = "reviewer"


class TaskType(StrEnum):
    IMPLEMENTATION = "implementation"
    RESEARCH = "research"
    VALIDATION = "validation"
    DOCUMENTATION = "documentation"


class TaskStatus(StrEnum):
    TODO = "todo"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    NEEDS_REVIEW = "needs_review"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"


class TaskEventType(StrEnum):
    CREATED = "created"
    READY = "ready"
    CLAIMED = "claimed"
    STARTED = "started"
    HEARTBEAT = "heartbeat"
    CLARIFICATION_REQUESTED = "clarification_requested"
    CLARIFICATION_RESOLVED = "clarification_resolved"
    CANCELLATION_REQUESTED = "cancellation_requested"
    CANCELLATION_ACKNOWLEDGED = "cancellation_acknowledged"
    NEEDS_REVIEW = "needs_review"
    VERIFIED = "verified"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    DEGRADED = "degraded"


class WorkerResultStatus(StrEnum):
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"
    CANCELED = "canceled"
    NEEDS_CLARIFICATION = "needs_clarification"


class BusMessageType(StrEnum):
    HEARTBEAT = "heartbeat"
    CLARIFICATION_REQUEST = "clarification_request"
    CLARIFICATION_RESPONSE = "clarification_response"
    CANCELLATION_REQUEST = "cancellation_request"
    CANCELLATION_ACKNOWLEDGEMENT = "cancellation_acknowledgement"


class IsolationStrategy(StrEnum):
    NONE = "none"
    GIT_WORKTREE = "git_worktree"
    GIT_BRANCH = "git_branch"
    DIRECTORY_SANDBOX = "directory_sandbox"
    PATCH = "patch"


@dataclass(slots=True)
class CommandExecutionResult:
    command: str
    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass(slots=True)
class IsolatedWorkspace:
    strategy: IsolationStrategy
    original_path: str
    workspace_path: str
    branch_name: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    _cleanup_callbacks: list[Callable[[], None]] = field(
        default_factory=list,
        repr=False,
    )

    @property
    def uses_patch_delivery(self) -> bool:
        return self.strategy in {
            IsolationStrategy.DIRECTORY_SANDBOX,
            IsolationStrategy.PATCH,
        }

    def add_cleanup(self, callback: Callable[[], None]) -> None:
        self._cleanup_callbacks.append(callback)

    def cleanup(self) -> None:
        for callback in reversed(self._cleanup_callbacks):
            try:
                callback()
            except Exception:
                continue
        self._cleanup_callbacks.clear()


@dataclass(slots=True)
class MergeGateCheck:
    name: str
    command: str
    status: str
    stdout: str = ""
    stderr: str = ""


@dataclass(slots=True)
class MergeGateReport:
    passed: bool
    summary: str
    checks: list[MergeGateCheck] = field(default_factory=list)
    skipped_reason: str | None = None
    workspace_path: str | None = None

    def render(self) -> str:
        lines = [self.summary]
        if self.skipped_reason:
            lines.append(f"skip_reason={self.skipped_reason}")
        if self.workspace_path:
            lines.append(f"workspace={self.workspace_path}")
        for check in self.checks:
            lines.append(f"[{check.status}] {check.name}: {check.command}")
            if check.stdout.strip():
                lines.append(f"stdout: {check.stdout.strip()}")
            if check.stderr.strip():
                lines.append(f"stderr: {check.stderr.strip()}")
        return "\n".join(lines)


class WorkspaceIsolationManager:
    def __init__(
        self,
        *,
        command_runner: Callable[[str, str | None, str | None], CommandExecutionResult] | None = None,
    ) -> None:
        self._command_runner = command_runner or self._run_command

    def prepare_workspace(
        self,
        *,
        source_path: str,
        worker_id: str,
        task_id: str,
        strategy: IsolationStrategy,
        fallback_strategy: IsolationStrategy,
    ) -> IsolatedWorkspace:
        if not source_path or not os.path.isdir(source_path):
            return IsolatedWorkspace(
                strategy=IsolationStrategy.NONE,
                original_path=source_path,
                workspace_path=source_path,
            )

        for candidate in self._candidate_strategies(strategy, fallback_strategy):
            try:
                if candidate is IsolationStrategy.GIT_WORKTREE:
                    return self._create_git_worktree(
                        source_path=source_path,
                        worker_id=worker_id,
                        task_id=task_id,
                    )
                if candidate in {
                    IsolationStrategy.DIRECTORY_SANDBOX,
                    IsolationStrategy.PATCH,
                }:
                    return self._create_directory_sandbox(
                        source_path=source_path,
                        worker_id=worker_id,
                        task_id=task_id,
                        strategy=candidate,
                    )
                if candidate is IsolationStrategy.NONE:
                    break
            except RuntimeError:
                continue

        return IsolatedWorkspace(
            strategy=IsolationStrategy.NONE,
            original_path=source_path,
            workspace_path=source_path,
        )

    def capture_diff(self, workspace: IsolatedWorkspace) -> str:
        if not workspace.workspace_path or not os.path.isdir(workspace.workspace_path):
            return ""
        if not self._is_git_repo(workspace.workspace_path):
            return ""
        result = self._command_runner(
            "git --no-pager diff --binary",
            workspace.workspace_path,
            None,
        )
        if result.returncode not in {0, 1}:
            return ""
        return result.stdout

    def create_gate_workspace(
        self,
        *,
        source_path: str,
        task_id: str,
        patch: str,
    ) -> IsolatedWorkspace:
        workspace = self._create_directory_sandbox(
            source_path=source_path,
            worker_id="merge-gate",
            task_id=task_id,
            strategy=IsolationStrategy.PATCH,
        )
        if not patch.strip():
            return workspace
        result = self._command_runner(
            "git apply --binary --whitespace=nowarn -",
            workspace.workspace_path,
            patch,
        )
        if result.returncode != 0:
            workspace.cleanup()
            raise RuntimeError(result.stderr or "failed to apply patch for merge gate")
        return workspace

    def _candidate_strategies(
        self,
        strategy: IsolationStrategy,
        fallback_strategy: IsolationStrategy,
    ) -> list[IsolationStrategy]:
        candidates = [strategy]
        if fallback_strategy not in candidates:
            candidates.append(fallback_strategy)
        if IsolationStrategy.NONE not in candidates:
            candidates.append(IsolationStrategy.NONE)
        return candidates

    def _create_git_worktree(
        self,
        *,
        source_path: str,
        worker_id: str,
        task_id: str,
    ) -> IsolatedWorkspace:
        if not self._is_git_repo(source_path):
            raise RuntimeError("source path is not a git repository")

        temp_dir = tempfile.mkdtemp(prefix="trae-agent-worktree-")
        workspace_path = os.path.join(temp_dir, "workspace")
        branch_name = self._build_branch_name(worker_id=worker_id, task_id=task_id)
        result = self._command_runner(
            f"git -C {self._quote(source_path)} worktree add -b {branch_name} {self._quote(workspace_path)} HEAD",
            None,
            None,
        )
        if result.returncode != 0:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise RuntimeError(result.stderr or "failed to create git worktree")

        workspace = IsolatedWorkspace(
            strategy=IsolationStrategy.GIT_WORKTREE,
            original_path=source_path,
            workspace_path=workspace_path,
            branch_name=branch_name,
            metadata={"delivery": "worktree"},
        )
        workspace.add_cleanup(
            lambda: self._command_runner(
                f"git -C {self._quote(source_path)} worktree remove --force {self._quote(workspace_path)}",
                None,
                None,
            )
        )
        workspace.add_cleanup(
            lambda: self._command_runner(
                f"git -C {self._quote(source_path)} branch -D {branch_name}",
                None,
                None,
            )
        )
        workspace.add_cleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        return workspace

    def _create_directory_sandbox(
        self,
        *,
        source_path: str,
        worker_id: str,
        task_id: str,
        strategy: IsolationStrategy,
    ) -> IsolatedWorkspace:
        temp_dir = tempfile.mkdtemp(prefix=f"trae-agent-{worker_id}-{task_id}-")
        workspace_path = os.path.join(temp_dir, "workspace")
        shutil.copytree(
            source_path,
            workspace_path,
            ignore=shutil.ignore_patterns(".git", ".pytest_cache", "__pycache__"),
        )
        self._initialize_sandbox_repo(workspace_path)
        workspace = IsolatedWorkspace(
            strategy=strategy,
            original_path=source_path,
            workspace_path=workspace_path,
            metadata={"delivery": "patch"},
        )
        workspace.add_cleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        return workspace

    def _initialize_sandbox_repo(self, workspace_path: str) -> None:
        commands = [
            "git init",
            "git config user.email trae-agent@example.invalid",
            "git config user.name trae-agent",
            "git add -A",
            'git commit --allow-empty -qm "baseline"',
        ]
        for command in commands:
            result = self._command_runner(command, workspace_path)
            if result.returncode != 0:
                raise RuntimeError(result.stderr or f"failed to initialize sandbox repo: {command}")

    def _is_git_repo(self, path: str) -> bool:
        result = self._command_runner("git rev-parse --is-inside-work-tree", path, None)
        return result.returncode == 0

    def _build_branch_name(self, *, worker_id: str, task_id: str) -> str:
        raw_name = f"trae-{worker_id}-{task_id}-{uuid4().hex[:8]}".lower()
        sanitized = [
            character if character.isalnum() or character in {"-", "/"} else "-"
            for character in raw_name
        ]
        return "".join(sanitized)

    @staticmethod
    def _quote(value: str) -> str:
        return shlex.quote(value)

    @staticmethod
    def _run_command(
        command: str,
        cwd: str | None = None,
        stdin: str | None = None,
    ) -> CommandExecutionResult:
        process = subprocess.run(
            command,
            cwd=cwd,
            shell=True,
            text=True,
            capture_output=True,
            input=stdin,
        )
        return CommandExecutionResult(
            command=command,
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
        )


class MergeGate:
    def __init__(
        self,
        *,
        command_runner: Callable[[str, str | None, str | None], CommandExecutionResult] | None = None,
        isolation_manager: WorkspaceIsolationManager | None = None,
    ) -> None:
        self._command_runner = command_runner or WorkspaceIsolationManager._run_command
        self._isolation_manager = isolation_manager or WorkspaceIsolationManager(
            command_runner=self._command_runner
        )

    def verify(
        self,
        *,
        task: "Task",
        source_path: str,
        worker_result: "WorkerResult",
        workspace: IsolatedWorkspace | None = None,
    ) -> MergeGateReport:
        if task.task_type is TaskType.DOCUMENTATION:
            return MergeGateReport(
                passed=True,
                summary="Merge gate skipped for documentation-only task.",
                skipped_reason="documentation_only",
            )
        if not worker_result.diff or not worker_result.diff.strip():
            return MergeGateReport(
                passed=True,
                summary="Merge gate skipped because there are no code changes.",
                skipped_reason="no_code_changes",
            )

        gate_workspace: IsolatedWorkspace | None = None
        workspace_path = workspace.workspace_path if workspace else source_path
        try:
            if workspace is not None and workspace.uses_patch_delivery:
                gate_workspace = self._isolation_manager.create_gate_workspace(
                    source_path=source_path,
                    task_id=task.task_id,
                    patch=worker_result.diff,
                )
                workspace_path = gate_workspace.workspace_path

            commands = self._discover_commands(workspace_path)
            if not commands:
                return MergeGateReport(
                    passed=False,
                    summary="Merge gate could not find an effective verification command.",
                    workspace_path=workspace_path,
                )

            checks: list[MergeGateCheck] = []
            effective_checks = 0
            for name, command in commands:
                result = self._command_runner(command, workspace_path, None)
                status = "passed" if result.returncode == 0 else "failed"
                checks.append(
                    MergeGateCheck(
                        name=name,
                        command=command,
                        status=status,
                        stdout=result.stdout,
                        stderr=result.stderr,
                    )
                )
                effective_checks += 1
                if result.returncode != 0:
                    return MergeGateReport(
                        passed=False,
                        summary=f"Merge gate failed on {name}.",
                        checks=checks,
                        workspace_path=workspace_path,
                    )

            if effective_checks == 0:
                return MergeGateReport(
                    passed=False,
                    summary="Merge gate did not execute any effective verification.",
                    checks=checks,
                    workspace_path=workspace_path,
                )

            return MergeGateReport(
                passed=True,
                summary="Merge gate passed.",
                checks=checks,
                workspace_path=workspace_path,
            )
        finally:
            if gate_workspace is not None:
                gate_workspace.cleanup()

    def _discover_commands(self, workspace_path: str) -> list[tuple[str, str]]:
        commands: list[tuple[str, str]] = []
        if os.path.isdir(os.path.join(workspace_path, "tests")) or any(
            name.startswith("test_") and name.endswith(".py")
            for name in os.listdir(workspace_path)
        ):
            commands.append(("tests", "pytest"))

        pyproject_path = os.path.join(workspace_path, "pyproject.toml")
        if os.path.isfile(pyproject_path):
            try:
                with open(pyproject_path, encoding="utf-8") as file:
                    pyproject = file.read()
            except OSError:
                pyproject = ""
            if "ruff" in pyproject:
                commands.append(("lint", "python -m ruff check ."))
            if "mypy" in pyproject:
                commands.append(("typecheck", "python -m mypy ."))

        if os.path.isfile(os.path.join(workspace_path, "mypy.ini")):
            commands.append(("typecheck", "python -m mypy ."))

        deduplicated: list[tuple[str, str]] = []
        seen_commands: set[str] = set()
        for check in commands:
            if check[1] in seen_commands:
                continue
            deduplicated.append(check)
            seen_commands.add(check[1])
        return deduplicated


@dataclass(slots=True)
class WorkerBudget:
    max_tokens: int | None = None
    max_tool_calls: int | None = None
    max_wall_time_seconds: int | None = None
    max_files_touched: int | None = None

    def has_any_limit(self) -> bool:
        return any(
            limit is not None
            for limit in (
                self.max_tokens,
                self.max_tool_calls,
                self.max_wall_time_seconds,
                self.max_files_touched,
            )
        )

    def first_exceeded_limit(self, usage: "WorkerBudgetUsage") -> tuple[str, str] | None:
        checks = [
            ("max_tokens", self.max_tokens, usage.total_tokens, "tokens"),
            ("max_tool_calls", self.max_tool_calls, usage.tool_calls, "tool_calls"),
            (
                "max_wall_time_seconds",
                self.max_wall_time_seconds,
                int(usage.wall_time_seconds),
                "wall_time_seconds",
            ),
            ("max_files_touched", self.max_files_touched, usage.files_touched, "files_touched"),
        ]
        for limit_name, limit, actual, usage_name in checks:
            if limit is None:
                continue
            if actual > limit:
                return (
                    limit_name,
                    f"{usage_name} exceeded budget: actual={actual}, limit={limit}",
                )
        return None


@dataclass(slots=True)
class WorkerBudgetUsage:
    total_tokens: int = 0
    tool_calls: int = 0
    wall_time_seconds: float = 0.0
    files_touched: int = 0

    def to_metadata(self) -> dict[str, str]:
        return {
            "total_tokens": str(self.total_tokens),
            "tool_calls": str(self.tool_calls),
            "wall_time_seconds": f"{self.wall_time_seconds:.3f}",
            "files_touched": str(self.files_touched),
        }


@dataclass(slots=True)
class RolePermission:
    role: AgentRole
    allowed_tools: list[str] = field(default_factory=list)
    can_write_workspace: bool = False
    can_run_verification: bool = False
    can_delegate: bool = False
    can_request_clarification: bool = True

    def allows_tool(self, tool_name: str) -> bool:
        normalized_tool_name = _normalize_tool_name(tool_name)
        return "*" in self.allowed_tools or normalized_tool_name in {
            _normalize_tool_name(name) for name in self.allowed_tools
        }

    def filter_tool_names(self, tool_names: list[str]) -> list[str]:
        return [tool_name for tool_name in tool_names if self.allows_tool(tool_name)]

    @classmethod
    def least_privilege(
        cls,
        role: AgentRole,
        *,
        task_type: TaskType | None = None,
    ) -> "RolePermission":
        if role is AgentRole.COORDINATOR:
            return cls(
                role=role,
                allowed_tools=["task_done", "sequentialthinking"],
                can_delegate=True,
                can_request_clarification=True,
            )
        if role is AgentRole.REVIEWER:
            return cls(
                role=role,
                allowed_tools=["bash", "task_done"],
                can_run_verification=True,
            )
        if task_type is TaskType.RESEARCH:
            return cls(
                role=role,
                allowed_tools=["bash", "sequentialthinking", "task_done"],
                can_request_clarification=True,
            )
        if task_type is TaskType.DOCUMENTATION:
            return cls(
                role=role,
                allowed_tools=[
                    "bash",
                    "str_replace_based_edit_tool",
                    "task_done",
                ],
                can_write_workspace=True,
                can_request_clarification=True,
            )
        return cls(
            role=role,
            allowed_tools=[
                "bash",
                "str_replace_based_edit_tool",
                "json_edit_tool",
                "task_done",
            ],
            can_write_workspace=True,
            can_run_verification=task_type is TaskType.VALIDATION,
            can_request_clarification=True,
        )


@dataclass(slots=True)
class TaskArtifact:
    kind: str
    uri: str
    description: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class Task:
    task_id: str
    title: str
    description: str
    role: AgentRole = AgentRole.WORKER
    task_type: TaskType = TaskType.IMPLEMENTATION
    status: TaskStatus = TaskStatus.TODO
    blocked_by: list[str] = field(default_factory=list)
    concurrent_safe: bool = True
    workspace_scope: list[str] = field(default_factory=list)
    budget: WorkerBudget | None = None
    required_permission: RolePermission | None = None
    assigned_worker_id: str | None = None
    summary: str | None = None
    artifacts: list[TaskArtifact] = field(default_factory=list)


@dataclass(slots=True)
class TaskEvent:
    event_type: TaskEventType
    trace_id: str
    task_id: str
    worker_id: str | None = None
    from_status: TaskStatus | None = None
    to_status: TaskStatus | None = None
    message: str | None = None
    timestamp: float | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class WorkerResult:
    task_id: str
    worker_id: str
    status: WorkerResultStatus
    summary: str
    evidence: list[str] = field(default_factory=list)
    diff: str | None = None
    risks_or_notes: list[str] = field(default_factory=list)
    artifacts: list[TaskArtifact] = field(default_factory=list)
    verification_report: str | None = None
    budget_usage: WorkerBudgetUsage | None = None
    failure_reason: str | None = None

    def is_terminal(self) -> bool:
        return self.status in {
            WorkerResultStatus.COMPLETED,
            WorkerResultStatus.NEEDS_REVIEW,
            WorkerResultStatus.FAILED,
            WorkerResultStatus.CANCELED,
        }

    def validate(self) -> None:
        if not self.task_id:
            raise ValueError("task_id is required")
        if not self.worker_id:
            raise ValueError("worker_id is required")
        if not self.summary.strip():
            raise ValueError("summary is required")
        if not self.evidence:
            raise ValueError("evidence is required")
        if self.diff is None:
            raise ValueError("diff is required")

    def to_payload(self) -> dict[str, object]:
        self.validate()
        return {
            "task_id": self.task_id,
            "worker_id": self.worker_id,
            "status": self.status.value,
            "summary": self.summary,
            "evidence": list(self.evidence),
            "diff": self.diff,
            "risks_or_notes": list(self.risks_or_notes),
            "artifacts": list(self.artifacts),
            "verification_report": self.verification_report,
            "budget_usage": self.budget_usage,
            "failure_reason": self.failure_reason,
        }


@dataclass(slots=True)
class WorkerContext:
    trace_id: str
    task_id: str
    worker_id: str
    role: AgentRole
    allowed_tools: list[str] = field(default_factory=list)
    can_write_workspace: bool = False
    can_run_verification: bool = False
    can_delegate: bool = False
    can_request_clarification: bool = True
    messages: list[LLMMessage] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)

    def allows_tool(self, tool_name: str) -> bool:
        return _normalize_tool_name(tool_name) in {
            _normalize_tool_name(name) for name in self.allowed_tools
        }


@dataclass(slots=True)
class WorkerMessage:
    message_id: str
    trace_id: str
    task_id: str
    worker_id: str | None
    message_type: BusMessageType
    payload: dict[str, object] = field(default_factory=dict)
    reply_to: str | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class WorkerContextFactory:
    trace_id: str

    def build_context(
        self,
        *,
        task: Task,
        worker_id: str,
        initial_messages: list[LLMMessage],
        available_tool_names: list[str],
    ) -> WorkerContext:
        permission = task.required_permission or RolePermission.least_privilege(
            task.role,
            task_type=task.task_type,
        )
        task.required_permission = permission
        scoped_messages = deepcopy(initial_messages)
        scoped_messages.append(
            LLMMessage(
                role="user",
                content=(
                    f"[Worker task]\n"
                    f"task_id={task.task_id}\n"
                    f"title={task.title}\n"
                    f"description={task.description}"
                ),
            )
        )
        return WorkerContext(
            trace_id=self.trace_id,
            task_id=task.task_id,
            worker_id=worker_id,
            role=task.role,
            allowed_tools=permission.filter_tool_names(available_tool_names),
            can_write_workspace=permission.can_write_workspace,
            can_run_verification=permission.can_run_verification,
            can_delegate=permission.can_delegate,
            can_request_clarification=permission.can_request_clarification,
            messages=scoped_messages,
            metadata={"task_type": task.task_type.value},
        )


@dataclass(slots=True)
class MessageBus:
    trace_id: str
    _messages: list[WorkerMessage] = field(default_factory=list, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def publish(
        self,
        *,
        task_id: str,
        message_type: BusMessageType,
        worker_id: str | None = None,
        payload: dict[str, object] | None = None,
        reply_to: str | None = None,
    ) -> WorkerMessage:
        message = WorkerMessage(
            message_id=str(uuid4()),
            trace_id=self.trace_id,
            task_id=task_id,
            worker_id=worker_id,
            message_type=message_type,
            payload=dict(payload or {}),
            reply_to=reply_to,
        )
        with self._lock:
            self._messages.append(message)
        return message

    def list_messages(
        self,
        *,
        task_id: str | None = None,
        worker_id: str | None = None,
        message_type: BusMessageType | None = None,
    ) -> list[WorkerMessage]:
        with self._lock:
            messages = list(self._messages)
        if task_id is not None:
            messages = [message for message in messages if message.task_id == task_id]
        if worker_id is not None:
            messages = [message for message in messages if message.worker_id == worker_id]
        if message_type is not None:
            messages = [message for message in messages if message.message_type is message_type]
        return messages

    def heartbeat(
        self,
        *,
        task_id: str,
        worker_id: str,
        step_number: int,
        status: str,
    ) -> WorkerMessage:
        return self.publish(
            task_id=task_id,
            worker_id=worker_id,
            message_type=BusMessageType.HEARTBEAT,
            payload={"step_number": step_number, "status": status},
        )

    def request_clarification(
        self,
        *,
        task_id: str,
        worker_id: str,
        question: str,
    ) -> WorkerMessage:
        return self.publish(
            task_id=task_id,
            worker_id=worker_id,
            message_type=BusMessageType.CLARIFICATION_REQUEST,
            payload={"question": question},
        )

    def resolve_clarification(
        self,
        *,
        task_id: str,
        worker_id: str | None,
        request_message_id: str,
        answer: str,
    ) -> WorkerMessage:
        return self.publish(
            task_id=task_id,
            worker_id=worker_id,
            message_type=BusMessageType.CLARIFICATION_RESPONSE,
            payload={"answer": answer},
            reply_to=request_message_id,
        )

    def request_cancellation(
        self,
        *,
        task_id: str,
        reason: str,
        worker_id: str | None = None,
    ) -> WorkerMessage:
        return self.publish(
            task_id=task_id,
            worker_id=worker_id,
            message_type=BusMessageType.CANCELLATION_REQUEST,
            payload={"reason": reason},
        )

    def acknowledge_cancellation(
        self,
        *,
        task_id: str,
        worker_id: str,
        request_message_id: str,
        reason: str | None = None,
    ) -> WorkerMessage:
        payload: dict[str, object] = {}
        if reason is not None:
            payload["reason"] = reason
        return self.publish(
            task_id=task_id,
            worker_id=worker_id,
            message_type=BusMessageType.CANCELLATION_ACKNOWLEDGEMENT,
            payload=payload,
            reply_to=request_message_id,
        )

    def has_pending_cancellation(self, *, task_id: str) -> bool:
        cancellation_requests = self.list_messages(
            task_id=task_id,
            message_type=BusMessageType.CANCELLATION_REQUEST,
        )
        cancellation_acknowledgements = {
            message.reply_to
            for message in self.list_messages(
                task_id=task_id,
                message_type=BusMessageType.CANCELLATION_ACKNOWLEDGEMENT,
            )
            if message.reply_to is not None
        }
        return any(
            message.message_id not in cancellation_acknowledgements
            for message in cancellation_requests
        )


STATUS_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.TODO: frozenset(
        {
            TaskStatus.CLAIMED,
            TaskStatus.BLOCKED,
            TaskStatus.CANCELED,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.CLAIMED: frozenset(
        {
            TaskStatus.TODO,
            TaskStatus.IN_PROGRESS,
            TaskStatus.CANCELED,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.IN_PROGRESS: frozenset(
        {
            TaskStatus.NEEDS_REVIEW,
            TaskStatus.DONE,
            TaskStatus.CANCELED,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.BLOCKED: frozenset(
        {
            TaskStatus.TODO,
            TaskStatus.CLAIMED,
            TaskStatus.CANCELED,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.NEEDS_REVIEW: frozenset(
        {
            TaskStatus.IN_PROGRESS,
            TaskStatus.DONE,
            TaskStatus.CANCELED,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.DONE: frozenset(),
    TaskStatus.FAILED: frozenset(),
    TaskStatus.CANCELED: frozenset(),
}

STATUS_TO_EVENT: dict[TaskStatus, TaskEventType] = {
    TaskStatus.CLAIMED: TaskEventType.CLAIMED,
    TaskStatus.IN_PROGRESS: TaskEventType.STARTED,
    TaskStatus.NEEDS_REVIEW: TaskEventType.NEEDS_REVIEW,
    TaskStatus.DONE: TaskEventType.COMPLETED,
    TaskStatus.FAILED: TaskEventType.FAILED,
    TaskStatus.CANCELED: TaskEventType.CANCELED,
}

ACTIVE_TASK_STATUSES = frozenset({TaskStatus.CLAIMED, TaskStatus.IN_PROGRESS})
TERMINAL_TASK_STATUSES = frozenset(
    {TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.CANCELED}
)


def _normalize_tool_name(name: str) -> str:
    return name.lower().replace("_", "")


@dataclass(slots=True)
class TaskBoard:
    trace_id: str
    tasks: dict[str, Task] = field(default_factory=dict)
    events: list[TaskEvent] = field(default_factory=list)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        existing_tasks = list(self.tasks.values())
        self.tasks = {}
        for task in existing_tasks:
            self.add_task(task)

    def add_task(self, task: Task) -> Task:
        with self._lock:
            if task.task_id in self.tasks:
                raise ValueError(f"Task {task.task_id} already exists")

            if task.status in {TaskStatus.TODO, TaskStatus.BLOCKED}:
                task.status = self._resolve_waiting_status(task)

            self.tasks[task.task_id] = task
            self._append_event(
                task_id=task.task_id,
                event_type=TaskEventType.CREATED,
                to_status=task.status,
                worker_id=task.assigned_worker_id,
                message=task.title,
            )
            if task.status is TaskStatus.TODO:
                self._append_event(
                    task_id=task.task_id,
                    event_type=TaskEventType.READY,
                    to_status=TaskStatus.TODO,
                    message="Task is ready to run",
                )
            return task

    def get_task(self, task_id: str) -> Task:
        try:
            return self.tasks[task_id]
        except KeyError as exc:
            raise KeyError(f"Unknown task_id: {task_id}") from exc

    def list_tasks(self) -> list[Task]:
        with self._lock:
            self._refresh_waiting_tasks()
            return list(self.tasks.values())

    def get_task_events(self, task_id: str | None = None) -> list[TaskEvent]:
        with self._lock:
            if task_id is None:
                return list(self.events)
            return [event for event in self.events if event.task_id == task_id]

    def get_blocking_dependencies(self, task_id: str) -> list[str]:
        with self._lock:
            task = self.get_task(task_id)
            return self._get_blocking_dependencies_unlocked(task)

    def dependencies_satisfied(self, task_id: str) -> bool:
        return not self.get_blocking_dependencies(task_id)

    def get_runnable_tasks(self) -> list[Task]:
        with self._lock:
            self._refresh_waiting_tasks()
            active_tasks = [
                task
                for task in self.tasks.values()
                if task.status in ACTIVE_TASK_STATUSES
            ]
            has_serial_task = any(not task.concurrent_safe for task in active_tasks)
            runnable: list[Task] = []
            for task in self.tasks.values():
                if task.status is not TaskStatus.TODO:
                    continue
                if self._get_blocking_dependencies_unlocked(task):
                    continue
                if has_serial_task:
                    continue
                if not task.concurrent_safe and active_tasks:
                    continue
                if self._conflicts_with_active_scope(task, active_tasks):
                    continue
                runnable.append(task)
            return runnable

    def transition_task(
        self,
        task_id: str,
        to_status: TaskStatus,
        worker_id: str | None = None,
        message: str | None = None,
    ) -> Task:
        with self._lock:
            task = self.get_task(task_id)
            current_status = self._resolve_waiting_status(task)
            if current_status is not task.status:
                self._set_status(task, current_status)

            if current_status == to_status:
                return task

            if self._get_blocking_dependencies_unlocked(task) and to_status in {
                TaskStatus.CLAIMED,
                TaskStatus.IN_PROGRESS,
            }:
                raise ValueError(
                    f"Task {task_id} is blocked by dependencies: "
                    f"{', '.join(self._get_blocking_dependencies_unlocked(task))}"
                )

            allowed_statuses = STATUS_TRANSITIONS[current_status]
            if to_status not in allowed_statuses:
                raise ValueError(
                    f"Invalid task transition: {current_status} -> {to_status}"
                )

            if to_status in ACTIVE_TASK_STATUSES:
                if worker_id is None:
                    raise ValueError("worker_id is required for active task transitions")
                task.assigned_worker_id = worker_id
            elif to_status in TERMINAL_TASK_STATUSES and worker_id is not None:
                task.assigned_worker_id = worker_id
            elif to_status is TaskStatus.TODO:
                task.assigned_worker_id = None

            previous_status = task.status
            self._set_status(task, to_status)
            self._append_transition_event(
                task=task,
                from_status=previous_status,
                to_status=to_status,
                worker_id=worker_id,
                message=message,
            )
            return task

    def claim_task(self, task_id: str, worker_id: str) -> bool:
        with self._lock:
            task = self.get_task(task_id)
            self._refresh_waiting_tasks()
            if task.status is not TaskStatus.TODO:
                return False
            if self._get_blocking_dependencies_unlocked(task):
                return False

            active_tasks = [
                active_task
                for active_task in self.tasks.values()
                if active_task.status in ACTIVE_TASK_STATUSES
            ]
            if any(not active_task.concurrent_safe for active_task in active_tasks):
                return False
            if not task.concurrent_safe and active_tasks:
                return False
            if self._conflicts_with_active_scope(task, active_tasks):
                return False

            previous_status = task.status
            task.assigned_worker_id = worker_id
            self._set_status(task, TaskStatus.CLAIMED)
            self._append_transition_event(
                task=task,
                from_status=previous_status,
                to_status=TaskStatus.CLAIMED,
                worker_id=worker_id,
                message="Task claimed atomically",
            )
            return True

    def submit_worker_result(self, result: WorkerResult) -> Task:
        result.validate()
        with self._lock:
            task = self.get_task(result.task_id)
            if task.assigned_worker_id and task.assigned_worker_id != result.worker_id:
                raise ValueError(
                    f"Task {result.task_id} is assigned to {task.assigned_worker_id}, "
                    f"not {result.worker_id}"
                )

            task.assigned_worker_id = result.worker_id
            task.summary = result.summary
            task.artifacts.extend(result.artifacts)
            task.artifacts.append(
                TaskArtifact(
                    kind="diff",
                    uri=f"worker-result://{result.task_id}/diff",
                    metadata={"content": result.diff or ""},
                )
            )
            if result.budget_usage is not None:
                task.artifacts.append(
                    TaskArtifact(
                        kind="budget_usage",
                        uri=f"worker-result://{result.task_id}/budget",
                        metadata=result.budget_usage.to_metadata(),
                    )
                )
            if result.verification_report is not None:
                task.artifacts.append(
                    TaskArtifact(
                        kind="verification_report",
                        uri=f"worker-result://{result.task_id}/verification",
                        metadata={"content": result.verification_report},
                    )
                )

            if result.status is WorkerResultStatus.NEEDS_CLARIFICATION:
                self._append_event(
                    task_id=result.task_id,
                    event_type=TaskEventType.CLARIFICATION_REQUESTED,
                    worker_id=result.worker_id,
                    from_status=task.status,
                    to_status=task.status,
                    message=result.summary,
                )
                return task

            target_status = _worker_result_to_task_status(result.status)
            if task.status is TaskStatus.CLAIMED:
                previous_status = task.status
                self._set_status(task, TaskStatus.IN_PROGRESS)
                self._append_transition_event(
                    task=task,
                    from_status=previous_status,
                    to_status=TaskStatus.IN_PROGRESS,
                    worker_id=result.worker_id,
                    message="Worker produced structured result",
                )

            return self.transition_task(
                result.task_id,
                target_status,
                worker_id=result.worker_id,
                message=result.summary,
            )

    def record_verification_report(
        self,
        task_id: str,
        report: MergeGateReport,
        *,
        worker_id: str | None = None,
    ) -> Task:
        with self._lock:
            task = self.get_task(task_id)
            task.artifacts.append(
                TaskArtifact(
                    kind="verification_report",
                    uri=f"merge-gate://{task_id}/verification",
                    metadata={
                        "content": report.render(),
                        "passed": str(report.passed).lower(),
                    },
                )
            )
            self._append_event(
                task_id=task_id,
                event_type=TaskEventType.VERIFIED,
                worker_id=worker_id,
                from_status=task.status,
                to_status=task.status,
                message=report.summary,
            )
            return task

    def record_degradation(
        self,
        *,
        task_id: str,
        reason: str,
        worker_id: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        with self._lock:
            self._append_event(
                task_id=task_id,
                event_type=TaskEventType.DEGRADED,
                worker_id=worker_id,
                message=reason,
                metadata=metadata,
            )

    def record_worker_message(self, message: WorkerMessage) -> None:
        event_type_map = {
            BusMessageType.HEARTBEAT: TaskEventType.HEARTBEAT,
            BusMessageType.CLARIFICATION_REQUEST: TaskEventType.CLARIFICATION_REQUESTED,
            BusMessageType.CLARIFICATION_RESPONSE: TaskEventType.CLARIFICATION_RESOLVED,
            BusMessageType.CANCELLATION_REQUEST: TaskEventType.CANCELLATION_REQUESTED,
            BusMessageType.CANCELLATION_ACKNOWLEDGEMENT: TaskEventType.CANCELLATION_ACKNOWLEDGED,
        }
        event_type = event_type_map.get(message.message_type)
        if event_type is None:
            return
        with self._lock:
            self._append_event(
                task_id=message.task_id,
                event_type=event_type,
                worker_id=message.worker_id,
                message=str(message.payload) if message.payload else None,
            )

    def _refresh_waiting_tasks(self) -> None:
        for task in self.tasks.values():
            if task.status not in {TaskStatus.TODO, TaskStatus.BLOCKED}:
                continue
            resolved_status = self._resolve_waiting_status(task)
            if resolved_status is task.status:
                continue
            previous_status = task.status
            self._set_status(task, resolved_status)
            if resolved_status is TaskStatus.TODO:
                self._append_event(
                    task_id=task.task_id,
                    event_type=TaskEventType.READY,
                    from_status=previous_status,
                    to_status=resolved_status,
                    message="Dependencies satisfied",
                )

    def _resolve_waiting_status(self, task: Task) -> TaskStatus:
        if task.status not in {TaskStatus.TODO, TaskStatus.BLOCKED}:
            return task.status
        if self._get_blocking_dependencies_unlocked(task):
            return TaskStatus.BLOCKED
        return TaskStatus.TODO

    def _get_blocking_dependencies_unlocked(self, task: Task) -> list[str]:
        blocking_dependencies: list[str] = []
        for dependency_id in task.blocked_by:
            dependency = self.tasks.get(dependency_id)
            if dependency is None:
                blocking_dependencies.append(dependency_id)
                continue
            if dependency.status is not TaskStatus.DONE:
                blocking_dependencies.append(dependency_id)
        return blocking_dependencies

    def _conflicts_with_active_scope(
        self, task: Task, active_tasks: list[Task]
    ) -> bool:
        if not task.workspace_scope:
            return False
        task_scope = set(task.workspace_scope)
        return any(task_scope.intersection(active_task.workspace_scope) for active_task in active_tasks)

    def _set_status(self, task: Task, status: TaskStatus) -> None:
        task.status = status
        if status is TaskStatus.BLOCKED:
            task.assigned_worker_id = None

    def _append_transition_event(
        self,
        task: Task,
        from_status: TaskStatus,
        to_status: TaskStatus,
        worker_id: str | None,
        message: str | None,
    ) -> None:
        event_type = STATUS_TO_EVENT.get(to_status)
        if event_type is None:
            return
        self._append_event(
            task_id=task.task_id,
            event_type=event_type,
            worker_id=worker_id,
            from_status=from_status,
            to_status=to_status,
            message=message,
        )

    def _append_event(
        self,
        task_id: str,
        event_type: TaskEventType,
        worker_id: str | None = None,
        from_status: TaskStatus | None = None,
        to_status: TaskStatus | None = None,
        message: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.events.append(
            TaskEvent(
                event_type=event_type,
                trace_id=self.trace_id,
                task_id=task_id,
                worker_id=worker_id,
                from_status=from_status,
                to_status=to_status,
                message=message,
                timestamp=time.time(),
                metadata=dict(metadata or {}),
            )
        )


def _worker_result_to_task_status(status: WorkerResultStatus) -> TaskStatus:
    status_map = {
        WorkerResultStatus.COMPLETED: TaskStatus.DONE,
        WorkerResultStatus.NEEDS_REVIEW: TaskStatus.NEEDS_REVIEW,
        WorkerResultStatus.FAILED: TaskStatus.FAILED,
        WorkerResultStatus.CANCELED: TaskStatus.CANCELED,
    }
    try:
        return status_map[status]
    except KeyError as exc:
        raise ValueError(f"Worker result status {status} cannot be mapped to a task status") from exc
