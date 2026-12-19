"""User-defined saved tasks & PowerShell scripts persisted in workflows.json."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from tools.safety import ActionCancelledError

logger = logging.getLogger(__name__)

TaskType = Literal["instruction", "script"]
VALID_TASK_TYPES: tuple[TaskType, ...] = ("instruction", "script")


def default_workflows_path(env_file: str | Path | None = None) -> Path:
    """Resolve workflows.json next to .env (or next to Alfred.exe when frozen)."""
    if env_file is not None:
        return Path(env_file).resolve().parent / "workflows.json"
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "workflows.json"
    return Path("workflows.json")


@dataclass
class SavedTask:
    """A named user-defined task (natural-language instruction or local script)."""

    name: str
    type: TaskType
    content: str
    description: str = ""

    def __post_init__(self) -> None:
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Task name cannot be empty.")
        normalized_type = str(self.type).strip().lower()
        if normalized_type not in VALID_TASK_TYPES:
            raise ValueError(
                f"Invalid task type {self.type!r}. Must be 'instruction' or 'script'."
            )
        self.type = normalized_type  # type: ignore[assignment]
        self.content = self.content.strip()
        if not self.content:
            raise ValueError("Task instruction or script command cannot be empty.")
        self.description = self.description.strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SavedTask:
        return cls(
            name=str(data.get("name", "")),
            type=str(data.get("type", "instruction")),  # type: ignore[arg-type]
            content=str(data.get("content", "")),
            description=str(data.get("description", "")),
        )


class WorkflowStore:
    """JSON-backed CRUD store for Alfred's saved tasks and scripts."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_workflows_path()

    def load(self) -> list[SavedTask]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not parse workflows file %s: %s", self.path, exc)
            return []

        items = raw.get("tasks", []) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []

        tasks: list[SavedTask] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            try:
                tasks.append(SavedTask.from_dict(entry))
            except ValueError as exc:
                logger.debug("Skipping invalid saved task entry: %s", exc)
        return tasks

    def save(self, tasks: list[SavedTask]) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "tasks": [task.to_dict() for task in tasks]}
        self.path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return self.path

    def list_tasks(self) -> list[SavedTask]:
        return self.load()

    def get_task(self, name: str) -> SavedTask | None:
        query = name.strip().lower()
        if not query:
            return None
        tasks = self.load()
        for task in tasks:
            if task.name.lower() == query:
                return task
        for task in tasks:
            if query in task.name.lower():
                return task
        return None

    def upsert_task(self, task: SavedTask, *, previous_name: str | None = None) -> SavedTask:
        tasks = self.load()
        target_key = (previous_name or task.name).strip().lower()
        updated: list[SavedTask] = []
        replaced = False
        for existing in tasks:
            if existing.name.lower() == target_key or existing.name.lower() == task.name.lower():
                if not replaced:
                    updated.append(task)
                    replaced = True
            else:
                updated.append(existing)
        if not replaced:
            updated.append(task)
        self.save(updated)
        return task

    def delete_task(self, name: str) -> bool:
        target = name.strip().lower()
        tasks = self.load()
        remaining = [t for t in tasks if t.name.lower() != target]
        if len(remaining) == len(tasks):
            return False
        self.save(remaining)
        return True


async def execute_script_task(
    command: str,
    *,
    cancel_event: asyncio.Event | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Execute a saved local PowerShell/shell script command asynchronously."""
    if cancel_event is not None and cancel_event.is_set():
        raise ActionCancelledError("Cancelled before script task execution.")

    cleaned = command.strip()
    if not cleaned:
        return {"status": "error", "ok": False, "error": "Script command is empty."}

    proc = await asyncio.create_subprocess_exec(
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        cleaned,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    comm_task = asyncio.create_task(proc.communicate())
    cancel_task = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )

    try:
        if cancel_task is not None:
            done, _pending = await asyncio.wait(
                {comm_task, cancel_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done:
                proc.kill()
                await proc.wait()
                comm_task.cancel()
                raise ActionCancelledError("Script task cancelled by user.")
            if comm_task not in done:
                proc.kill()
                await proc.wait()
                comm_task.cancel()
                return {
                    "status": "error",
                    "ok": False,
                    "error": f"Script timed out after {timeout:.0f}s.",
                }
            stdout_bytes, stderr_bytes = comm_task.result()
        else:
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(comm_task, timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return {
                    "status": "error",
                    "ok": False,
                    "error": f"Script timed out after {timeout:.0f}s.",
                }
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()

    stdout_text = (stdout_bytes or b"").decode("utf-8", errors="replace").strip()
    stderr_text = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
    ok = proc.returncode == 0
    result: dict[str, Any] = {
        "status": "ok" if ok else "error",
        "ok": ok,
        "returncode": int(proc.returncode or 0),
        "stdout": stdout_text[:2000],
        "stderr": stderr_text[:1000],
    }
    if not ok:
        result["error"] = stderr_text[:400] or f"Script exited with code {proc.returncode}."
    return result
