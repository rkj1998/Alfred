"""Unified NON_BLOCKING tool declarations, dispatcher, and cancellation controller."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from google.genai import types

from tools.browser import BrowserController
from tools.os_control import OSController
from tools.safety import ActionCancelledError, SafetyGuard, WindowVerificationError
from workflows import WorkflowStore, execute_script_task

logger = logging.getLogger(__name__)

PlannerHandler = Callable[[str, asyncio.Event], Awaitable[dict[str, Any]]]


def build_tool_declarations() -> list[types.FunctionDeclaration]:
    """Return Gemini 4 Live FunctionDeclarations with NON_BLOCKING enforced on all tools."""
    return [
        types.FunctionDeclaration(
            name="open_app",
            description="Launch a Windows application by name or executable (e.g. 'notepad', 'chrome', 'code', 'explorer').",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "app_name": {
                        "type": "STRING",
                        "description": "Application name, alias, or executable path.",
                    }
                },
                "required": ["app_name"],
            },
        ),
        types.FunctionDeclaration(
            name="focus_window",
            description="Bring a visible Windows window to the foreground by partial title and verify its HWND.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "title_query": {
                        "type": "STRING",
                        "description": "Case-insensitive window title substring to match.",
                    }
                },
                "required": ["title_query"],
            },
        ),
        types.FunctionDeclaration(
            name="click_element",
            description=(
                "Click a UI element using Windows UI Automation (pywinauto) first, "
                "falling back to (x, y) screen coordinates if needed."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "target": {
                        "type": "STRING",
                        "description": "Accessible element name or automation ID for UI Automation.",
                    },
                    "x": {
                        "type": "INTEGER",
                        "description": "Optional fallback X screen coordinate.",
                    },
                    "y": {
                        "type": "INTEGER",
                        "description": "Optional fallback Y screen coordinate.",
                    },
                    "window_title": {
                        "type": "STRING",
                        "description": "Optional target window title to focus and verify first.",
                    },
                    "double_click": {
                        "type": "BOOLEAN",
                        "description": "Whether to double-click instead of single-click.",
                    },
                },
            },
        ),
        types.FunctionDeclaration(
            name="type_text",
            description="Type text into the currently focused or specified Windows window.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "text": {"type": "STRING", "description": "Text to type."},
                    "press_enter": {
                        "type": "BOOLEAN",
                        "description": "Press Enter after typing.",
                    },
                    "window_title": {
                        "type": "STRING",
                        "description": "Optional target window title to focus and verify first.",
                    },
                },
                "required": ["text"],
            },
        ),
        types.FunctionDeclaration(
            name="press_key",
            description="Press a single key or hotkey combination (e.g. 'enter', 'tab', 'ctrl+c', 'alt+tab').",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "keys": {
                        "type": "STRING",
                        "description": "Key name or '+'-separated hotkey chord.",
                    },
                    "window_title": {
                        "type": "STRING",
                        "description": "Optional target window title to focus and verify first.",
                    },
                },
                "required": ["keys"],
            },
        ),
        types.FunctionDeclaration(
            name="scroll",
            description="Scroll vertically in the active or specified window (positive = up, negative = down).",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "amount": {
                        "type": "INTEGER",
                        "description": "Scroll clicks (positive scrolls up, negative scrolls down).",
                    },
                    "x": {"type": "INTEGER", "description": "Optional X coordinate."},
                    "y": {"type": "INTEGER", "description": "Optional Y coordinate."},
                    "window_title": {
                        "type": "STRING",
                        "description": "Optional target window title to focus and verify first.",
                    },
                },
                "required": ["amount"],
            },
        ),
        types.FunctionDeclaration(
            name="open_url",
            description=(
                "Open a URL in the requested browser ('default', 'chrome', 'edge', or 'firefox'). "
                "Uses Playwright/CDP only if the matching browser's debugging port is active."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "url": {"type": "STRING", "description": "URL to navigate to."},
                    "new_tab": {
                        "type": "BOOLEAN",
                        "description": "Open in a new browser tab instead of the current tab.",
                    },
                    "browser": {
                        "type": "STRING",
                        "enum": ["default", "chrome", "edge", "firefox"],
                        "description": "Target browser ('default', 'chrome', 'edge', or 'firefox').",
                    },
                },
                "required": ["url"],
            },
        ),
        types.FunctionDeclaration(
            name="click_text",
            description="Click a visible button, link, or text in Chrome via Playwright/CDP.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "text": {"type": "STRING", "description": "Visible text or accessible name."},
                    "exact": {
                        "type": "BOOLEAN",
                        "description": "Require an exact text match.",
                    },
                },
                "required": ["text"],
            },
        ),
        types.FunctionDeclaration(
            name="fill_input",
            description="Fill a web form input in Chrome by label, placeholder, textbox name, or CSS selector.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "field": {
                        "type": "STRING",
                        "description": "Input label, placeholder, accessible name, or CSS selector.",
                    },
                    "value": {"type": "STRING", "description": "Value to enter."},
                    "press_enter": {
                        "type": "BOOLEAN",
                        "description": "Press Enter after filling the input.",
                    },
                },
                "required": ["field", "value"],
            },
        ),
        types.FunctionDeclaration(
            name="get_page_summary",
            description="Read the current Chrome page URL, title, interactive controls, and visible text summary.",
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "max_chars": {
                        "type": "INTEGER",
                        "description": "Maximum body text characters to include (default 3000).",
                    }
                },
            },
        ),
        types.FunctionDeclaration(
            name="delegate_complex_task",
            description=(
                "Delegate a multi-step desktop or web workflow to Alfred's reasoning planner (Helium). "
                "Captures a fresh high-resolution screenshot and window state, plans atomic steps, "
                "executes them sequentially with safety checks, and stops immediately on failure."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "instruction": {
                        "type": "STRING",
                        "description": "Clear natural-language goal for the multi-step task.",
                    }
                },
                "required": ["instruction"],
            },
        ),
        types.FunctionDeclaration(
            name="run_saved_task",
            description=(
                "Run a user-defined saved task or PowerShell script from workflows.json by name."
            ),
            behavior=types.Behavior.NON_BLOCKING,
            parameters={
                "type": "OBJECT",
                "properties": {
                    "name": {
                        "type": "STRING",
                        "description": "Name of the saved task or script to run.",
                    }
                },
                "required": ["name"],
            },
        ),
    ]


class ToolRegistry:
    """Dispatches NON_BLOCKING tool calls and supports instant Esc cancellation."""

    def __init__(
        self,
        os_controller: OSController,
        browser_controller: BrowserController,
        safety_guard: SafetyGuard,
        planner_handler: PlannerHandler | None = None,
        workflow_store: WorkflowStore | None = None,
    ) -> None:
        self.os = os_controller
        self.browser = browser_controller
        self.safety = safety_guard
        self._planner_handler = planner_handler
        self._workflow_store = workflow_store

        # Each action gets the current generation's cancel_event; Esc triggers it and swaps in a fresh event.
        self._current_cancel_event = asyncio.Event()
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}

    def set_planner_handler(self, handler: PlannerHandler) -> None:
        self._planner_handler = handler

    def set_workflow_store(self, store: WorkflowStore | None) -> None:
        self._workflow_store = store

    def register_task(self, call_id: str, task: asyncio.Task[Any]) -> None:
        self._active_tasks[call_id] = task
        task.add_done_callback(lambda _t: self._active_tasks.pop(call_id, None))

    def cancel_call_ids(self, ids: list[str]) -> int:
        """Cancel specific in-flight tool calls (e.g. on server tool_call_cancellation)."""
        cancelled = 0
        for call_id in ids:
            task = self._active_tasks.get(call_id)
            if task is not None and not task.done():
                task.cancel()
                cancelled += 1
        return cancelled

    def cancel_all_actions(self) -> int:
        """Immediately cancel all queued/running desktop & planner actions (Esc hotkey).

        Leaves the Gemini Live voice WebSocket session untouched.
        """
        self._current_cancel_event.set()
        self._current_cancel_event = asyncio.Event()

        cancelled = 0
        for task in list(self._active_tasks.values()):
            if not task.done():
                task.cancel()
                cancelled += 1
        logger.warning("Cancelled %d active desktop/browser action(s) via Esc", cancelled)
        return cancelled

    async def execute_atomic(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        explicit_high_risk: bool = False,
        reason_override: str = "",
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Execute a single OS or browser tool with high-risk confirmation and HWND safety."""
        args = args or {}
        active_cancel = cancel_event or self._current_cancel_event

        approved, deny_reason = await self.safety.confirm_if_high_risk(
            tool_name,
            args,
            explicit_high_risk=explicit_high_risk,
            reason_override=reason_override,
            cancel_event=active_cancel,
        )
        if not approved:
            return {"status": "denied", "error": deny_reason}

        if tool_name == "open_app":
            return await self.os.open_app(
                app_name=str(args["app_name"]),
                cancel_event=active_cancel,
            )
        if tool_name == "focus_window":
            return await self.os.focus_window(
                title_query=str(args["title_query"]),
                cancel_event=active_cancel,
            )
        if tool_name == "click_element":
            return await self.os.click_element(
                target=str(args.get("target", "")),
                x=int(args["x"]) if args.get("x") is not None else None,
                y=int(args["y"]) if args.get("y") is not None else None,
                window_title=args.get("window_title"),
                double_click=bool(args.get("double_click", False)),
                cancel_event=active_cancel,
            )
        if tool_name == "type_text":
            return await self.os.type_text(
                text=str(args["text"]),
                press_enter=bool(args.get("press_enter", False)),
                window_title=args.get("window_title"),
                cancel_event=active_cancel,
            )
        if tool_name == "press_key":
            return await self.os.press_key(
                keys=str(args["keys"]),
                window_title=args.get("window_title"),
                cancel_event=active_cancel,
            )
        if tool_name == "scroll":
            return await self.os.scroll(
                amount=int(args["amount"]),
                x=int(args["x"]) if args.get("x") is not None else None,
                y=int(args["y"]) if args.get("y") is not None else None,
                window_title=args.get("window_title"),
                cancel_event=active_cancel,
            )
        if tool_name == "open_url":
            return await self.browser.open_url(
                url=str(args["url"]),
                new_tab=bool(args.get("new_tab", False)),
                browser=str(args.get("browser", "default")),
                cancel_event=active_cancel,
            )
        if tool_name == "click_text":
            return await self.browser.click_text(
                text=str(args["text"]),
                exact=bool(args.get("exact", False)),
                cancel_event=active_cancel,
            )
        if tool_name == "fill_input":
            return await self.browser.fill_input(
                field=str(args["field"]),
                value=str(args["value"]),
                press_enter=bool(args.get("press_enter", False)),
                cancel_event=active_cancel,
            )
        if tool_name == "get_page_summary":
            return await self.browser.get_page_summary(
                max_chars=int(args.get("max_chars", 3000)),
                cancel_event=active_cancel,
            )

        return {"status": "error", "error": f"Unknown tool: {tool_name!r}"}

    async def execute_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Top-level entry point called by LiveClient for any declared FunctionCall."""
        args = args or {}
        cancel_event = self._current_cancel_event
        try:
            if tool_name == "delegate_complex_task":
                if self._planner_handler is None:
                    return {"status": "error", "ok": False, "error": "Task planner is not configured."}
                return await self._planner_handler(
                    str(args["instruction"]),
                    cancel_event,
                )
            if tool_name == "run_saved_task":
                return await self._execute_saved_task(
                    str(args.get("name", "")),
                    cancel_event=cancel_event,
                )
            return await self.execute_atomic(
                tool_name,
                args,
                cancel_event=cancel_event,
            )
        except (ActionCancelledError, asyncio.CancelledError):
            return {"status": "cancelled", "message": f"Action '{tool_name}' was cancelled by user."}
        except WindowVerificationError as exc:
            logger.warning("Window verification failed in %s: %s", tool_name, exc)
            return {"status": "window_mismatch", "error": str(exc)}
        except Exception as exc:
            logger.exception("Tool '%s' failed", tool_name)
            return {"status": "error", "ok": False, "error": str(exc)}

    async def _execute_saved_task(
        self,
        name: str,
        *,
        cancel_event: asyncio.Event,
    ) -> dict[str, Any]:
        store = self._workflow_store or WorkflowStore()
        task = store.get_task(name)
        if task is None:
            available = [t.name for t in store.list_tasks()]
            return {
                "status": "error",
                "ok": False,
                "error": f"Saved task {name!r} was not found.",
                "available_tasks": available,
            }

        if task.type == "instruction":
            if self._planner_handler is None:
                return {
                    "status": "error",
                    "ok": False,
                    "task_name": task.name,
                    "task_type": "instruction",
                    "error": "Task planner is not configured.",
                }
            plan_result = await self._planner_handler(task.content, cancel_event)
            return {
                **plan_result,
                "task_name": task.name,
                "task_type": "instruction",
            }

        script_result = await execute_script_task(task.content, cancel_event=cancel_event)
        return {
            **script_result,
            "task_name": task.name,
            "task_type": "script",
        }


__all__ = [
    "BrowserController",
    "OSController",
    "SafetyGuard",
    "ToolRegistry",
    "build_tool_declarations",
]
