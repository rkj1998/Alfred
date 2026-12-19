"""Windows desktop control via pywinauto (UI Automation), pywin32, and pyautogui fallback."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import time
from typing import Any

import pyautogui
import pyperclip

from tools.safety import (
    ActionCancelledError,
    SafetyGuard,
    WindowVerificationError,
    get_foreground_hwnd,
    get_window_title,
)

logger = logging.getLogger(__name__)

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

try:
    import win32con
    import win32gui
except ImportError:  # pragma: no cover
    win32con = None  # type: ignore[assignment]
    win32gui = None  # type: ignore[assignment]

try:
    from pywinauto import Desktop as PywinautoDesktop
except ImportError:  # pragma: no cover
    PywinautoDesktop = None  # type: ignore[assignment]

_APP_ALIASES: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "paint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "settings": "ms-settings:",
    "spotify": "spotify.exe",
}


def _list_visible_windows_sync() -> list[dict[str, Any]]:
    """Enumerate visible top-level Windows with non-empty titles."""
    if win32gui is None:
        return []
    windows: list[dict[str, Any]] = []

    def _callback(hwnd: int, _extra: Any) -> bool:
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd).strip()
            if title:
                windows.append({"hwnd": int(hwnd), "title": title})
        return True

    win32gui.EnumWindows(_callback, None)
    return windows


def _find_window_hwnd_sync(title_query: str) -> tuple[int, str] | None:
    """Find the best-matching visible top-level window by case-insensitive substring."""
    query = title_query.strip().lower()
    if not query:
        return None
    windows = _list_visible_windows_sync()
    for win in windows:
        if win["title"].lower() == query:
            return win["hwnd"], win["title"]
    for win in windows:
        if query in win["title"].lower():
            return win["hwnd"], win["title"]
    return None


def _focus_hwnd_sync(hwnd: int) -> None:
    """Restore (if minimized) and bring a Windows HWND to the foreground."""
    if win32gui is None or win32con is None:
        raise RuntimeError("pywin32 is required for window focus on Windows.")
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    else:
        win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        # Windows occasionally blocks SetForegroundWindow without prior input;
        # sending a harmless Alt key tap unlocks foreground focus cleanly.
        pyautogui.press("alt")
        win32gui.SetForegroundWindow(hwnd)


def _open_app_sync(app_name: str) -> dict[str, Any]:
    """Launch a Windows application or URI."""
    cleaned = app_name.strip()
    if not cleaned:
        raise ValueError("app_name cannot be empty.")

    target = _APP_ALIASES.get(cleaned.lower(), cleaned)
    if target.endswith(":") and "://" not in target and not os.path.exists(target):
        os.startfile(target)  # type: ignore[attr-defined]
        return {"launched": target, "method": "startfile"}

    resolved = shutil.which(target) or (target if os.path.exists(target) else None)
    if resolved:
        proc = subprocess.Popen([resolved], shell=False)
        return {"launched": resolved, "pid": proc.pid, "method": "popen"}

    os.startfile(target)  # type: ignore[attr-defined]
    return {"launched": target, "method": "startfile"}


def _click_uia_sync(target: str, hwnd: int, double_click: bool = False) -> dict[str, Any] | None:
    """Attempt to locate and click a UI element via Windows UI Automation (pywinauto)."""
    if PywinautoDesktop is None or not target.strip():
        return None

    try:
        desktop = PywinautoDesktop(backend="uia")
        win = desktop.window(handle=hwnd) if hwnd else desktop.top_window()
        target_lower = target.strip().lower()

        # Search descendants for exact or partial match on window_text / automation_id
        best_match = None
        for elem in win.descendants():
            try:
                name = (elem.window_text() or "").strip()
                auto_id = (getattr(elem.element_info, "automation_id", "") or "").strip()
                if not name and not auto_id:
                    continue
                if name.lower() == target_lower or auto_id.lower() == target_lower:
                    best_match = elem
                    break
                if best_match is None and (
                    target_lower in name.lower() or target_lower in auto_id.lower()
                ):
                    best_match = elem
            except Exception:
                continue

        if best_match is None:
            return None

        rect = best_match.rectangle()
        cx = int((rect.left + rect.right) / 2)
        cy = int((rect.top + rect.bottom) / 2)
        if double_click:
            best_match.double_click_input()
        else:
            best_match.click_input()

        return {
            "status": "ok",
            "method": "pywinauto_uia",
            "matched_name": best_match.window_text(),
            "x": cx,
            "y": cy,
        }
    except Exception as exc:
        logger.debug("UIA click failed for %r: %s", target, exc)
        return None


CLIPBOARD_PASTE_THRESHOLD = 15


def should_use_clipboard_paste(text: str) -> bool:
    """Use clipboard paste for long, multiline, or non-ASCII text to prevent dropped characters."""
    return len(text) > CLIPBOARD_PASTE_THRESHOLD or "\n" in text or "\r" in text or not text.isascii()


def _type_text_sync(text: str, press_enter: bool = False) -> str:
    """Type short ASCII text directly, or paste long/multiline/Unicode text via clipboard."""
    if should_use_clipboard_paste(text):
        previous = ""
        try:
            previous = pyperclip.paste()
        except Exception:
            pass
        pyperclip.copy(text)
        time.sleep(0.04)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.05)
        if previous:
            try:
                pyperclip.copy(previous)
            except Exception:
                pass
        method = "clipboard_paste"
    else:
        pyautogui.write(text, interval=0.015)
        method = "pyautogui_write"
    if press_enter:
        time.sleep(0.03)
        pyautogui.press("enter")
    return method


def _press_key_sync(keys: str) -> None:
    """Press a single key or '+'-separated hotkey chord (e.g. 'ctrl+c', 'alt+tab')."""
    parts = [part.strip().lower() for part in keys.split("+") if part.strip()]
    if not parts:
        raise ValueError("keys cannot be empty.")
    if len(parts) == 1:
        pyautogui.press(parts[0])
    else:
        pyautogui.hotkey(*parts)


class OSController:
    """Async Windows desktop controller with HWND verification and cancellation support."""

    def __init__(self, safety: SafetyGuard) -> None:
        self.safety = safety

    async def get_desktop_state(self) -> dict[str, Any]:
        """Return active HWND, active title, and visible top-level windows."""
        windows = await asyncio.to_thread(_list_visible_windows_sync)
        active_hwnd = get_foreground_hwnd()
        return {
            "active_hwnd": active_hwnd,
            "active_title": get_window_title(active_hwnd),
            "visible_windows": windows[:25],
        }

    async def open_app(
        self,
        app_name: str,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Launch a Windows application and wait briefly for focus settle."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before open_app.")

        info = await asyncio.to_thread(_open_app_sync, app_name)
        await self.safety.wait_and_verify_window(
            expected_hwnd=None,
            settle=True,
            cancel_event=cancel_event,
        )
        active_hwnd = get_foreground_hwnd()
        return {
            "status": "ok",
            **info,
            "active_hwnd": active_hwnd,
            "active_title": get_window_title(active_hwnd),
        }

    async def focus_window(
        self,
        title_query: str,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Focus a top-level window by title substring and verify its HWND after settle."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before focus_window.")

        found = await asyncio.to_thread(_find_window_hwnd_sync, title_query)
        if found is None:
            return {
                "status": "error",
                "error": f"No visible window matching {title_query!r} was found.",
            }

        hwnd, title = found
        await asyncio.to_thread(_focus_hwnd_sync, hwnd)
        verified_hwnd = await self.safety.wait_and_verify_window(
            expected_hwnd=hwnd,
            settle=True,
            cancel_event=cancel_event,
        )
        return {
            "status": "ok",
            "hwnd": verified_hwnd,
            "title": get_window_title(verified_hwnd) or title,
        }

    async def _ensure_window(
        self,
        window_title: str | None,
        cancel_event: asyncio.Event | None,
    ) -> int:
        if window_title:
            result = await self.focus_window(window_title, cancel_event=cancel_event)
            if result.get("status") != "ok":
                raise RuntimeError(result.get("error", "Failed to focus target window."))
            return int(result["hwnd"])
        return await self.safety.wait_and_verify_window(
            expected_hwnd=None,
            settle=False,
            cancel_event=cancel_event,
        )

    async def click_element(
        self,
        target: str = "",
        x: int | None = None,
        y: int | None = None,
        window_title: str | None = None,
        double_click: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Click an element via Windows UI Automation first, falling back to pyautogui coordinates."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before click_element.")

        try:
            hwnd = await self._ensure_window(window_title, cancel_event)
        except (WindowVerificationError, RuntimeError) as exc:
            return {"status": "error", "ok": False, "error": str(exc)}

        if not hwnd:
            return {
                "status": "error",
                "ok": False,
                "error": "No verified foreground window is active for click_element.",
            }

        if target.strip():
            uia_result = await asyncio.to_thread(
                _click_uia_sync,
                target,
                hwnd,
                double_click,
            )
            if uia_result is not None:
                return {
                    **uia_result,
                    "ok": True,
                    "hwnd": hwnd,
                    "window_title": get_window_title(hwnd),
                }

        if x is not None and y is not None:
            if cancel_event is not None and cancel_event.is_set():
                raise ActionCancelledError("Cancelled before coordinate fallback click.")
            try:
                await self.safety.wait_and_verify_window(
                    expected_hwnd=hwnd,
                    settle=False,
                    cancel_event=cancel_event,
                )
            except WindowVerificationError as exc:
                return {"status": "error", "ok": False, "error": str(exc)}
            if double_click:
                await asyncio.to_thread(pyautogui.doubleClick, int(x), int(y))
            else:
                await asyncio.to_thread(pyautogui.click, int(x), int(y))
            return {
                "status": "ok",
                "ok": True,
                "method": "pyautogui_coordinates",
                "x": int(x),
                "y": int(y),
                "hwnd": hwnd,
                "window_title": get_window_title(hwnd),
            }

        return {
            "status": "error",
            "ok": False,
            "error": (
                f"Could not find UI Automation element {target!r} in "
                f"{get_window_title(hwnd)!r} and no fallback (x, y) coordinates were provided."
            ),
        }

    async def type_text(
        self,
        text: str,
        press_enter: bool = False,
        window_title: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Type text into the verified active (or specified) window."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before type_text.")

        try:
            hwnd = await self._ensure_window(window_title, cancel_event)
            await self.safety.wait_and_verify_window(
                expected_hwnd=hwnd,
                settle=False,
                cancel_event=cancel_event,
            )
        except (WindowVerificationError, RuntimeError) as exc:
            return {"status": "error", "ok": False, "error": str(exc)}

        if not hwnd:
            return {
                "status": "error",
                "ok": False,
                "error": "No verified foreground window is active for type_text.",
            }

        method = await asyncio.to_thread(_type_text_sync, text, press_enter)
        return {
            "status": "ok",
            "ok": True,
            "method": method,
            "typed_chars": len(text),
            "pressed_enter": press_enter,
            "hwnd": hwnd,
            "window_title": get_window_title(hwnd),
        }

    async def press_key(
        self,
        keys: str,
        window_title: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Press a single key or hotkey combination (e.g. 'enter', 'ctrl+l', 'alt+tab')."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before press_key.")

        hwnd = await self._ensure_window(window_title, cancel_event)
        await asyncio.to_thread(_press_key_sync, keys)
        return {
            "status": "ok",
            "keys": keys,
            "hwnd": hwnd,
            "window_title": get_window_title(hwnd),
        }

    async def scroll(
        self,
        amount: int,
        x: int | None = None,
        y: int | None = None,
        window_title: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Scroll vertically (positive = up, negative = down) at current or given coordinates."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before scroll.")

        hwnd = await self._ensure_window(window_title, cancel_event)
        if x is not None and y is not None:
            await asyncio.to_thread(pyautogui.scroll, int(amount), int(x), int(y))
        else:
            await asyncio.to_thread(pyautogui.scroll, int(amount))
        return {
            "status": "ok",
            "amount": int(amount),
            "hwnd": hwnd,
            "window_title": get_window_title(hwnd),
        }
