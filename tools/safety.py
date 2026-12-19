"""Lightweight Windows HWND verification and high-risk action confirmation.

Unlike Opensky, Alfred intentionally avoids full-screen pixel-diff guards.
Instead, it verifies the foreground window handle (HWND) after a 250-400 ms
focus settle delay and requires explicit confirmation only for high-risk
actions (deleting files, sending messages, or running arbitrary shell commands).
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import re
from dataclasses import dataclass
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)

try:
    import win32gui
except ImportError:  # pragma: no cover - non-Windows fallback for type safety
    win32gui = None  # type: ignore[assignment]

ConfirmationCallback = Callable[[str, str], Awaitable[bool]]

HIGH_RISK_TOOLS = frozenset(
    {
        "delete_file",
        "remove_file",
        "send_message",
        "send_email",
        "run_shell",
        "run_command",
        "execute_shell",
    }
)

_HIGH_RISK_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "deleting files",
        re.compile(
            r"\b(rm\s+-rf|del\s+/|remove-item|rmdir|rd\s+/s|erase\s+|shred|format\s+[a-z]:)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "running arbitrary shell commands",
        re.compile(
            r"\b(powershell|pwsh|cmd\.exe|cmd\s+/c|bash\s+-c|Invoke-Expression|iex\b)\b",
            re.IGNORECASE,
        ),
    ),
)

_SEND_BUTTON_PATTERN = re.compile(
    r"^(send|send message|send email|post|publish|submit|delete|delete forever|permanently delete|empty trash)$",
    re.IGNORECASE,
)


class ActionCancelledError(asyncio.CancelledError):
    """Raised when the user presses Esc to abort queued/running desktop actions."""


class WindowVerificationError(RuntimeError):
    """Raised when the foreground HWND does not match the expected target window."""


@dataclass(frozen=True)
class RiskAssessment:
    """Result of classifying whether an action requires user confirmation."""

    is_high_risk: bool
    reason: str = ""


def classify_action_risk(tool_name: str, args: dict | None = None) -> RiskAssessment:
    """Return high-risk status only for deleting files, sending messages, or shell commands."""
    args = args or {}
    normalized = tool_name.strip().lower()

    if normalized in HIGH_RISK_TOOLS:
        return RiskAssessment(True, f"Tool '{tool_name}' is classified as high-risk.")

    if normalized == "press_key":
        keys = str(args.get("keys", "")).strip().lower()
        if keys in {"shift+delete", "shift+del"}:
            return RiskAssessment(True, "Permanent file deletion shortcut (Shift+Delete).")

    if normalized in {"click_element", "click_text"}:
        label = str(args.get("target") or args.get("text") or "").strip()
        if label and _SEND_BUTTON_PATTERN.match(label):
            return RiskAssessment(
                True,
                f"Clicking '{label}' may send a message or delete data.",
            )

    if normalized == "open_app":
        app_name = str(args.get("app_name", "")).strip()
        for reason, pattern in _HIGH_RISK_TEXT_PATTERNS:
            if pattern.search(app_name):
                return RiskAssessment(True, f"High-risk operation ({reason}): {app_name}")

    if normalized in {"type_text", "fill_input"}:
        text = str(args.get("text") or args.get("value") or "")
        for reason, pattern in _HIGH_RISK_TEXT_PATTERNS:
            if pattern.search(text):
                return RiskAssessment(True, f"High-risk text detected ({reason}).")

    return RiskAssessment(False, "")


def get_foreground_hwnd() -> int:
    """Return the current Windows foreground window handle (HWND), or 0 if unavailable."""
    if win32gui is None:
        return 0
    return int(win32gui.GetForegroundWindow())


def get_window_title(hwnd: int) -> str:
    """Return the title text of a given HWND."""
    if win32gui is None or not hwnd:
        return ""
    try:
        return str(win32gui.GetWindowText(hwnd))
    except Exception:
        return ""


def _windows_confirm_dialog_sync(title: str, message: str) -> bool:
    """Show a topmost Windows Yes/No MessageBox and return True iff user clicks Yes."""
    MB_YESNO = 0x00000004
    MB_ICONWARNING = 0x00000030
    MB_TOPMOST = 0x00040000
    MB_DEFBUTTON2 = 0x00000100
    IDYES = 6
    result = ctypes.windll.user32.MessageBoxW(
        0,
        message,
        title,
        MB_YESNO | MB_ICONWARNING | MB_TOPMOST | MB_DEFBUTTON2,
    )
    return result == IDYES


class SafetyGuard:
    """Verifies target HWND after focus settle and gates high-risk actions."""

    def __init__(
        self,
        focus_settle_ms: int = 300,
        confirm_callback: ConfirmationCallback | None = None,
    ) -> None:
        self.focus_settle_ms = max(250, min(400, int(focus_settle_ms)))
        self._confirm_callback = confirm_callback

    @property
    def focus_settle_seconds(self) -> float:
        return self.focus_settle_ms / 1000.0

    async def wait_and_verify_window(
        self,
        expected_hwnd: int | None = None,
        expected_title_substring: str | None = None,
        settle: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> int:
        """Wait 250-400 ms after a focus switch and verify the foreground HWND."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Desktop action cancelled.")

        if settle:
            if cancel_event is not None:
                try:
                    await asyncio.wait_for(
                        cancel_event.wait(),
                        timeout=self.focus_settle_seconds,
                    )
                    raise ActionCancelledError("Desktop action cancelled during focus settle.")
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(self.focus_settle_seconds)

        actual_hwnd = get_foreground_hwnd()
        actual_title = get_window_title(actual_hwnd)

        if expected_hwnd and actual_hwnd != expected_hwnd:
            raise WindowVerificationError(
                f"Foreground window mismatch: expected HWND {expected_hwnd} "
                f"({get_window_title(expected_hwnd)!r}), got HWND {actual_hwnd} ({actual_title!r})."
            )

        if (
            expected_title_substring
            and expected_title_substring.lower() not in actual_title.lower()
        ):
            raise WindowVerificationError(
                f"Foreground window title mismatch: expected substring "
                f"{expected_title_substring!r}, got {actual_title!r} (HWND {actual_hwnd})."
            )

        return actual_hwnd

    async def confirm_if_high_risk(
        self,
        tool_name: str,
        args: dict | None = None,
        explicit_high_risk: bool = False,
        reason_override: str = "",
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bool, str]:
        """Prompt for user confirmation only when the action is high-risk.

        Returns (approved, reason).
        """
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Desktop action cancelled before confirmation.")

        assessment = classify_action_risk(tool_name, args)
        if not assessment.is_high_risk and not explicit_high_risk:
            return True, ""

        reason = reason_override or assessment.reason or f"High-risk action: {tool_name}"
        summary = f"{reason}\n\nAction: {tool_name}\nArguments: {args or {}}"
        logger.warning("High-risk confirmation requested: %s", reason)

        if self._confirm_callback is not None:
            approved = await self._confirm_callback(tool_name, summary)
        else:
            approved = await asyncio.to_thread(
                _windows_confirm_dialog_sync,
                "Alfred — Confirm High-Risk Action",
                f"Allow Alfred to proceed?\n\n{summary}",
            )

        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Desktop action cancelled during confirmation.")

        if not approved:
            logger.info("User denied high-risk action '%s'", tool_name)
            return False, f"User declined high-risk action: {reason}"
        return True, ""
