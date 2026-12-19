"""Unit tests for HWND verification and high-risk action confirmation."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch

from tools.safety import (
    ActionCancelledError,
    SafetyGuard,
    WindowVerificationError,
    classify_action_risk,
)


class TestSafety(unittest.IsolatedAsyncioTestCase):
    def test_classify_normal_actions_low_risk(self) -> None:
        self.assertFalse(classify_action_risk("open_app", {"app_name": "notepad"}).is_high_risk)
        self.assertFalse(classify_action_risk("focus_window", {"title_query": "Chrome"}).is_high_risk)
        self.assertFalse(classify_action_risk("type_text", {"text": "Hello world"}).is_high_risk)
        self.assertFalse(classify_action_risk("click_text", {"text": "Settings"}).is_high_risk)

    def test_classify_high_risk_actions(self) -> None:
        self.assertTrue(classify_action_risk("delete_file", {"path": "a.txt"}).is_high_risk)
        self.assertTrue(classify_action_risk("send_message", {"to": "bob"}).is_high_risk)
        self.assertTrue(classify_action_risk("run_shell", {"cmd": "dir"}).is_high_risk)
        self.assertTrue(classify_action_risk("press_key", {"keys": "shift+delete"}).is_high_risk)
        self.assertTrue(classify_action_risk("click_text", {"text": "Send Email"}).is_high_risk)
        self.assertTrue(
            classify_action_risk("type_text", {"text": "rm -rf /tmp/foo"}).is_high_risk
        )

    async def test_hwnd_verification_matches(self) -> None:
        guard = SafetyGuard(focus_settle_ms=250)
        with (
            patch("tools.safety.get_foreground_hwnd", return_value=4242),
            patch("tools.safety.get_window_title", return_value="Notepad"),
        ):
            hwnd = await guard.wait_and_verify_window(
                expected_hwnd=4242,
                settle=False,
            )
        self.assertEqual(hwnd, 4242)

    async def test_hwnd_verification_mismatch_raises(self) -> None:
        guard = SafetyGuard(focus_settle_ms=250)
        with (
            patch("tools.safety.get_foreground_hwnd", return_value=9999),
            patch("tools.safety.get_window_title", return_value="Other Window"),
        ):
            with self.assertRaises(WindowVerificationError):
                await guard.wait_and_verify_window(expected_hwnd=4242, settle=False)

    async def test_confirmation_callback_called_only_for_high_risk(self) -> None:
        calls: list[str] = []

        async def _confirm(tool_name: str, _summary: str) -> bool:
            calls.append(tool_name)
            return False

        guard = SafetyGuard(confirm_callback=_confirm)

        approved_low, _ = await guard.confirm_if_high_risk("open_app", {"app_name": "calc"})
        self.assertTrue(approved_low)
        self.assertEqual(calls, [])

        approved_high, reason = await guard.confirm_if_high_risk("click_text", {"text": "Send"})
        self.assertFalse(approved_high)
        self.assertEqual(calls, ["click_text"])
        self.assertIn("declined", reason.lower())

    async def test_cancel_event_aborts_settle(self) -> None:
        guard = SafetyGuard(focus_settle_ms=400)
        cancel_event = asyncio.Event()
        cancel_event.set()
        with self.assertRaises(ActionCancelledError):
            await guard.wait_and_verify_window(expected_hwnd=1, settle=True, cancel_event=cancel_event)


if __name__ == "__main__":
    unittest.main()
