"""Unit tests for NON_BLOCKING tool declarations, LiveConnectConfig, and Esc cancellation."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock

from google.genai import types

from config import AlfredConfig
from live_client import build_live_connect_config
from tools import ToolRegistry, build_tool_declarations
from tools.safety import SafetyGuard


class TestToolRegistryAndLiveConfig(unittest.IsolatedAsyncioTestCase):
    def test_all_declarations_are_non_blocking(self) -> None:
        declarations = build_tool_declarations()
        names = {d.name for d in declarations}
        expected = {
            "open_app",
            "focus_window",
            "click_element",
            "type_text",
            "press_key",
            "scroll",
            "open_url",
            "click_text",
            "fill_input",
            "get_page_summary",
            "delegate_complex_task",
            "run_saved_task",
        }
        self.assertEqual(names, expected)
        for decl in declarations:
            self.assertEqual(
                decl.behavior,
                types.Behavior.NON_BLOCKING,
                f"Tool {decl.name!r} must be NON_BLOCKING for gemini-4-live thinking mode.",
            )

    def test_live_connect_config_matches_gemini_4_live_requirements(self) -> None:
        cfg = AlfredConfig(gemini_api_key="test-key", voice_name="Puck", thinking_level="LOW")
        live_cfg = build_live_connect_config(cfg)
        self.assertEqual(live_cfg.response_modalities, [types.Modality.AUDIO])
        self.assertTrue(live_cfg.proactivity.proactive_video)
        self.assertEqual(str(live_cfg.thinking_config.thinking_level).upper().split(".")[-1], "LOW")
        self.assertIsNotNone(live_cfg.context_window_compression)

    async def test_esc_cancel_all_actions_cancels_running_task(self) -> None:
        os_mock = MagicMock()
        browser_mock = MagicMock()
        safety = SafetyGuard(focus_settle_ms=250)

        started = asyncio.Event()

        async def _slow_open_app(app_name: str, cancel_event: asyncio.Event):
            started.set()
            await cancel_event.wait()
            raise asyncio.CancelledError()

        os_mock.open_app = AsyncMock(side_effect=_slow_open_app)
        registry = ToolRegistry(
            os_controller=os_mock,
            browser_controller=browser_mock,
            safety_guard=safety,
        )

        task = asyncio.create_task(registry.execute_tool("open_app", {"app_name": "notepad"}))
        registry.register_task("call-1", task)
        await started.wait()

        cancelled_count = registry.cancel_all_actions()
        self.assertEqual(cancelled_count, 1)
        result = await task
        self.assertEqual(result["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
