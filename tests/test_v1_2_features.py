"""Unit tests for v1.2.0: browser targeting, workflows.py, PAUSED toggle, and reliable OS tools."""

from __future__ import annotations

import asyncio
import os
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from config import AlfredConfig, load_config, save_config_to_env
from live_client import ALFRED_SYSTEM_INSTRUCTION, LiveClient
from tools import BrowserController, OSController, SafetyGuard, ToolRegistry
from tools.browser import normalize_browser_name
from tools.os_control import _type_text_sync, should_use_clipboard_paste
from tools.safety import WindowVerificationError
from ui import AlfredUI
from workflows import SavedTask, WorkflowStore


class _PauseAwareDummyController:
    def __init__(self) -> None:
        self.event_queue: queue.SimpleQueue[dict] = queue.SimpleQueue()
        self.muted = False
        self.paused = False
        self.pause_calls = 0
        self.resume_calls = 0
        self.cancelled_calls = 0
        self.saved_tasks_run: list[str] = []

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def set_muted(self, muted: bool) -> bool:
        self.muted = bool(muted)
        return self.muted

    def pause_agent(self) -> int:
        self.paused = True
        self.muted = True
        self.pause_calls += 1
        return 1

    def resume_agent(self) -> None:
        self.paused = False
        self.muted = False
        self.resume_calls += 1

    def cancel_actions(self) -> int:
        self.cancelled_calls += 1
        return 0

    def run_saved_task(self, name: str) -> bool:
        self.saved_tasks_run.append(name)
        return True

    def reload_config(self, config: AlfredConfig) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def get_audio_levels(self) -> tuple[float, float]:
        return 0.0, 0.0


class TestBrowserTargeting(unittest.IsolatedAsyncioTestCase):
    def test_normalize_browser_name(self) -> None:
        self.assertEqual(normalize_browser_name("edge"), "edge")
        self.assertEqual(normalize_browser_name("Microsoft Edge"), "edge")
        self.assertEqual(normalize_browser_name("msedge"), "edge")
        self.assertEqual(normalize_browser_name("Chrome"), "chrome")
        self.assertEqual(normalize_browser_name("firefox"), "firefox")
        self.assertEqual(normalize_browser_name(""), "default")

    async def test_open_url_edge_launches_edge_directly_not_chrome(self) -> None:
        controller = BrowserController(cdp_url="http://127.0.0.1:9222")
        with (
            patch("tools.browser._cdp_matches_browser_sync", return_value=False),
            patch(
                "tools.browser._find_browser_exe",
                side_effect=lambda b: r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
                if b == "edge"
                else None,
            ),
            patch("tools.browser.subprocess.Popen") as mock_popen,
        ):
            res = await controller.open_url("gemini.google.com", browser="edge")

        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["ok"])
        self.assertEqual(res["browser"], "edge")
        self.assertEqual(res["method"], "edge_process")
        mock_popen.assert_called_once_with(
            [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "https://gemini.google.com"],
            shell=False,
        )

    async def test_open_url_firefox_skips_cdp_and_launches_firefox(self) -> None:
        controller = BrowserController(cdp_url="http://127.0.0.1:9222")
        with (
            patch.object(controller, "_try_connect_cdp", new=AsyncMock()) as mock_cdp,
            patch("tools.browser._find_browser_exe", return_value=None),
            patch("tools.browser.subprocess.Popen") as mock_popen,
        ):
            res = await controller.open_url("https://example.org", browser="firefox")

        mock_cdp.assert_not_awaited()
        self.assertEqual(res["browser"], "firefox")
        self.assertEqual(res["method"], "firefox_start")
        mock_popen.assert_called_once_with(
            ["cmd", "/c", "start", "", "firefox", "https://example.org"],
            shell=False,
        )


class TestWorkflowsStoreAndTool(unittest.IsolatedAsyncioTestCase):
    def test_workflow_store_crud_and_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = WorkflowStore(Path(tmpdir) / "workflows.json")
            self.assertEqual(store.list_tasks(), [])

            t1 = SavedTask(
                name="Morning Brief",
                type="instruction",
                content="Open Edge to news.ycombinator.com and summarize the top 3 links.",
            )
            t2 = SavedTask(
                name="Show Date",
                type="script",
                content="Get-Date -Format yyyy-MM-dd",
            )
            store.upsert_task(t1)
            store.upsert_task(t2)

            loaded = store.list_tasks()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(store.get_task("morning brief").type, "instruction")
            self.assertEqual(store.get_task("date").name, "Show Date")

            # Update existing task in place
            store.upsert_task(
                SavedTask(name="Morning Brief", type="instruction", content="Updated prompt")
            )
            self.assertEqual(store.get_task("Morning Brief").content, "Updated prompt")

            # Delete task
            self.assertTrue(store.delete_task("Show Date"))
            self.assertFalse(store.delete_task("Nonexistent"))
            self.assertEqual(len(store.list_tasks()), 1)

    async def test_run_saved_task_dispatches_instruction_and_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = WorkflowStore(Path(tmpdir) / "workflows.json")
            store.upsert_task(
                SavedTask(name="Daily Standup", type="instruction", content="Open Slack and draft update")
            )
            store.upsert_task(
                SavedTask(name="Echo Hi", type="script", content="Write-Output 'hi'")
            )

            planner_mock = AsyncMock(return_value={"status": "ok", "ok": True, "summary": "Done"})
            registry = ToolRegistry(
                os_controller=MagicMock(),
                browser_controller=MagicMock(),
                safety_guard=SafetyGuard(focus_settle_ms=250),
                planner_handler=planner_mock,
                workflow_store=store,
            )

            res_inst = await registry.execute_tool("run_saved_task", {"name": "Daily Standup"})
            self.assertEqual(res_inst["status"], "ok")
            self.assertEqual(res_inst["task_type"], "instruction")
            planner_mock.assert_awaited_once()

            with patch(
                "tools.execute_script_task",
                new=AsyncMock(return_value={"status": "ok", "ok": True, "stdout": "hi", "returncode": 0}),
            ):
                res_script = await registry.execute_tool("run_saved_task", {"name": "Echo Hi"})
            self.assertEqual(res_script["status"], "ok")
            self.assertEqual(res_script["task_type"], "script")
            self.assertEqual(res_script["stdout"], "hi")

            missing = await registry.execute_tool("run_saved_task", {"name": "Unknown Task"})
            self.assertEqual(missing["status"], "error")
            self.assertFalse(missing["ok"])


class TestReliableOSControlAndPromptTyping(unittest.IsolatedAsyncioTestCase):
    def test_clipboard_paste_threshold_and_multiline(self) -> None:
        self.assertFalse(should_use_clipboard_paste("short text"))
        self.assertTrue(should_use_clipboard_paste("this prompt is longer than fifteen characters"))
        self.assertTrue(should_use_clipboard_paste("line1\nline2"))
        self.assertTrue(should_use_clipboard_paste("héllo"))

    def test_type_text_sync_uses_clipboard_paste_and_press_enter(self) -> None:
        long_prompt = "Explain quantum entanglement in two clear sentences."
        with (
            patch("tools.os_control.pyperclip.paste", return_value="old-clip"),
            patch("tools.os_control.pyperclip.copy") as mock_copy,
            patch("tools.os_control.pyautogui.hotkey") as mock_hotkey,
            patch("tools.os_control.pyautogui.press") as mock_press,
            patch("tools.os_control.time.sleep"),
        ):
            method = _type_text_sync(long_prompt, press_enter=True)

        self.assertEqual(method, "clipboard_paste")
        mock_copy.assert_any_call(long_prompt)
        mock_hotkey.assert_called_once_with("ctrl", "v")
        mock_press.assert_called_once_with("enter")

    async def test_click_and_type_return_explicit_ok_false_on_hwnd_failure(self) -> None:
        safety = SafetyGuard(focus_settle_ms=250)
        os_ctrl = OSController(safety=safety)
        with patch.object(
            os_ctrl,
            "_ensure_window",
            new=AsyncMock(side_effect=WindowVerificationError("Foreground window mismatch")),
        ):
            click_res = await os_ctrl.click_element(target="Send", window_title="WhatsApp")
            type_res = await os_ctrl.type_text("Hello world!", window_title="WhatsApp")

        self.assertEqual(click_res["status"], "error")
        self.assertIs(click_res["ok"], False)
        self.assertIn("mismatch", click_res["error"].lower())

        self.assertEqual(type_res["status"], "error")
        self.assertIs(type_res["ok"], False)
        self.assertIn("mismatch", type_res["error"].lower())


class TestPausedToggleAndLiveInstructions(unittest.IsolatedAsyncioTestCase):
    def test_no_narration_spam_system_instruction(self) -> None:
        self.assertIn("NEVER narrate intermediate tool mechanics", ALFRED_SYSTEM_INSTRUCTION)
        self.assertIn("run_saved_task", ALFRED_SYSTEM_INSTRUCTION)
        self.assertIn("delegate_complex_task", ALFRED_SYSTEM_INSTRUCTION)

    async def test_live_client_pause_and_resume(self) -> None:
        cfg = AlfredConfig(gemini_api_key="test-key")
        audio = MagicMock()
        audio.is_muted = False
        screen = MagicMock()
        events: list[dict] = []

        live = LiveClient(
            client=MagicMock(),
            config=cfg,
            audio_io=audio,
            screen_streamer=screen,
            tool_registry=MagicMock(),
            on_event=events.append,
        )
        fake_session = MagicMock()
        fake_session.send_realtime_input = AsyncMock()
        live._session = fake_session

        await live.set_paused(True)
        self.assertTrue(live.is_paused)
        screen.pause.assert_called_once()
        audio.set_muted.assert_called_with(True)
        audio.clear_playback.assert_called_once()
        self.assertEqual(events[-1], {"type": "status", "status": "PAUSED"})

        await live.set_paused(False)
        self.assertFalse(live.is_paused)
        screen.resume.assert_called_once()
        audio.set_muted.assert_called_with(False)

    def test_ui_stop_start_toggle_and_auto_start_on_summon(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            cfg = AlfredConfig(gemini_api_key="test-key", auto_start_on_summon=False)
            with patch.dict(os.environ, {}, clear=True):
                save_config_to_env(cfg, env_path)
                loaded = load_config(env_file=env_path, override=True)
                self.assertFalse(loaded.auto_start_on_summon)

                controller = _PauseAwareDummyController()
                app = AlfredUI(controller=controller, env_file=env_path, enable_tray=False)
                try:
                    self.assertFalse(app.is_paused)
                    self.assertEqual(app._stop_btn.cget("text"), "Stop")

                    # Click Stop -> enters PAUSED, button changes to Start
                    app._on_stop_clicked()
                    self.assertTrue(app.is_paused)
                    self.assertEqual(controller.pause_calls, 1)
                    self.assertEqual(app._stop_btn.cget("text"), "Start")
                    app.visualizer.step(0.0, 0.0, dt=0.016)
                    self.assertGreater(len(app.visualizer.find_all()), 0)

                    # Hide and summon with AUTO_START_ON_SUMMON=false -> remains PAUSED
                    app.hide_bar()
                    app.show_bar()
                    self.assertTrue(app.is_paused)
                    self.assertEqual(controller.resume_calls, 0)

                    # Click Start -> resumes Alfred
                    app._on_stop_clicked()
                    self.assertFalse(app.is_paused)
                    self.assertEqual(controller.resume_calls, 1)
                    self.assertEqual(app._stop_btn.cget("text"), "Stop")

                    # With AUTO_START_ON_SUMMON=true, summoning auto-resumes from PAUSED
                    app._auto_start_on_summon = True
                    app.pause_agent()
                    self.assertTrue(app.is_paused)
                    app.hide_bar()
                    app.show_bar()
                    self.assertFalse(app.is_paused)
                    self.assertEqual(controller.resume_calls, 2)

                    # Settings window exposes General + Tasks tabs
                    app.open_settings()
                    self.assertIsNotNone(app._settings_win)
                    self.assertIn("General", app._settings_win.tabview._name_list)
                    self.assertIn("Tasks", app._settings_win.tabview._name_list)
                    app._settings_win.destroy()
                finally:
                    app.quit_app()


if __name__ == "__main__":
    unittest.main()
