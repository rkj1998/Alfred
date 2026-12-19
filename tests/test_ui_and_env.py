"""Smoke tests for ui.py helpers, Settings .env persistence, and --headless CLI parsing."""

from __future__ import annotations

import os
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import AlfredConfig, load_config, read_raw_env_settings, save_config_to_env
from main import parse_args
from planner import short_planner_label
from ui import (
    DEFAULT_AUDIO_LABEL,
    AlfredUI,
    build_tray_icon_image,
    match_device_label,
    normalize_agent_state,
    parse_device_selection,
)


class _DummyController:
    def __init__(self) -> None:
        self.event_queue: queue.SimpleQueue[dict] = queue.SimpleQueue()
        self.muted = False
        self.cancelled_calls = 0
        self.reloaded_configs: list[AlfredConfig] = []
        self.shutdown_called = False

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def set_muted(self, muted: bool) -> bool:
        self.muted = bool(muted)
        return self.muted

    def cancel_actions(self) -> int:
        self.cancelled_calls += 1
        return 2

    def reload_config(self, config: AlfredConfig) -> None:
        self.reloaded_configs.append(config)

    def shutdown(self) -> None:
        self.shutdown_called = True

    def get_audio_levels(self) -> tuple[float, float]:
        return 0.4, 0.6


class TestUIAndEnvPersistence(unittest.TestCase):
    def test_save_and_reload_env_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            cfg = AlfredConfig(
                gemini_api_key="sk-test-secret-123",
                voice_name="Aoede",
                thinking_level="HIGH",
                planner_model="gemini-4-neon",
                live_model="gemini-4-live",
                screen_fps=0.75,
                focus_settle_ms=350,
                audio_input_device=2,
                audio_output_device=5,
                start_minimized=True,
            )
            with patch.dict(os.environ, {}, clear=True):
                save_config_to_env(cfg, env_path)
                self.assertTrue(env_path.exists())

                raw = read_raw_env_settings(env_path)
                self.assertEqual(raw["GEMINI_API_KEY"], "sk-test-secret-123")
                self.assertEqual(raw["VOICE_NAME"], "Aoede")
                self.assertEqual(raw["PLANNER_MODEL"], "gemini-4-neon")
                self.assertEqual(raw["LIVE_MODEL"], "gemini-4-live")
                self.assertEqual(raw["AUDIO_INPUT_DEVICE"], "2")
                self.assertEqual(raw["AUDIO_OUTPUT_DEVICE"], "5")
                self.assertEqual(raw["START_MINIMIZED"], "true")

                loaded = load_config(env_file=env_path, override=True)
                self.assertEqual(loaded.gemini_api_key, "sk-test-secret-123")
                self.assertEqual(loaded.voice_name, "Aoede")
                self.assertEqual(loaded.thinking_level, "HIGH")
                self.assertEqual(loaded.planner_model, "gemini-4-neon")
                self.assertEqual(loaded.live_model, "gemini-4-live")
                self.assertEqual(loaded.screen_fps, 0.75)
                self.assertEqual(loaded.focus_settle_ms, 350)
                self.assertEqual(loaded.audio_input_device, 2)
                self.assertEqual(loaded.audio_output_device, 5)
                self.assertTrue(loaded.start_minimized)

    def test_device_parsing_and_matching(self) -> None:
        self.assertIsNone(parse_device_selection(DEFAULT_AUDIO_LABEL))
        self.assertIsNone(parse_device_selection(""))
        self.assertEqual(parse_device_selection("3: USB Microphone"), 3)
        self.assertEqual(parse_device_selection("7"), 7)

        opts = [DEFAULT_AUDIO_LABEL, "1: Built-in Mic", "3: USB Microphone"]
        self.assertEqual(match_device_label("3", opts), "3: USB Microphone")
        self.assertEqual(match_device_label("", opts), DEFAULT_AUDIO_LABEL)

    def test_tray_icon_image_builds(self) -> None:
        img = build_tray_icon_image()
        self.assertEqual(img.size, (64, 64))
        self.assertEqual(img.mode, "RGBA")

    def test_parse_args_headless_flag(self) -> None:
        default_args = parse_args([])
        self.assertFalse(default_args.headless)
        headless_args = parse_args(["--headless", "--env-file", "custom.env"])
        self.assertTrue(headless_args.headless)
        self.assertEqual(headless_args.env_file, "custom.env")

    def test_ui_smoke_construct_update_and_destroy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            controller = _DummyController()
            app = AlfredUI(controller=controller, env_file=env_path, enable_tray=False)
            try:
                for state, detail in (
                    ("IDLE", ""),
                    ("LISTENING", ""),
                    ("SPEAKING", ""),
                    ("PLANNING", "Helium planning..."),
                    ("EXECUTING_TOOL", "open_url"),
                    ("MUTED", ""),
                    ("ERROR", "offline"),
                ):
                    app.set_status(state, detail)
                    app.visualizer.step(0.5, 0.7, dt=0.016)
                    self.assertGreater(len(app.visualizer.find_all()), 0)

                self.assertEqual(normalize_agent_state("Running Tool"), "EXECUTING_TOOL")
                self.assertEqual(short_planner_label("gemini-4-helium"), "Helium")
                self.assertEqual(short_planner_label("gemini-4-hydrogen"), "Hydrogen")

                # Verify 60 FPS loop pauses & mic mutes when hidden to tray, and resumes & unmutes when shown
                self.assertTrue(app._anim_running)
                app.hide_bar()
                self.assertFalse(app._anim_running)
                self.assertIsNone(app._anim_after_id)
                self.assertTrue(controller.muted)
                self.assertFalse(app.is_bar_visible())

                # Ctrl+Shift+M does not toggle mute while hidden
                app.handle_mute_hotkey()
                self.assertTrue(controller.muted)

                # Show bar resumes animation and unmutes mic
                app.show_bar()
                self.assertTrue(app._anim_running)
                self.assertFalse(controller.muted)
                self.assertTrue(app.is_bar_visible())

                # Ctrl+Shift+M toggles mute when visible
                app.handle_mute_hotkey()
                self.assertTrue(controller.muted)
                app.handle_mute_hotkey()
                self.assertFalse(controller.muted)

                app.set_muted_visual(True)
                app.append_log("You: Open Notepad")
                app.toggle_activity_log()
                app.root.update_idletasks()
                self.assertTrue(app._log_expanded)
                app._on_stop_clicked()
                self.assertEqual(controller.cancelled_calls, 1)

                # Esc cancels active actions first; if none are active, hides bar to tray
                app.handle_escape_hotkey()
                self.assertEqual(controller.cancelled_calls, 2)
                self.assertTrue(app.is_bar_visible())

                controller.cancel_actions = lambda: 0  # type: ignore[method-assign]
                app.handle_escape_hotkey()
                self.assertFalse(app.is_bar_visible())
                self.assertTrue(controller.muted)
            finally:
                app.quit_app()
            self.assertTrue(controller.shutdown_called)


if __name__ == "__main__":
    unittest.main()
