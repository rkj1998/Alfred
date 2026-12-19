"""Unit tests for Alfred configuration loading and validation."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from config import AlfredConfig, load_config


class TestConfig(unittest.TestCase):
    def test_defaults_and_clamping(self) -> None:
        cfg = AlfredConfig(
            gemini_api_key="test-key",
            screen_fps=2.5,
            focus_settle_ms=100,
        )
        self.assertEqual(cfg.thinking_level, "LOW")
        self.assertEqual(cfg.planner_model, "gemini-4-hydrogen")
        self.assertEqual(cfg.live_model, "gemini-4-live")
        self.assertEqual(cfg.api_version, "v1beta")
        self.assertEqual(cfg.screen_fps, 1.0)
        self.assertEqual(cfg.focus_settle_ms, 250)

    def test_settle_upper_bound(self) -> None:
        cfg = AlfredConfig(gemini_api_key="test-key", focus_settle_ms=900)
        self.assertEqual(cfg.focus_settle_ms, 400)

    def test_invalid_thinking_level_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AlfredConfig(gemini_api_key="test-key", thinking_level="XHIGH")  # type: ignore[arg-type]

    def test_missing_api_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AlfredConfig(gemini_api_key="")

    def test_load_config_from_env(self) -> None:
        env = {
            "GEMINI_API_KEY": "abc123",
            "VOICE_NAME": "Kore",
            "THINKING_LEVEL": "medium",
            "PLANNER_MODEL": "gemini-4-neon",
            "SCREEN_FPS": "0.8",
            "FOCUS_SETTLE_MS": "350",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = load_config(env_file="nonexistent.env")
        self.assertEqual(cfg.gemini_api_key, "abc123")
        self.assertEqual(cfg.voice_name, "Kore")
        self.assertEqual(cfg.thinking_level, "MEDIUM")
        self.assertEqual(cfg.planner_model, "gemini-4-neon")
        self.assertEqual(cfg.screen_fps, 0.8)
        self.assertEqual(cfg.focus_settle_ms, 350)


if __name__ == "__main__":
    unittest.main()
