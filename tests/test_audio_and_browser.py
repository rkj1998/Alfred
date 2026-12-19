"""Unit tests for half-duplex echo suppression and browser CDP fallback."""

from __future__ import annotations

import asyncio
import os
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from audio_io import AudioIO, compute_rms_level
from config import load_config
from tools.browser import BrowserController


class TestAudioHalfDuplex(unittest.IsolatedAsyncioTestCase):
    async def test_suppresses_mic_during_playback_and_200ms_tail(self) -> None:
        loop = asyncio.get_running_loop()
        audio = AudioIO(loop=loop, half_duplex=True, echo_tail_seconds=0.2)
        audio._running = True

        # Enqueue speaker audio -> mic should be suppressed while buffer has data
        audio.enqueue_playback(b"\x01\x02" * 600)
        self.assertTrue(audio.is_playback_suppressed())
        audio._on_mic_data(b"\x10\x20" * 1600, 1600, None, None)
        await asyncio.sleep(0)
        self.assertTrue(audio.input_queue.empty())

        # Drain speaker buffer via speaker callback -> still suppressed during 200 ms tail
        out = bytearray(2400)
        audio._on_speaker_request(out, 1200, None, None)
        self.assertTrue(audio.is_playback_suppressed(now=time.monotonic()))

        # After 200 ms tail elapses -> mic resumes capturing
        self.assertFalse(audio.is_playback_suppressed(now=time.monotonic() + 0.25))
        audio._last_playback_time = time.monotonic() - 0.3
        audio._on_mic_data(b"\x10\x20" * 1600, 1600, None, None)
        await asyncio.sleep(0)
        self.assertFalse(audio.input_queue.empty())

    async def test_half_duplex_false_allows_full_duplex(self) -> None:
        loop = asyncio.get_running_loop()
        with patch.dict(os.environ, {"HALF_DUPLEX": "false", "GEMINI_API_KEY": "k"}, clear=True):
            cfg = load_config(env_file="nonexistent.env")
            self.assertFalse(cfg.half_duplex)
            audio = AudioIO(loop=loop)
            self.assertFalse(audio.half_duplex)

        audio._running = True
        audio.enqueue_playback(b"\x01\x02" * 600)
        self.assertFalse(audio.is_playback_suppressed())
        audio._on_mic_data(b"\x10\x20" * 1600, 1600, None, None)
        await asyncio.sleep(0)
        self.assertFalse(audio.input_queue.empty())

    async def test_rms_input_and_output_levels_track_pcm_energy(self) -> None:
        self.assertEqual(compute_rms_level(b""), 0.0)
        self.assertEqual(compute_rms_level(b"\x00\x00" * 100), 0.0)
        loud_pcm = np.full(1600, 12000, dtype=np.int16).tobytes()
        self.assertGreater(compute_rms_level(loud_pcm), 0.5)

        loop = asyncio.get_running_loop()
        audio = AudioIO(loop=loop, half_duplex=False)
        audio._running = True
        audio._on_mic_data(loud_pcm, 1600, None, None)
        self.assertGreater(audio.input_level, 0.0)

        audio.enqueue_playback(loud_pcm)
        out = bytearray(2400)
        audio._on_speaker_request(out, 1200, None, None)
        self.assertGreater(audio.output_level, 0.0)

        audio.clear_playback()
        self.assertEqual(audio.output_level, 0.0)


class TestBrowserCDPFallback(unittest.IsolatedAsyncioTestCase):
    async def test_open_url_falls_back_to_system_browser_when_cdp_unavailable(self) -> None:
        controller = BrowserController(cdp_url="http://127.0.0.1:9222")
        with (
            patch.object(controller, "_try_connect_cdp", new=AsyncMock(return_value=None)),
            patch("tools.browser.shutil.which", return_value=None),
            patch("tools.browser.os.path.exists", return_value=False),
            patch("tools.browser.webbrowser.open", return_value=True) as mock_webopen,
        ):
            result = await controller.open_url("example.com", new_tab=True)

        mock_webopen.assert_called_once_with("https://example.com", new=2)
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["cdp"])
        self.assertEqual(result["method"], "webbrowser_open")

    async def test_dom_tools_report_cdp_unavailable_without_launching_chromium(self) -> None:
        controller = BrowserController(cdp_url="http://127.0.0.1:9222")
        with patch.object(controller, "_try_connect_cdp", new=AsyncMock(return_value=None)):
            res = await controller.click_text("Sign in")
        self.assertEqual(res["status"], "error")
        self.assertFalse(res["cdp"])
        self.assertIn("9222", res["error"])


if __name__ == "__main__":
    unittest.main()
