"""Unit tests for v1.1.0 voice preview, spoken delegation handoff, and planner detail callbacks."""

from __future__ import annotations

import asyncio
import json
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from google.genai import types

from audio_io import (
    OUTPUT_SAMPLE_RATE,
    VOICE_PREVIEW_SAMPLE_TEXT,
    clear_voice_preview_cache,
    get_or_synthesize_voice_preview,
    preview_voice,
    synthesize_voice_preview,
)
from config import AlfredConfig
from live_client import ALFRED_SYSTEM_INSTRUCTION, LiveClient
from planner import (
    DELEGATION_HANDOFF_PHRASE,
    PlannedStep,
    TaskPlan,
    TaskPlanner,
    format_planner_action_detail,
    format_planner_thinking_detail,
)
from tools.safety import ActionCancelledError
from ui import AlfredUI


class _DummyUIController:
    def __init__(self) -> None:
        self.event_queue: queue.SimpleQueue[dict] = queue.SimpleQueue()
        self.muted = False
        self.cancelled_calls = 0

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def set_muted(self, muted: bool) -> bool:
        self.muted = bool(muted)
        return self.muted

    def cancel_actions(self) -> int:
        self.cancelled_calls += 1
        return 1

    def reload_config(self, config: AlfredConfig) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def get_audio_levels(self) -> tuple[float, float]:
        return 0.0, 0.0


class TestVoicePreviewHelper(unittest.TestCase):
    def setUp(self) -> None:
        clear_voice_preview_cache()

    def tearDown(self) -> None:
        clear_voice_preview_cache()

    def test_preview_caches_per_voice_and_forwards_output_device(self) -> None:
        synth_calls: list[tuple[str, str, str, str]] = []
        played_calls: list[tuple[bytes, int, int | str | None]] = []

        def fake_synth(
            api_key: str,
            voice_name: str,
            *,
            live_model: str,
            sample_text: str,
        ) -> bytes:
            synth_calls.append((api_key, voice_name, live_model, sample_text))
            return f"pcm-{voice_name}".encode("utf-8")

        def fake_play(
            pcm_bytes: bytes,
            *,
            sample_rate: int,
            output_device: int | str | None,
        ) -> None:
            played_calls.append((pcm_bytes, sample_rate, output_device))

        cache: dict[str, bytes] = {}
        first = preview_voice(
            "test-api-key",
            "Aoede",
            output_device=4,
            cache=cache,
            synthesizer=fake_synth,
            player=fake_play,
        )
        second = preview_voice(
            "test-api-key",
            "Aoede",
            output_device=4,
            cache=cache,
            synthesizer=fake_synth,
            player=fake_play,
        )
        third = preview_voice(
            "test-api-key",
            "Charon",
            output_device=None,
            cache=cache,
            synthesizer=fake_synth,
            player=fake_play,
        )

        self.assertEqual(first, b"pcm-Aoede")
        self.assertEqual(second, b"pcm-Aoede")
        self.assertEqual(third, b"pcm-Charon")
        # Aoede synthesized only once; Charon synthesized once -> 2 total calls
        self.assertEqual(len(synth_calls), 2)
        self.assertEqual(synth_calls[0][1], "Aoede")
        self.assertEqual(synth_calls[0][3], VOICE_PREVIEW_SAMPLE_TEXT)
        self.assertEqual(synth_calls[1][1], "Charon")

        # Playback invoked all 3 times with the requested output device & 24kHz rate
        self.assertEqual(len(played_calls), 3)
        self.assertEqual(played_calls[0], (b"pcm-Aoede", OUTPUT_SAMPLE_RATE, 4))
        self.assertEqual(played_calls[1], (b"pcm-Aoede", OUTPUT_SAMPLE_RATE, 4))
        self.assertEqual(played_calls[2], (b"pcm-Charon", OUTPUT_SAMPLE_RATE, None))

    def test_synthesize_rejects_empty_api_key(self) -> None:
        with self.assertRaises(ValueError):
            synthesize_voice_preview("   ", "Puck")

    def test_get_or_synthesize_uses_default_voice_when_blank(self) -> None:
        cache: dict[str, bytes] = {}
        pcm = get_or_synthesize_voice_preview(
            "key",
            "  ",
            cache=cache,
            synthesizer=lambda _k, voice, **_kw: f"audio:{voice}".encode("utf-8"),
        )
        self.assertEqual(pcm, b"audio:Puck")
        self.assertIn("Puck", cache)


class TestPlannerDetailAndDelegationHandoff(unittest.IsolatedAsyncioTestCase):
    async def test_planner_emits_thinking_step_actions_and_clears_on_complete(self) -> None:
        cfg = AlfredConfig(gemini_api_key="test-key", planner_model="gemini-4-helium")
        events: list[dict] = []
        handoffs: list[str] = []

        plan = TaskPlan(
            summary="Open Notepad and type hello",
            steps=[
                PlannedStep(
                    tool="open_app",
                    args_json=json.dumps({"app_name": "notepad"}),
                    reason="Open Notepad",
                ),
                PlannedStep(
                    tool="type_text",
                    args_json=json.dumps({"text": "Hello", "press_enter": False}),
                    reason="Type greeting text",
                ),
            ],
        )

        client = MagicMock()
        client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(text=plan.model_dump_json())
        )
        screen = MagicMock()
        screen.capture_snapshot = AsyncMock(return_value=b"jpeg-bytes")

        tools = MagicMock()
        tools.os.get_desktop_state = AsyncMock(return_value={"windows": []})
        tools.browser.is_connected = False
        tools.execute_atomic = AsyncMock(return_value={"status": "ok"})

        async def on_handoff(phrase: str) -> None:
            handoffs.append(phrase)

        planner = TaskPlanner(
            client=client,
            config=cfg,
            screen_streamer=screen,
            tool_registry=tools,
            on_event=events.append,
            on_handoff=on_handoff,
        )

        result = await planner.delegate_complex_task(
            "Open Notepad and type Hello",
            cancel_event=asyncio.Event(),
        )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(handoffs, [DELEGATION_HANDOFF_PHRASE])

        status_events = [e for e in events if e.get("type") == "status"]
        self.assertEqual(status_events[0]["status"], "PLANNING")
        self.assertEqual(status_events[0]["detail"], "Helium planning...")
        self.assertEqual(
            status_events[0]["detail_text"],
            format_planner_thinking_detail("gemini-4-helium"),
        )
        self.assertEqual(
            status_events[1]["detail_text"],
            format_planner_action_detail("gemini-4-helium", "Open Notepad", 1, 2),
        )
        self.assertEqual(
            status_events[2]["detail_text"],
            format_planner_action_detail("gemini-4-helium", "Type greeting text", 2, 2),
        )
        # Final event clears the muted sub-label
        self.assertEqual(events[-1], {"type": "planner_detail", "detail_text": ""})

    async def test_planner_clears_detail_on_cancel(self) -> None:
        cfg = AlfredConfig(gemini_api_key="test-key", planner_model="gemini-4-hydrogen")
        events: list[dict] = []
        cancel_event = asyncio.Event()

        async def _cancel_during_snapshot(**_kwargs) -> bytes:
            cancel_event.set()
            return b"jpeg"

        client = MagicMock()
        screen = MagicMock()
        screen.capture_snapshot = AsyncMock(side_effect=_cancel_during_snapshot)
        tools = MagicMock()
        tools.os.get_desktop_state = AsyncMock(return_value={})
        tools.browser.is_connected = False

        planner = TaskPlanner(
            client=client,
            config=cfg,
            screen_streamer=screen,
            tool_registry=tools,
            on_event=events.append,
        )

        with self.assertRaises(ActionCancelledError):
            await planner.delegate_complex_task("Do something", cancel_event=cancel_event)

        self.assertEqual(events[0]["detail_text"], "Hydrogen is thinking...")
        self.assertEqual(events[-1], {"type": "planner_detail", "detail_text": ""})

    async def test_live_client_speaks_delegation_cue_and_deduplicates(self) -> None:
        self.assertIn("delegate_complex_task", ALFRED_SYSTEM_INSTRUCTION)
        self.assertIn(DELEGATION_HANDOFF_PHRASE, ALFRED_SYSTEM_INSTRUCTION)

        cfg = AlfredConfig(gemini_api_key="test-key", planner_model="gemini-4-helium")
        audio = MagicMock()
        audio.is_muted = False
        screen = MagicMock()
        tools = MagicMock()
        tools.execute_tool = AsyncMock(return_value={"status": "ok", "summary": "Done"})

        events: list[dict] = []
        live = LiveClient(
            client=MagicMock(),
            config=cfg,
            audio_io=audio,
            screen_streamer=screen,
            tool_registry=tools,
            on_event=events.append,
        )
        fake_session = MagicMock()
        fake_session.send_client_content = AsyncMock()
        fake_session.send_tool_response = AsyncMock()
        live._session = fake_session

        call = types.FunctionCall(
            id="call-42",
            name="delegate_complex_task",
            args={"instruction": "Open settings"},
        )
        await live._run_tool_call(call)

        # Delegation handoff cue sent immediately with the exact spoken phrase
        fake_session.send_client_content.assert_awaited_once()
        sent_kwargs = fake_session.send_client_content.await_args.kwargs
        self.assertTrue(sent_kwargs["turn_complete"])
        sent_text = sent_kwargs["turns"].parts[0].text
        self.assertIn(DELEGATION_HANDOFF_PHRASE, sent_text)

        # Status event emitted with dynamic thinking sub-label
        first_status = next(e for e in events if e.get("type") == "status")
        self.assertEqual(first_status["status"], "PLANNING")
        self.assertEqual(first_status["detail"], "Helium planning...")
        self.assertEqual(first_status["detail_text"], "Helium is thinking...")

        # If model already announced delegation in the same turn, do not send duplicate cue
        fake_session.send_client_content.reset_mock()
        live._delegation_announced = True
        sent = await live.announce_delegation()
        self.assertFalse(sent)
        fake_session.send_client_content.assert_not_awaited()


class TestUIPlannerSubLabelAndSettingsPreview(unittest.TestCase):
    def test_ui_detail_sub_label_updates_and_resets_on_idle_or_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            controller = _DummyUIController()
            app = AlfredUI(controller=controller, env_file=env_path, enable_tray=False)
            try:
                self.assertEqual(app.detail_text, "")

                app._handle_event(
                    {
                        "type": "status",
                        "status": "PLANNING",
                        "detail": "Helium planning...",
                        "detail_text": "Helium is thinking...",
                    }
                )
                self.assertEqual(app.detail_text, "Helium is thinking...")

                app._handle_event(
                    {
                        "type": "status",
                        "status": "EXECUTING_TOOL",
                        "detail": "click_text (2/4)",
                        "detail_text": "Helium action: Click Sign in (2/4)",
                    }
                )
                self.assertEqual(app.detail_text, "Helium action: Click Sign in (2/4)")

                # Esc cancellation immediately clears sub-label
                app.handle_escape_hotkey()
                self.assertEqual(app.detail_text, "")

                # Transitioning back to LISTENING/IDLE also clears sub-label
                app.set_status(
                    "PLANNING",
                    "Hydrogen planning...",
                    detail_text="Hydrogen is thinking...",
                )
                self.assertEqual(app.detail_text, "Hydrogen is thinking...")
                app.set_status("LISTENING")
                self.assertEqual(app.detail_text, "")

                # Settings window includes the compact Preview button next to VOICE_NAME
                app.open_settings()
                self.assertIsNotNone(app._settings_win)
                self.assertEqual(app._settings_win.voice_preview_btn.cget("text"), "Preview")
                app._settings_win.destroy()
            finally:
                app.quit_app()


if __name__ == "__main__":
    unittest.main()
