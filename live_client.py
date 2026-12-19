"""Gemini 4 Live WebSocket client with native AUDIO, proactive video, and NON_BLOCKING tools."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, Callable

from google import genai
from google.genai import types

from audio_io import AudioIO
from config import AlfredConfig
from planner import (
    DELEGATION_HANDOFF_PHRASE,
    format_planner_thinking_detail,
    short_planner_label,
)
from screen_stream import ScreenStreamer
from tools import ToolRegistry, build_tool_declarations

logger = logging.getLogger(__name__)

ALFRED_SYSTEM_INSTRUCTION = """You are Alfred, a calm, capable, Windows-first desktop AI assistant.
You can see the user's Windows screen in real time and converse naturally via voice.

Guidelines:
- Keep spoken responses concise, clear, and conversational.
- NEVER narrate intermediate tool mechanics. Execute desktop and browser tools silently without saying "I am clicking", "I am going to click", "Let me type that", "Opening...", or describing every button press.
- Only speak to: (1) answer the user directly, (2) confirm a real completion or report a real failure/result, (3) ask a brief clarifying question when needed, or (4) briefly announce a complex handoff to the planner model.
- Use open_url(url, browser=...) for web navigation; pass browser="edge", "chrome", "firefox", or "default" whenever the user names a specific browser.
- Use run_saved_task(name) when the user asks to run one of their saved tasks or scripts.
- For multi-step web or UI interactions — such as clicking dynamic buttons inside Chrome/Edge, entering and submitting prompts in web apps (Gemini, ChatGPT, WhatsApp, etc.), or chaining multiple screen-dependent actions — hand off directly to delegate_complex_task(instruction) so the planner model (Helium) inspects a fresh high-resolution screenshot, executes each step, verifies the outcome, and stops immediately on failure.
- When handing off to delegate_complex_task, briefly acknowledge the handoff ("I am delegating this task to a more efficient model.") without stalling or delaying tool execution.
- Respect user safety: never attempt to bypass confirmation prompts for deleting files, sending messages, or running shell commands.
- If the user cancels an action (Esc), pauses Alfred, or interrupts you mid-sentence, stop immediately and wait quietly for the next instruction.
"""


def build_live_connect_config(
    config: AlfredConfig,
    resume_handle: str | None = None,
) -> types.LiveConnectConfig:
    """Construct a v1beta LiveConnectConfig tailored for gemini-4-live."""
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[types.Part(text=ALFRED_SYSTEM_INSTRUCTION)]
        ),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=config.voice_name
                )
            )
        ),
        thinking_config=types.ThinkingConfig(
            thinking_level=config.thinking_level.lower(),
        ),
        proactivity=types.ProactivityConfig(proactive_video=True),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        session_resumption=types.SessionResumptionConfig(handle=resume_handle),
        tools=[types.Tool(function_declarations=build_tool_declarations())],
    )


class LiveClient:
    """Manages the persistent gemini-4-live WebSocket session and streaming loops."""

    def __init__(
        self,
        client: genai.Client,
        config: AlfredConfig,
        audio_io: AudioIO,
        screen_streamer: ScreenStreamer,
        tool_registry: ToolRegistry,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._client = client
        self._config = config
        self._audio = audio_io
        self._screen = screen_streamer
        self._tools = tool_registry
        self._on_event = on_event

        self._session: Any = None
        self._send_lock = asyncio.Lock()
        self._resume_handle: str | None = None
        self._reconnect_event = asyncio.Event()
        self._running_tools = 0
        self._delegation_announced = False
        self._paused = False
        self.interaction_status: str = "IDLE"

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(payload)
            except Exception:
                logger.debug("Ignoring UI event callback error", exc_info=True)

    def _emit_ready_status(self) -> None:
        if self._paused:
            self._emit({"type": "status", "status": "PAUSED"})
        elif self._running_tools > 0:
            self._emit({"type": "status", "status": "EXECUTING_TOOL"})
        elif self._audio.is_muted:
            self._emit({"type": "status", "status": "MUTED"})
        else:
            self._emit({"type": "status", "status": "LISTENING"})

    @property
    def is_paused(self) -> bool:
        return self._paused

    async def set_paused(self, paused: bool) -> bool:
        """Pause or resume audio capture, playback, and screen streaming without dropping the session."""
        self._paused = bool(paused)
        if self._paused:
            self._screen.pause()
            self._audio.set_muted(True)
            self._audio.clear_playback()
            if self._session is not None:
                try:
                    async with self._send_lock:
                        await self._session.send_realtime_input(audio_stream_end=True)
                except Exception:
                    logger.debug("Ignoring audio_stream_end error on pause", exc_info=True)
            self._emit({"type": "paused", "paused": True})
            self._emit({"type": "status", "status": "PAUSED"})
        else:
            self._screen.resume()
            self._audio.set_muted(False)
            self._emit({"type": "paused", "paused": False})
            self._emit_ready_status()
        return self._paused

    def request_reconnect(self, *, clear_resume_handle: bool = False) -> None:
        """Trigger a clean Live WebSocket reconnect."""
        if clear_resume_handle:
            self._resume_handle = None
        self._reconnect_event.set()

    async def notify_mute_changed(self, muted: bool) -> None:
        """Flush buffered server VAD audio when user mutes the mic via Ctrl+Space."""
        if self._session is not None:
            self._emit_ready_status()
        if not muted or self._session is None:
            return
        try:
            async with self._send_lock:
                await self._session.send_realtime_input(audio_stream_end=True)
        except Exception:
            logger.debug("Ignoring audio_stream_end error on mute", exc_info=True)

    async def announce_delegation(self, phrase: str = DELEGATION_HANDOFF_PHRASE) -> bool:
        """Instruct the active Live session to speak a delegation handoff cue if not already announcing it."""
        if self._session is None or self._delegation_announced:
            return False
        self._delegation_announced = True
        try:
            async with self._send_lock:
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                text=(
                                    "[System Notice] Immediately say aloud to the user, "
                                    f'verbatim and concisely: "{phrase}"'
                                )
                            )
                        ],
                    ),
                    turn_complete=True,
                )
            return True
        except Exception:
            logger.debug("Ignoring delegation handoff announcement error", exc_info=True)
            return False

    async def send_progress_update(self, message: str) -> None:
        """Send a non-interrupting planner progress update to the active Live session."""
        if self._session is None:
            return
        try:
            async with self._send_lock:
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=f"[Planner Progress] {message}")],
                    ),
                    turn_complete=False,
                )
        except Exception:
            logger.debug("Ignoring progress update send error", exc_info=True)

    async def _send_audio_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set() and not self._reconnect_event.is_set():
            try:
                pcm_chunk = await asyncio.wait_for(self._audio.input_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue

            if self._session is None:
                continue
            async with self._send_lock:
                await self._session.send_realtime_input(
                    audio=types.Blob(data=pcm_chunk, mime_type="audio/pcm;rate=16000")
                )

    async def _send_video_frame(self, jpeg_bytes: bytes) -> None:
        if self._session is None or self._reconnect_event.is_set():
            return
        async with self._send_lock:
            await self._session.send_realtime_input(
                video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
            )

    async def _run_tool_call(self, call: types.FunctionCall) -> None:
        call_id = call.id or ""
        call_name = call.name or ""
        call_args = dict(call.args or {})
        logger.info("Executing NON_BLOCKING tool: %s(%s)", call_name, call_args)

        self._running_tools += 1
        if call_name == "delegate_complex_task":
            planner_label = short_planner_label(self._config.planner_model)
            self._emit(
                {
                    "type": "status",
                    "status": "PLANNING",
                    "detail": f"{planner_label} planning...",
                    "detail_text": format_planner_thinking_detail(self._config.planner_model),
                }
            )
            await self.announce_delegation()
        else:
            self._emit({"type": "status", "status": "EXECUTING_TOOL", "detail": call_name})
        self._emit(
            {
                "type": "tool",
                "name": call_name,
                "args": call_args,
                "state": "start",
            }
        )
        try:
            result = await self._tools.execute_tool(call_name, call_args)
        finally:
            self._running_tools = max(0, self._running_tools - 1)
            if call_name == "delegate_complex_task":
                self._delegation_announced = False

        self._emit(
            {
                "type": "tool",
                "name": call_name,
                "args": call_args,
                "state": "done",
                "status": str(result.get("status", "ok")),
            }
        )
        if self._session is not None:
            self._emit_ready_status()

        if self._session is None:
            logger.debug("Session closed before tool response for %s could be sent", call_name)
            return

        # NOTE: Do NOT set `scheduling` on FunctionResponse when thinking_level is LOW/MEDIUM/HIGH
        response = types.FunctionResponse(
            id=call_id,
            name=call_name,
            response=result,
        )
        try:
            async with self._send_lock:
                await self._session.send_tool_response(function_responses=[response])
        except Exception:
            logger.warning("Failed to send tool response for %s", call_name, exc_info=True)

    async def _receive_loop(self, stop_event: asyncio.Event) -> None:
        # Wrap session.receive() in while-loop because receive() completes per turn.
        while not stop_event.is_set() and not self._reconnect_event.is_set():
            async for message in self._session.receive():
                if stop_event.is_set() or self._reconnect_event.is_set():
                    break

                # 1. Session resumption handle & GoAway notices
                if message.session_resumption_update:
                    update = message.session_resumption_update
                    if update.resumable and update.new_handle:
                        self._resume_handle = update.new_handle

                if message.go_away:
                    logger.warning(
                        "GoAway received (time_left=%s); reconnecting with session resumption.",
                        message.go_away.time_left,
                    )
                    self._reconnect_event.set()
                    break

                # 2. Tool call cancellations from server (e.g. on barge-in)
                if message.tool_call_cancellation and message.tool_call_cancellation.ids:
                    cancelled = self._tools.cancel_call_ids(
                        list(message.tool_call_cancellation.ids)
                    )
                    logger.info(
                        "Server cancelled %d in-flight tool call(s): %s",
                        cancelled,
                        message.tool_call_cancellation.ids,
                    )

                # 3. Asynchronous NON_BLOCKING tool calls
                if message.tool_call and message.tool_call.function_calls:
                    for call in message.tool_call.function_calls:
                        task = asyncio.create_task(
                            self._run_tool_call(call),
                            name=f"tool:{call.name}:{call.id}",
                        )
                        self._tools.register_task(call.id or call.name or str(id(task)), task)

                # 4. Server content: interaction_status, barge-in, transcripts, and 24 kHz audio
                sc = message.server_content
                if not sc:
                    continue

                if sc.interaction_status is not None:
                    new_status = str(sc.interaction_status)
                    if "." in new_status:
                        new_status = new_status.split(".")[-1]
                    if new_status != self.interaction_status:
                        self.interaction_status = new_status
                        logger.info("[Live Status] %s", self.interaction_status)
                        if new_status == "IDLE":
                            self._emit_ready_status()

                if sc.interrupted is True:
                    logger.info("[Barge-in] Clearing speaker playback buffer")
                    self._audio.clear_playback()
                    self._emit_ready_status()

                if sc.input_transcription and sc.input_transcription.text:
                    text = sc.input_transcription.text.strip()
                    if text:
                        self._delegation_announced = False
                        logger.info("You: %s", text)
                        self._emit({"type": "transcript", "role": "You", "text": text})

                if sc.output_transcription and sc.output_transcription.text:
                    text = sc.output_transcription.text.strip()
                    if text:
                        if "delegat" in text.lower():
                            self._delegation_announced = True
                        logger.info("Alfred: %s", text)
                        self._emit({"type": "transcript", "role": "Alfred", "text": text})

                if sc.model_turn and sc.model_turn.parts:
                    if self._paused:
                        continue
                    has_audio = False
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            self._audio.enqueue_playback(part.inline_data.data)
                            has_audio = True
                    if has_audio and self._running_tools == 0:
                        self._emit({"type": "status", "status": "SPEAKING"})

    async def run(self, stop_event: asyncio.Event) -> None:
        """Connect to gemini-4-live and run streaming loops with automatic resumption."""
        backoff_seconds = 1.0
        while not stop_event.is_set():
            self._reconnect_event.clear()
            live_config = build_live_connect_config(
                self._config,
                resume_handle=self._resume_handle,
            )
            try:
                logger.info(
                    "Connecting to %s (api_version=%s, voice=%s, thinking_level=%s)...",
                    self._config.live_model,
                    self._config.api_version,
                    self._config.voice_name,
                    self._config.thinking_level,
                )
                async with self._client.aio.live.connect(
                    model=self._config.live_model,
                    config=live_config,
                ) as session:
                    self._session = session
                    backoff_seconds = 1.0
                    logger.info("Connected to %s. Alfred is listening.", self._config.live_model)
                    self._emit({"type": "log", "message": f"Connected to {self._config.live_model}"})
                    self._emit_ready_status()

                    session_stop = asyncio.Event()
                    audio_task = asyncio.create_task(
                        self._send_audio_loop(stop_event), name="live-audio-send"
                    )
                    video_task = asyncio.create_task(
                        self._screen.run(self._send_video_frame, session_stop),
                        name="live-video-send",
                    )
                    recv_task = asyncio.create_task(
                        self._receive_loop(stop_event), name="live-receive"
                    )

                    done, pending = await asyncio.wait(
                        {audio_task, video_task, recv_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    session_stop.set()
                    for task in pending:
                        task.cancel()
                    for task in pending:
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                    for task in done:
                        exc = task.exception()
                        if exc is not None and not isinstance(exc, asyncio.CancelledError):
                            raise exc
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if stop_event.is_set():
                    break
                logger.warning(
                    "Live session disconnected (%s). Reconnecting in %.1fs...",
                    exc,
                    backoff_seconds,
                )
                self._emit({"type": "status", "status": "ERROR", "detail": str(exc)})
                self._emit(
                    {
                        "type": "log",
                        "message": f"Disconnected ({exc}); reconnecting in {backoff_seconds:.0f}s...",
                    }
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff_seconds)
                except asyncio.TimeoutError:
                    pass
                backoff_seconds = min(backoff_seconds * 2.0, 15.0)
            finally:
                self._session = None
                self._audio.clear_playback()
