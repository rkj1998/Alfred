"""Bidirectional raw PCM audio I/O using sounddevice with barge-in support."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import deque
from typing import Callable

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM
INPUT_BLOCK_FRAMES = 1600  # 100 ms at 16 kHz (3200 bytes)
OUTPUT_BLOCK_FRAMES = 1200  # 50 ms at 24 kHz (2400 bytes)
DEFAULT_ECHO_TAIL_SECONDS = 0.200  # 200 ms tail after speaker playback finishes
RMS_ATTACK_ALPHA = 0.45
RMS_DECAY_ALPHA = 0.22
VOICE_PREVIEW_SAMPLE_TEXT = "Hello, I'm Alfred. Ready when you are."
VOICE_PREVIEW_TIMEOUT_SECONDS = 20.0

_VOICE_PREVIEW_CACHE: dict[str, bytes] = {}
_VOICE_PREVIEW_CACHE_LOCK = threading.Lock()


def compute_rms_level(pcm_bytes: bytes) -> float:
    """Compute perceptual normalized RMS amplitude (0.0 to 1.0) from 16-bit LE PCM."""
    if not pcm_bytes:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32)
    rms = float(np.sqrt(np.mean(samples * samples))) / 32768.0
    if rms <= 1e-6:
        return 0.0
    # Gentle perceptual curve so normal speech maps clearly into 0.0..1.0
    return min(1.0, max(0.0, (rms * 4.5) ** 0.75))


def _smooth_level(current: float, target: float) -> float:
    alpha = RMS_ATTACK_ALPHA if target > current else RMS_DECAY_ALPHA
    updated = current + (target - current) * alpha
    return 0.0 if updated < 0.002 else min(1.0, updated)


def _env_half_duplex_default() -> bool:
    raw = os.getenv("HALF_DUPLEX", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


class AudioIO:
    """Manages 16 kHz mono mic input and 24 kHz mono speaker output."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        on_mute_change: Callable[[bool], None] | None = None,
        half_duplex: bool | None = None,
        echo_tail_seconds: float = DEFAULT_ECHO_TAIL_SECONDS,
    ) -> None:
        self._loop = loop
        self._input_device = input_device
        self._output_device = output_device
        self._on_mute_change = on_mute_change
        self.half_duplex = (
            _env_half_duplex_default() if half_duplex is None else bool(half_duplex)
        )
        self._echo_tail_seconds = max(0.0, float(echo_tail_seconds))

        self.input_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
        self._output_lock = threading.Lock()
        self._output_chunks: deque[bytes] = deque()
        self._output_buffer = bytearray()
        self._last_playback_time: float = 0.0
        self._input_level: float = 0.0
        self._output_level: float = 0.0

        self._muted = threading.Event()
        self._running = False
        self._input_stream: sd.RawInputStream | None = None
        self._output_stream: sd.RawOutputStream | None = None

    @property
    def input_level(self) -> float:
        """Smoothed incoming microphone RMS level in [0.0, 1.0]."""
        return self._input_level

    @property
    def output_level(self) -> float:
        """Smoothed outgoing speaker RMS level in [0.0, 1.0]."""
        return self._output_level

    @property
    def is_muted(self) -> bool:
        return self._muted.is_set()

    def set_muted(self, muted: bool) -> bool:
        """Set microphone mute state. Returns the new state."""
        was_muted = self._muted.is_set()
        if muted:
            self._muted.set()
        else:
            self._muted.clear()
        if was_muted != muted and self._on_mute_change is not None:
            self._loop.call_soon_threadsafe(self._on_mute_change, muted)
        return muted

    def toggle_mute(self) -> bool:
        """Toggle microphone mute state and return the new state."""
        return self.set_muted(not self.is_muted)

    def start(self) -> None:
        """Open and start both microphone and speaker PCM streams."""
        if self._running:
            return

        self._input_stream = sd.RawInputStream(
            samplerate=INPUT_SAMPLE_RATE,
            blocksize=INPUT_BLOCK_FRAMES,
            device=self._input_device,
            channels=CHANNELS,
            dtype="int16",
            callback=self._on_mic_data,
        )
        self._output_stream = sd.RawOutputStream(
            samplerate=OUTPUT_SAMPLE_RATE,
            blocksize=OUTPUT_BLOCK_FRAMES,
            device=self._output_device,
            channels=CHANNELS,
            dtype="int16",
            callback=self._on_speaker_request,
        )
        self._input_stream.start()
        self._output_stream.start()
        self._running = True
        logger.info(
            "Audio streams started (in=%dHz mono PCM16, out=%dHz mono PCM16)",
            INPUT_SAMPLE_RATE,
            OUTPUT_SAMPLE_RATE,
        )

    def stop(self) -> None:
        """Stop and close audio streams cleanly."""
        self._running = False
        self._input_level = 0.0
        self._output_level = 0.0
        self.clear_playback()
        for stream in (self._input_stream, self._output_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    logger.debug("Ignoring error while closing audio stream", exc_info=True)
        self._input_stream = None
        self._output_stream = None
        logger.info("Audio streams stopped")

    def enqueue_playback(self, pcm_bytes: bytes) -> None:
        """Append 24 kHz 16-bit mono PCM bytes to the speaker buffer."""
        if not pcm_bytes:
            return
        with self._output_lock:
            self._output_chunks.append(pcm_bytes)
            self._last_playback_time = time.monotonic()

    def clear_playback(self) -> None:
        """Immediately flush all queued speaker audio (used on barge-in)."""
        with self._output_lock:
            self._output_chunks.clear()
            self._output_buffer.clear()
            self._last_playback_time = 0.0
        self._output_level = 0.0

    def is_playback_suppressed(self, now: float | None = None) -> bool:
        """Return True if mic capture should be suppressed due to active speaker playback + tail."""
        if not self.half_duplex:
            return False
        current = time.monotonic() if now is None else now
        with self._output_lock:
            if self._output_chunks or self._output_buffer:
                return True
            if self._last_playback_time > 0.0 and (
                current - self._last_playback_time
            ) < self._echo_tail_seconds:
                return True
        return False

    def _enqueue_mic_chunk_threadsafe(self, data: bytes) -> None:
        if self.input_queue.full():
            try:
                self.input_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.input_queue.put_nowait(data)
        except asyncio.QueueFull:
            pass

    def _on_mic_data(self, indata: bytes, frames: int, time_info, status) -> None:
        if status:
            logger.debug("Mic stream status: %s", status)
        if not self._running or self._muted.is_set() or self.is_playback_suppressed():
            self._input_level = _smooth_level(self._input_level, 0.0)
            return
        chunk = bytes(indata)
        self._input_level = _smooth_level(self._input_level, compute_rms_level(chunk))
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._enqueue_mic_chunk_threadsafe, chunk)

    def _on_speaker_request(self, outdata: bytearray, frames: int, time_info, status) -> None:
        if status:
            logger.debug("Speaker stream status: %s", status)

        bytes_needed = frames * CHANNELS * SAMPLE_WIDTH_BYTES
        played_chunk: bytes = b""
        with self._output_lock:
            while len(self._output_buffer) < bytes_needed and self._output_chunks:
                self._output_buffer.extend(self._output_chunks.popleft())

            available = min(len(self._output_buffer), bytes_needed)
            if available > 0:
                played_chunk = bytes(self._output_buffer[:available])
                outdata[:available] = played_chunk
                del self._output_buffer[:available]
                self._last_playback_time = time.monotonic()
            if available < bytes_needed:
                outdata[available:bytes_needed] = b"\x00" * (bytes_needed - available)

        if played_chunk:
            self._output_level = _smooth_level(
                self._output_level,
                compute_rms_level(played_chunk),
            )
        else:
            self._output_level = _smooth_level(self._output_level, 0.0)


def play_pcm_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = OUTPUT_SAMPLE_RATE,
    output_device: int | str | None = None,
) -> None:
    """Play 16-bit mono PCM bytes synchronously on the selected sounddevice output."""
    if not pcm_bytes:
        return
    usable = len(pcm_bytes) - (len(pcm_bytes) % SAMPLE_WIDTH_BYTES)
    if usable <= 0:
        return
    with sd.RawOutputStream(
        samplerate=sample_rate,
        device=output_device,
        channels=CHANNELS,
        dtype="int16",
    ) as stream:
        stream.write(pcm_bytes[:usable])


def clear_voice_preview_cache() -> None:
    """Clear the in-memory voice preview PCM cache."""
    with _VOICE_PREVIEW_CACHE_LOCK:
        _VOICE_PREVIEW_CACHE.clear()


async def _synthesize_voice_preview_async(
    api_key: str,
    voice_name: str,
    *,
    live_model: str = "gemini-4-live",
    sample_text: str = VOICE_PREVIEW_SAMPLE_TEXT,
    api_version: str = "v1beta",
) -> bytes:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": api_version},
    )
    live_config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
    )

    chunks = bytearray()
    async with client.aio.live.connect(model=live_model, config=live_config) as session:
        await session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "Speak the following greeting aloud verbatim and nothing else: "
                            f"{sample_text}"
                        )
                    )
                ],
            ),
            turn_complete=True,
        )
        async for message in session.receive():
            sc = message.server_content
            if sc and sc.model_turn and sc.model_turn.parts:
                for part in sc.model_turn.parts:
                    if part.inline_data and part.inline_data.data:
                        chunks.extend(part.inline_data.data)
            if sc and getattr(sc, "turn_complete", False):
                break
    return bytes(chunks)


def synthesize_voice_preview(
    api_key: str,
    voice_name: str,
    *,
    live_model: str = "gemini-4-live",
    sample_text: str = VOICE_PREVIEW_SAMPLE_TEXT,
    timeout: float = VOICE_PREVIEW_TIMEOUT_SECONDS,
) -> bytes:
    """Synthesize a short 24 kHz mono PCM16 voice preview via a single gemini-4-live turn."""
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ValueError("GEMINI_API_KEY is required to preview voices.")
    cleaned_voice = voice_name.strip() or "Puck"

    async def _run() -> bytes:
        return await asyncio.wait_for(
            _synthesize_voice_preview_async(
                cleaned_key,
                cleaned_voice,
                live_model=live_model.strip() or "gemini-4-live",
                sample_text=sample_text,
            ),
            timeout=timeout,
        )

    pcm_bytes = asyncio.run(_run())
    if not pcm_bytes:
        raise RuntimeError(f"No audio returned while previewing voice '{cleaned_voice}'.")
    return pcm_bytes


def get_or_synthesize_voice_preview(
    api_key: str,
    voice_name: str,
    *,
    live_model: str = "gemini-4-live",
    sample_text: str = VOICE_PREVIEW_SAMPLE_TEXT,
    cache: dict[str, bytes] | None = None,
    synthesizer: Callable[..., bytes] | None = None,
) -> bytes:
    """Return cached PCM preview audio for voice_name, synthesizing on first request."""
    cleaned_voice = voice_name.strip() or "Puck"
    target_cache = _VOICE_PREVIEW_CACHE if cache is None else cache

    with _VOICE_PREVIEW_CACHE_LOCK:
        cached = target_cache.get(cleaned_voice)
    if cached:
        return cached

    synth_fn = synthesize_voice_preview if synthesizer is None else synthesizer
    pcm_bytes = synth_fn(
        api_key,
        cleaned_voice,
        live_model=live_model,
        sample_text=sample_text,
    )
    if pcm_bytes:
        with _VOICE_PREVIEW_CACHE_LOCK:
            target_cache[cleaned_voice] = pcm_bytes
    return pcm_bytes


def preview_voice(
    api_key: str,
    voice_name: str,
    *,
    output_device: int | str | None = None,
    live_model: str = "gemini-4-live",
    sample_text: str = VOICE_PREVIEW_SAMPLE_TEXT,
    cache: dict[str, bytes] | None = None,
    synthesizer: Callable[..., bytes] | None = None,
    player: Callable[..., None] | None = None,
) -> bytes:
    """Fetch (or use cached) sample greeting audio for voice_name and play it."""
    pcm_bytes = get_or_synthesize_voice_preview(
        api_key,
        voice_name,
        live_model=live_model,
        sample_text=sample_text,
        cache=cache,
        synthesizer=synthesizer,
    )
    play_fn = play_pcm_bytes if player is None else player
    play_fn(pcm_bytes, sample_rate=OUTPUT_SAMPLE_RATE, output_device=output_device)
    return pcm_bytes
