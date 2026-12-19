"""Screen capture and <= 1 FPS JPEG streaming using mss and Pillow."""

from __future__ import annotations

import asyncio
import io
import logging
import time
from typing import Awaitable, Callable

import mss
from PIL import Image

logger = logging.getLogger(__name__)


def capture_screen_jpeg_sync(
    max_width: int = 1280,
    quality: int = 75,
    monitor_index: int = 1,
) -> bytes:
    """Capture a Windows monitor with mss, resize via Pillow, and return JPEG bytes."""
    with mss.mss() as sct:
        monitors = sct.monitors
        idx = monitor_index if 0 <= monitor_index < len(monitors) else 1
        raw = sct.grab(monitors[idx])
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    if img.width > max_width:
        scale = max_width / float(img.width)
        new_height = max(1, int(round(img.height * scale)))
        img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


class ScreenStreamer:
    """Streams resized JPEG desktop frames at <= 1 FPS and serves fresh snapshots."""

    def __init__(
        self,
        fps: float = 0.5,
        max_width: int = 1280,
        quality: int = 75,
        monitor_index: int = 1,
    ) -> None:
        self.fps = min(1.0, max(0.05, fps))
        self.max_width = max_width
        self.quality = quality
        self.monitor_index = monitor_index
        self._paused = False

    @property
    def interval_seconds(self) -> float:
        return 1.0 / self.fps

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    async def capture_snapshot(
        self,
        max_width: int | None = None,
        quality: int | None = None,
    ) -> bytes:
        """Capture a fresh JPEG frame off the event loop."""
        return await asyncio.to_thread(
            capture_screen_jpeg_sync,
            max_width or self.max_width,
            quality or self.quality,
            self.monitor_index,
        )

    async def run(
        self,
        on_frame: Callable[[bytes], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        """Continuously capture and emit JPEG frames at <= 1 FPS until stop_event is set."""
        logger.info(
            "Screen streamer started (%.2f FPS, max_width=%d, quality=%d)",
            self.fps,
            self.max_width,
            self.quality,
        )
        while not stop_event.is_set():
            started = time.monotonic()
            if not self._paused:
                try:
                    jpeg_bytes = await self.capture_snapshot()
                    await on_frame(jpeg_bytes)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("Screen capture/send failed", exc_info=True)

            elapsed = time.monotonic() - started
            wait_time = max(0.05, self.interval_seconds - elapsed)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=wait_time)
            except asyncio.TimeoutError:
                continue
        logger.info("Screen streamer stopped")
