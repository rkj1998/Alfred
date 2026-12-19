"""Alfred — Windows-first desktop AI agent entry point (GUI + --headless CLI)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import queue
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Callable

import keyboard
from google import genai

from audio_io import AudioIO
from config import AlfredConfig, default_env_path, load_config
from live_client import LiveClient
from planner import TaskPlanner
from screen_stream import ScreenStreamer
from tools import BrowserController, OSController, SafetyGuard, ToolRegistry
from workflows import WorkflowStore, default_workflows_path

logger = logging.getLogger("alfred")


def _configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


async def run_alfred(
    config: AlfredConfig,
    *,
    stop_event: asyncio.Event | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_ready: Callable[[AudioIO, ToolRegistry, LiveClient], None] | None = None,
    install_signal_handlers: bool = True,
    register_hotkeys: bool = True,
    workflows_path: str | Path | None = None,
) -> None:
    """Wire all Alfred subsystems, register global hotkeys, and run until stop_event is set."""
    loop = asyncio.get_running_loop()
    stop_event = stop_event or asyncio.Event()

    def _emit(payload: dict[str, Any]) -> None:
        if on_event is not None:
            try:
                on_event(payload)
            except Exception:
                logger.debug("Ignoring UI event callback error", exc_info=True)

    # Official google-genai SDK >= 3.2.0 pinned to v1beta for Gemini 4 Live
    client = genai.Client(
        api_key=config.gemini_api_key,
        http_options={"api_version": config.api_version},
    )

    safety = SafetyGuard(focus_settle_ms=config.focus_settle_ms)
    os_controller = OSController(safety=safety)
    browser_controller = BrowserController(cdp_url=config.chrome_cdp_url)
    screen_streamer = ScreenStreamer(
        fps=config.screen_fps,
        max_width=config.screen_max_width,
        quality=config.screen_jpeg_quality,
    )

    live_client_ref: list[LiveClient] = []

    def _on_mute_change(muted: bool) -> None:
        state = "MUTED" if muted else "LIVE"
        logger.info("Microphone is now %s", state)
        _emit({"type": "mute", "muted": muted})
        if live_client_ref:
            asyncio.create_task(live_client_ref[0].notify_mute_changed(muted))

    audio_io = AudioIO(
        loop=loop,
        input_device=config.audio_input_device,
        output_device=config.audio_output_device,
        on_mute_change=_on_mute_change,
        half_duplex=config.half_duplex,
    )

    workflow_store = WorkflowStore(path=workflows_path or default_workflows_path())
    tool_registry = ToolRegistry(
        os_controller=os_controller,
        browser_controller=browser_controller,
        safety_guard=safety,
        workflow_store=workflow_store,
    )

    planner = TaskPlanner(
        client=client,
        config=config,
        screen_streamer=screen_streamer,
        tool_registry=tool_registry,
        on_event=_emit,
    )
    tool_registry.set_planner_handler(planner.delegate_complex_task)

    live_client = LiveClient(
        client=client,
        config=config,
        audio_io=audio_io,
        screen_streamer=screen_streamer,
        tool_registry=tool_registry,
        on_event=_emit,
    )
    live_client_ref.append(live_client)
    planner.set_progress_callback(live_client.send_progress_update)
    planner.set_handoff_callback(live_client.announce_delegation)

    if on_ready is not None:
        on_ready(audio_io, tool_registry, live_client)

    # Global Windows hotkeys:
    # - Ctrl+Space: mute/unmute microphone
    # - Esc: cancel queued/running desktop & browser actions without closing voice socket
    def _handle_mute_hotkey() -> None:
        audio_io.toggle_mute()

    def _handle_cancel_hotkey() -> None:
        def _cancel() -> None:
            cancelled = tool_registry.cancel_all_actions()
            _emit({"type": "log", "message": f"[Esc] Cancelled {cancelled} active action(s)"})

        loop.call_soon_threadsafe(_cancel)

    hotkey_handles: list[Any] = []
    if register_hotkeys:
        try:
            hotkey_handles.append(
                keyboard.add_hotkey("ctrl+space", _handle_mute_hotkey, suppress=False)
            )
            hotkey_handles.append(
                keyboard.add_hotkey("esc", _handle_cancel_hotkey, suppress=False)
            )
            logger.info(
                "Global hotkeys active: [Ctrl+Space] Mute/Unmute Mic | [Esc] Cancel Desktop Actions | [Ctrl+C] Quit"
            )
        except Exception as exc:
            logger.warning("Could not register global hotkeys (%s). Continuing without hotkeys.", exc)

    if install_signal_handlers:
        def _request_shutdown(*_args: Any) -> None:
            if not stop_event.is_set():
                logger.info("Shutdown requested...")
                loop.call_soon_threadsafe(stop_event.set)

        try:
            signal.signal(signal.SIGINT, _request_shutdown)
            signal.signal(signal.SIGTERM, _request_shutdown)
        except (ValueError, OSError):
            pass

    try:
        audio_io.start()
    except Exception as exc:
        logger.error("Failed to start audio streams: %s", exc)
        _emit({"type": "status", "status": "ERROR", "detail": str(exc)})
        _emit({"type": "log", "message": f"Audio error: {exc}"})
        for handle in hotkey_handles:
            try:
                keyboard.remove_hotkey(handle)
            except Exception:
                pass
        return

    try:
        await live_client.run(stop_event)
    finally:
        stop_event.set()
        tool_registry.cancel_all_actions()
        for handle in hotkey_handles:
            try:
                keyboard.remove_hotkey(handle)
            except Exception:
                pass
        audio_io.stop()
        await browser_controller.close()
        logger.info("Alfred session stopped cleanly.")


class AlfredBackgroundRunner:
    """Runs Alfred's asyncio orchestrator in a background daemon thread for the desktop UI."""

    def __init__(
        self,
        initial_config: AlfredConfig | None = None,
        *,
        initial_muted: bool = False,
        env_file: str | Path | None = None,
    ) -> None:
        self.event_queue: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session_stop: asyncio.Event | None = None
        self._shutdown_requested = threading.Event()
        self._pending_config: AlfredConfig | None = initial_config
        self._config_changed = threading.Event()
        self._desired_muted = bool(initial_muted)
        self._paused = False
        self._workflows_path = default_workflows_path(env_file)

        self._audio_io: AudioIO | None = None
        self._tool_registry: ToolRegistry | None = None
        self._live_client: LiveClient | None = None

    def start(self) -> None:
        """Start the background daemon thread hosting the asyncio event loop."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._shutdown_requested.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="alfred-asyncio-worker",
            daemon=True,
        )
        self._thread.start()

    def _emit(self, payload: dict[str, Any]) -> None:
        self.event_queue.put(payload)

    def _on_session_ready(
        self,
        audio_io: AudioIO,
        tool_registry: ToolRegistry,
        live_client: LiveClient,
    ) -> None:
        with self._lock:
            self._audio_io = audio_io
            self._tool_registry = tool_registry
            self._live_client = live_client
            desired_muted = self._desired_muted
            desired_paused = self._paused
        if desired_paused:
            asyncio.create_task(live_client.set_paused(True))
        elif desired_muted:
            audio_io.set_muted(True)

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with self._lock:
            self._loop = loop
        try:
            loop.run_until_complete(self._supervisor())
        finally:
            with self._lock:
                self._loop = None
                self._audio_io = None
                self._tool_registry = None
                self._live_client = None
            loop.close()

    async def _supervisor(self) -> None:
        while not self._shutdown_requested.is_set():
            with self._lock:
                cfg = self._pending_config
                self._pending_config = None
            self._config_changed.clear()

            if cfg is None:
                self._emit({"type": "status", "status": "IDLE"})
                await asyncio.to_thread(self._config_changed.wait, 0.25)
                continue

            session_stop = asyncio.Event()
            with self._lock:
                self._session_stop = session_stop

            try:
                await run_alfred(
                    cfg,
                    stop_event=session_stop,
                    on_event=self._emit,
                    on_ready=self._on_session_ready,
                    install_signal_handlers=False,
                    register_hotkeys=False,
                    workflows_path=self._workflows_path,
                )
            except Exception as exc:
                logger.exception("Background Alfred session crashed")
                self._emit({"type": "status", "status": "ERROR", "detail": str(exc)})
                self._emit({"type": "log", "message": f"Session error: {exc}"})
            finally:
                with self._lock:
                    self._session_stop = None
                    self._audio_io = None
                    self._tool_registry = None
                    self._live_client = None

    def set_muted(self, muted: bool) -> bool:
        with self._lock:
            self._desired_muted = bool(muted)
            audio = self._audio_io
        if audio is None:
            return bool(muted)
        return audio.set_muted(bool(muted))

    def toggle_mute(self) -> bool:
        with self._lock:
            audio = self._audio_io
            if audio is None:
                self._desired_muted = not self._desired_muted
                return self._desired_muted
        muted = audio.toggle_mute()
        with self._lock:
            self._desired_muted = muted
        return muted

    def get_audio_levels(self) -> tuple[float, float]:
        """Return lock-free (input_level, output_level) floats in [0.0, 1.0]."""
        audio = self._audio_io
        if audio is None:
            return 0.0, 0.0
        return audio.input_level, audio.output_level

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause_agent(self) -> int:
        """Cancel all active actions, mute mic, and pause audio/screen streaming."""
        with self._lock:
            self._paused = True
            self._desired_muted = True
            loop = self._loop
            registry = self._tool_registry
            live = self._live_client
            audio = self._audio_io

        cancelled = 0
        if loop is not None and not loop.is_closed():
            if registry is not None:
                fut = asyncio.run_coroutine_threadsafe(
                    self._cancel_on_loop(registry),
                    loop,
                )
                try:
                    cancelled = int(fut.result(timeout=1.0))
                except Exception:
                    cancelled = 0
            if live is not None:
                asyncio.run_coroutine_threadsafe(live.set_paused(True), loop)
        if audio is not None:
            audio.set_muted(True)
            audio.clear_playback()
        self._emit({"type": "paused", "paused": True})
        self._emit({"type": "status", "status": "PAUSED"})
        return cancelled

    def resume_agent(self) -> None:
        """Resume audio/screen streaming and unmute mic from PAUSED state."""
        with self._lock:
            self._paused = False
            self._desired_muted = False
            loop = self._loop
            live = self._live_client
            audio = self._audio_io

        if loop is not None and live is not None and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(live.set_paused(False), loop)
        elif audio is not None:
            audio.set_muted(False)
        self._emit({"type": "paused", "paused": False})

    def run_saved_task(self, name: str) -> bool:
        """Trigger a saved task by name on the background asyncio loop."""
        with self._lock:
            loop = self._loop
            registry = self._tool_registry
        if loop is None or registry is None or loop.is_closed():
            return False

        async def _run() -> None:
            self._emit({"type": "log", "message": f"▶ Running saved task: {name}"})
            result = await registry.execute_tool("run_saved_task", {"name": name})
            status = result.get("status", "ok")
            if status == "ok":
                self._emit({"type": "log", "message": f"✓ Saved task '{name}' completed."})
            else:
                self._emit(
                    {
                        "type": "log",
                        "message": f"✗ Saved task '{name}' failed: {result.get('error', status)}",
                    }
                )

        asyncio.run_coroutine_threadsafe(_run(), loop)
        return True

    def cancel_actions(self) -> int:
        with self._lock:
            loop = self._loop
            registry = self._tool_registry
        if loop is None or registry is None or loop.is_closed():
            return 0
        fut = asyncio.run_coroutine_threadsafe(
            self._cancel_on_loop(registry),
            loop,
        )
        try:
            return int(fut.result(timeout=1.0))
        except Exception:
            return 0

    @staticmethod
    async def _cancel_on_loop(registry: ToolRegistry) -> int:
        return registry.cancel_all_actions()

    def reload_config(self, config: AlfredConfig) -> None:
        """Stop the active Live session (if any) and cleanly reconnect with new config."""
        with self._lock:
            self._pending_config = config
            loop = self._loop
            session_stop = self._session_stop
        self._config_changed.set()
        if loop is not None and session_stop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(session_stop.set)

    def shutdown(self) -> None:
        """Gracefully stop the background asyncio loop and worker thread."""
        self._shutdown_requested.set()
        self._config_changed.set()
        with self._lock:
            loop = self._loop
            session_stop = self._session_stop
            thread = self._thread
        if loop is not None and session_stop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(session_stop.set)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="alfred",
        description="Alfred — Windows-first desktop AI agent powered by Gemini 4 Live.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Alfred in CLI-only mode without the floating bar or system tray UI.",
    )
    parser.add_argument(
        "--env-file",
        default=str(default_env_path()),
        help="Path to the .env configuration file (default: .env).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    env_path = Path(args.env_file)

    if args.headless:
        try:
            config = load_config(env_file=env_path if env_path.exists() else None)
        except ValueError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 1
        _configure_logging(config.log_level)
        try:
            asyncio.run(run_alfred(config, workflows_path=default_workflows_path(env_path)))
        except KeyboardInterrupt:
            pass
        return 0

    # GUI mode (default): Tkinter runs on the main thread, asyncio in a background daemon thread
    initial_config: AlfredConfig | None = None
    startup_error: str | None = None
    try:
        initial_config = load_config(env_file=env_path if env_path.exists() else None)
        _configure_logging(initial_config.log_level)
    except ValueError as exc:
        _configure_logging("INFO")
        startup_error = str(exc)

    from ui import AlfredUI

    start_minimized = bool(initial_config.start_minimized) if initial_config is not None else False
    runner = AlfredBackgroundRunner(
        initial_config=initial_config,
        initial_muted=start_minimized,
        env_file=env_path,
    )
    runner.start()

    app = AlfredUI(
        controller=runner,
        env_file=env_path,
        start_minimized=start_minimized,
    )
    if startup_error:
        app.set_status("Error")
        app.append_log(f"Config needed: {startup_error}")
        app.append_log("Click the gear icon (⚙) to enter GEMINI_API_KEY and Save & Reconnect.")

    gui_hotkeys: list[Any] = []
    try:
        gui_hotkeys.append(
            keyboard.add_hotkey(
                "ctrl+space",
                lambda: app.root.after(0, app.toggle_bar_visibility),
                suppress=False,
            )
        )
        gui_hotkeys.append(
            keyboard.add_hotkey(
                "esc",
                lambda: app.root.after(0, app.handle_escape_hotkey),
                suppress=False,
            )
        )
        gui_hotkeys.append(
            keyboard.add_hotkey(
                "ctrl+shift+m",
                lambda: app.root.after(0, app.handle_mute_hotkey),
                suppress=False,
            )
        )
        logger.info(
            "Global hotkeys active: [Ctrl+Space] Show/Hide Alfred | [Ctrl+Shift+M] Mute/Unmute | [Esc] Cancel/Hide"
        )
    except Exception as exc:
        logger.warning("Could not register GUI global hotkeys (%s).", exc)

    try:
        app.run()
    finally:
        for handle in gui_hotkeys:
            try:
                keyboard.remove_hotkey(handle)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
