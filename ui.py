"""Modern dark-mode floating bar, Settings window, and pystray icon for Alfred."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Any, Callable, Protocol

import customtkinter as ctk
import pystray
import sounddevice as sd
from PIL import Image, ImageDraw

from audio_io import preview_voice
from config import (
    VALID_THINKING_LEVELS,
    AlfredConfig,
    _parse_bool,
    default_env_path,
    read_raw_env_settings,
    resource_path,
    save_config_to_env,
)

logger = logging.getLogger(__name__)

VOICE_OPTIONS = ["Puck", "Charon", "Kore", "Fenrir", "Aoede"]
PLANNER_MODEL_OPTIONS = [
    "gemini-4-hydrogen",
    "gemini-4-helium",
    "gemini-4-neon",
    "gemini-3.5-flash-lite",
]
LIVE_MODEL_OPTIONS = ["gemini-4-live"]

STATUS_COLORS: dict[str, tuple[str, str]] = {
    "IDLE": ("#8AB4F8", "#1A2233"),
    "LISTENING": ("#4285F4", "#12213A"),
    "SPEAKING": ("#A142F4", "#241638"),
    "PLANNING": ("#F28B82", "#311A2B"),
    "EXECUTING_TOOL": ("#34A853", "#122A1E"),
    "MUTED": ("#A855F7", "#251833"),
    "ERROR": ("#EF4444", "#331417"),
}

STATUS_DISPLAY_LABELS: dict[str, str] = {
    "IDLE": "Idle",
    "LISTENING": "Listening",
    "SPEAKING": "Speaking",
    "PLANNING": "Planning",
    "EXECUTING_TOOL": "Running",
    "MUTED": "Muted",
    "ERROR": "Error",
}

_STATE_ALIASES: dict[str, str] = {
    "idle": "IDLE",
    "listening": "LISTENING",
    "speaking": "SPEAKING",
    "planning": "PLANNING",
    "executing_tool": "EXECUTING_TOOL",
    "running tool": "EXECUTING_TOOL",
    "executing tool": "EXECUTING_TOOL",
    "muted": "MUTED",
    "error": "ERROR",
}

DEFAULT_AUDIO_LABEL = "System Default"
ANIMATION_INTERVAL_MS = 16  # ~60 FPS


def normalize_agent_state(raw_state: str) -> str:
    """Normalize display or canonical state strings to canonical Material state keys."""
    key = raw_state.strip().lower()
    return _STATE_ALIASES.get(key, raw_state.strip().upper() or "IDLE")


class BackendController(Protocol):
    """Thread-safe interface implemented by Alfred's background asyncio runtime."""

    event_queue: queue.SimpleQueue[dict[str, Any]]

    def toggle_mute(self) -> bool: ...
    def set_muted(self, muted: bool) -> bool: ...
    def cancel_actions(self) -> int: ...
    def reload_config(self, config: AlfredConfig) -> None: ...
    def shutdown(self) -> None: ...


class MaterialVisualizer(tk.Canvas):
    """60 FPS Google Material 3 Expressive-style audio & state visualizer canvas."""

    WIDTH = 116
    HEIGHT = 32
    BG_COLOR = "#111318"
    LISTENING_COLORS = (
        "#4285F4",
        "#5A95F5",
        "#74A7F7",
        "#8AB4F8",
        "#74A7F7",
        "#5A95F5",
        "#4285F4",
    )

    def __init__(self, master: Any, **kwargs: Any) -> None:
        super().__init__(
            master,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg=self.BG_COLOR,
            highlightthickness=0,
            bd=0,
            **kwargs,
        )
        self.state = "IDLE"
        self._phase = 0.0
        self._smooth_in = 0.0
        self._smooth_out = 0.0
        self._bar_heights = [0.16] * 7
        self._last_ts = time.perf_counter()

    def set_state(self, state: str) -> None:
        self.state = normalize_agent_state(state)

    def step(
        self,
        input_level: float = 0.0,
        output_level: float = 0.0,
        dt: float | None = None,
    ) -> None:
        """Advance spring/lerp physics and redraw the current state frame."""
        now = time.perf_counter()
        if dt is None:
            dt = now - self._last_ts
        self._last_ts = now
        dt = max(0.004, min(0.05, float(dt)))

        # Frame-rate-independent exponential smoothing (no jittery jumps)
        lerp_k = 1.0 - math.exp(-15.0 * dt)
        clamped_in = max(0.0, min(1.0, float(input_level)))
        clamped_out = max(0.0, min(1.0, float(output_level)))
        self._smooth_in += (clamped_in - self._smooth_in) * lerp_k
        self._smooth_out += (clamped_out - self._smooth_out) * lerp_k
        self._phase += dt

        self.delete("all")
        if self.state == "LISTENING":
            self._draw_listening(dt)
        elif self.state == "SPEAKING":
            self._draw_speaking()
        elif self.state == "PLANNING":
            self._draw_planning()
        elif self.state == "EXECUTING_TOOL":
            self._draw_executing_tool()
        elif self.state == "MUTED":
            self._draw_muted()
        elif self.state == "ERROR":
            self._draw_error()
        else:
            self._draw_idle()

    def _draw_idle(self) -> None:
        cx, cy = self.WIDTH / 2.0, self.HEIGHT / 2.0
        breath = 0.5 + 0.5 * math.sin(self._phase * 1.8)
        outer_r = 7.5 + 3.0 * breath
        inner_r = 4.2 + 1.4 * breath
        self.create_oval(
            cx - outer_r,
            cy - outer_r,
            cx + outer_r,
            cy + outer_r,
            outline="#2A4370",
            width=1.5,
        )
        self.create_oval(
            cx - inner_r,
            cy - inner_r,
            cx + inner_r,
            cy + inner_r,
            fill="#5F8CE6",
            outline="",
        )

    def _draw_listening(self, dt: float) -> None:
        cy = self.HEIGHT / 2.0
        count = 7
        spacing = 12.0
        start_x = (self.WIDTH - (count - 1) * spacing) / 2.0
        weights = (0.45, 0.72, 0.92, 1.0, 0.92, 0.72, 0.45)
        bar_lerp = 1.0 - math.exp(-18.0 * dt)

        for i in range(count):
            wave = 0.5 + 0.5 * math.sin(self._phase * 5.2 + i * 0.75)
            ambient = 0.14 + 0.08 * wave
            reactive = self._smooth_in * weights[i] * (0.72 + 0.28 * wave)
            target = min(1.0, max(ambient, reactive))
            self._bar_heights[i] += (target - self._bar_heights[i]) * bar_lerp

            half_h = 2.5 + self._bar_heights[i] * 10.5
            x = start_x + i * spacing
            self.create_line(
                x,
                cy - half_h,
                x,
                cy + half_h,
                fill=self.LISTENING_COLORS[i],
                width=5,
                capstyle=tk.ROUND,
            )

    def _draw_speaking(self) -> None:
        cy = self.HEIGHT / 2.0
        amp_base = 3.2 + self._smooth_out * 10.5
        layers = (
            ("#4285F4", 1.0, 2.2, 0.0, 2.2),
            ("#7C5CFA", 0.82, 2.8, 1.3, 2.0),
            ("#A142F4", 0.65, 3.5, 2.5, 1.8),
        )
        steps = 28
        pad_x = 6.0
        span = self.WIDTH - 2.0 * pad_x

        for color, scale, speed, phase_shift, width in layers:
            pts: list[float] = []
            for idx in range(steps + 1):
                t = idx / steps
                x = pad_x + t * span
                envelope = math.sin(t * math.pi)
                y = cy + (
                    amp_base
                    * scale
                    * envelope
                    * math.sin(t * math.pi * 3.0 - self._phase * speed * 2.2 + phase_shift)
                )
                pts.extend((x, y))
            self.create_line(pts, fill=color, width=width, smooth=True, splinesteps=8)

    def _draw_planning(self) -> None:
        cx, cy = self.WIDTH / 2.0, self.HEIGHT / 2.0
        segments = 48
        # Material 3 Expressive morphing wavy ring
        for color, base_r, wave_amp, lobes, speed, width in (
            ("#A142F4", 10.2, 2.0, 6, 3.4, 2.4),
            ("#F28B82", 7.2, 1.2, 5, -2.6, 1.6),
        ):
            pts: list[float] = []
            for i in range(segments + 1):
                theta = (i / segments) * 2.0 * math.pi
                r = base_r + wave_amp * math.sin(lobes * theta + self._phase * speed)
                rot = theta + self._phase * 1.1
                pts.extend((cx + r * math.cos(rot), cy + r * math.sin(rot)))
            self.create_line(pts, fill=color, width=width, smooth=True)

        dot_r = 2.2 + 0.6 * math.sin(self._phase * 4.5)
        self.create_oval(
            cx - dot_r,
            cy - dot_r,
            cx + dot_r,
            cy + dot_r,
            fill="#F8FAFC",
            outline="",
        )

    def _draw_executing_tool(self) -> None:
        cy = self.HEIGHT / 2.0
        pad_x = 8.0
        span = self.WIDTH - 2.0 * pad_x
        steps = 32

        # Crisp Material 3 horizontal wavy pulse
        base_pts: list[float] = []
        hi_pts: list[float] = []
        pulse_center = (self._phase * 0.95) % 1.0
        for idx in range(steps + 1):
            t = idx / steps
            x = pad_x + t * span
            y = cy + 4.8 * math.sin(t * math.pi * 5.0 - self._phase * 7.5)
            base_pts.extend((x, y))
            if abs(t - pulse_center) < 0.22:
                hi_pts.extend((x, y))

        self.create_line(base_pts, fill="#34A853", width=2.4, smooth=True)
        if len(hi_pts) >= 4:
            self.create_line(hi_pts, fill="#4DD0E1", width=3.2, smooth=True)

    def _draw_muted(self) -> None:
        cy = self.HEIGHT / 2.0
        self.create_line(
            18,
            cy,
            self.WIDTH - 18,
            cy,
            fill="#475569",
            width=4,
            capstyle=tk.ROUND,
        )
        cx = self.WIDTH / 2.0
        self.create_line(
            cx - 8,
            cy,
            cx + 8,
            cy,
            fill="#A855F7",
            width=4,
            capstyle=tk.ROUND,
        )

    def _draw_error(self) -> None:
        cy = self.HEIGHT / 2.0
        pulse = 0.5 + 0.5 * math.sin(self._phase * 4.0)
        half_w = 24.0 + 10.0 * pulse
        cx = self.WIDTH / 2.0
        self.create_line(
            cx - half_w,
            cy,
            cx + half_w,
            cy,
            fill="#EF4444" if pulse > 0.35 else "#F28B82",
            width=4,
            capstyle=tk.ROUND,
        )


def list_audio_devices() -> tuple[list[str], list[str]]:
    """Return formatted (input_devices, output_devices) lists from sounddevice."""
    inputs = [DEFAULT_AUDIO_LABEL]
    outputs = [DEFAULT_AUDIO_LABEL]
    try:
        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            name = str(dev.get("name", f"Device {idx}")).strip()
            label = f"{idx}: {name}"
            if int(dev.get("max_input_channels", 0)) > 0:
                inputs.append(label)
            if int(dev.get("max_output_channels", 0)) > 0:
                outputs.append(label)
    except Exception:
        logger.debug("Could not enumerate audio devices", exc_info=True)
    return inputs, outputs


def parse_device_selection(selection: str) -> int | str | None:
    """Convert a dropdown selection like '3: USB Mic' back to device index or None."""
    cleaned = selection.strip()
    if not cleaned or cleaned == DEFAULT_AUDIO_LABEL:
        return None
    if ":" in cleaned:
        prefix = cleaned.split(":", 1)[0].strip()
        if prefix.isdigit():
            return int(prefix)
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def match_device_label(raw_value: str, options: list[str]) -> str:
    """Find the dropdown label matching a stored .env AUDIO_*_DEVICE value."""
    cleaned = raw_value.strip()
    if not cleaned:
        return DEFAULT_AUDIO_LABEL
    for opt in options:
        if opt == cleaned or opt.startswith(f"{cleaned}:"):
            return opt
    return cleaned if cleaned in options else DEFAULT_AUDIO_LABEL


def build_tray_icon_image(accent_hex: str = "#38BDF8") -> Image.Image:
    """Load Alfred's bundled icon asset or fall back to a crisp 64x64 Pillow icon."""
    for rel in ("assets/alfred.ico", "assets/alfred.png"):
        icon_file = resource_path(rel)
        if icon_file.exists():
            try:
                with Image.open(icon_file) as loaded:
                    return loaded.convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)
            except Exception:
                logger.debug("Could not load tray icon %s", icon_file, exc_info=True)

    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, size - 4, size - 4), fill="#111318", outline=accent_hex, width=5)
    # Minimal geometric 'A' glyph
    draw.line((32, 17, 19, 46), fill="#F8FAFC", width=4)
    draw.line((32, 17, 45, 46), fill="#F8FAFC", width=4)
    draw.line((23, 37, 41, 37), fill=accent_hex, width=4)
    return img


class SettingsWindow(ctk.CTkToplevel):
    """Dark-mode Settings dialog that persists to .env and reconnects Alfred."""

    def __init__(
        self,
        master: ctk.CTk,
        env_file: Path,
        on_save: Callable[[AlfredConfig], None],
    ) -> None:
        super().__init__(master)
        self._env_file = env_file
        self._on_save = on_save

        self.title("Alfred Settings")
        self.geometry("500x645")
        self.resizable(False, False)
        self.configure(fg_color="#111318")
        self.attributes("-topmost", True)

        raw = read_raw_env_settings(self._env_file)
        in_devices, out_devices = list_audio_devices()

        container = ctk.CTkScrollableFrame(self, fg_color="#111318")
        container.pack(fill="both", expand=True, padx=16, pady=(14, 8))

        ctk.CTkLabel(
            container,
            text="Alfred Configuration",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#F8FAFC",
        ).pack(anchor="w", pady=(0, 12))

        # 1. Masked GEMINI_API_KEY
        self._add_label(container, "Gemini API Key (GEMINI_API_KEY)")
        key_row = ctk.CTkFrame(container, fg_color="transparent")
        key_row.pack(fill="x", pady=(0, 10))
        self.api_key_entry = ctk.CTkEntry(
            key_row,
            show="*",
            placeholder_text="Enter your GEMINI_API_KEY",
            fg_color="#1B1F2A",
            border_color="#2B3140",
        )
        self.api_key_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        if raw["GEMINI_API_KEY"]:
            self.api_key_entry.insert(0, raw["GEMINI_API_KEY"])

        self._show_key = False
        self._key_toggle_btn = ctk.CTkButton(
            key_row,
            text="Show",
            width=64,
            fg_color="#242A38",
            hover_color="#323A4E",
            command=self._toggle_api_key_visibility,
        )
        self._key_toggle_btn.pack(side="right")

        # 2. Voice dropdown + Preview button
        self._add_label(container, "Voice (VOICE_NAME)")
        voice_vals = list(VOICE_OPTIONS)
        if raw["VOICE_NAME"] and raw["VOICE_NAME"] not in voice_vals:
            voice_vals.insert(0, raw["VOICE_NAME"])
        voice_row = ctk.CTkFrame(container, fg_color="transparent")
        voice_row.pack(fill="x", pady=(0, 10))
        self.voice_combo = ctk.CTkComboBox(
            voice_row,
            values=voice_vals,
            fg_color="#1B1F2A",
            border_color="#2B3140",
            button_color="#2B3140",
        )
        self.voice_combo.set(raw["VOICE_NAME"] or "Puck")
        self.voice_combo.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self._preview_in_progress = False
        self.voice_preview_btn = ctk.CTkButton(
            voice_row,
            text="Preview",
            width=76,
            fg_color="#242A38",
            hover_color="#323A4E",
            command=self._handle_voice_preview,
        )
        self.voice_preview_btn.pack(side="right")

        # 3. Planner & Live Model dropdowns
        self._add_label(container, "Planner Model (PLANNER_MODEL)")
        planner_vals = list(PLANNER_MODEL_OPTIONS)
        if raw["PLANNER_MODEL"] and raw["PLANNER_MODEL"] not in planner_vals:
            planner_vals.insert(0, raw["PLANNER_MODEL"])
        self.planner_combo = ctk.CTkComboBox(
            container,
            values=planner_vals,
            fg_color="#1B1F2A",
            border_color="#2B3140",
            button_color="#2B3140",
        )
        self.planner_combo.set(raw["PLANNER_MODEL"] or "gemini-4-hydrogen")
        self.planner_combo.pack(fill="x", pady=(0, 10))

        self._add_label(container, "Live Model (LIVE_MODEL)")
        live_vals = list(LIVE_MODEL_OPTIONS)
        if raw["LIVE_MODEL"] and raw["LIVE_MODEL"] not in live_vals:
            live_vals.insert(0, raw["LIVE_MODEL"])
        self.live_combo = ctk.CTkComboBox(
            container,
            values=live_vals,
            fg_color="#1B1F2A",
            border_color="#2B3140",
            button_color="#2B3140",
        )
        self.live_combo.set(raw["LIVE_MODEL"] or "gemini-4-live")
        self.live_combo.pack(fill="x", pady=(0, 10))

        # 4. THINKING_LEVEL selector
        self._add_label(container, "Thinking Level (THINKING_LEVEL)")
        self.thinking_seg = ctk.CTkSegmentedButton(
            container,
            values=list(VALID_THINKING_LEVELS),
            fg_color="#1B1F2A",
            selected_color="#2563EB",
            unselected_color="#1B1F2A",
        )
        current_level = (
            raw["THINKING_LEVEL"]
            if raw["THINKING_LEVEL"] in VALID_THINKING_LEVELS
            else "LOW"
        )
        self.thinking_seg.set(current_level)
        self.thinking_seg.pack(fill="x", pady=(0, 12))

        # 5. SCREEN_FPS slider (0.1 to 1.0)
        try:
            fps_init = max(0.1, min(1.0, float(raw["SCREEN_FPS"])))
        except ValueError:
            fps_init = 0.5
        self._fps_label = self._add_label(
            container, f"Screen Stream Rate (SCREEN_FPS): {fps_init:.2f} FPS"
        )
        self.fps_slider = ctk.CTkSlider(
            container,
            from_=0.1,
            to=1.0,
            number_of_steps=18,
            command=self._on_fps_change,
        )
        self.fps_slider.set(fps_init)
        self.fps_slider.pack(fill="x", pady=(0, 12))

        # 6. FOCUS_SETTLE_MS slider (250 to 400)
        try:
            settle_init = max(250, min(400, int(float(raw["FOCUS_SETTLE_MS"]))))
        except ValueError:
            settle_init = 300
        self._settle_label = self._add_label(
            container, f"Window Focus Settle Delay (FOCUS_SETTLE_MS): {settle_init} ms"
        )
        self.settle_slider = ctk.CTkSlider(
            container,
            from_=250,
            to=400,
            number_of_steps=15,
            command=self._on_settle_change,
        )
        self.settle_slider.set(settle_init)
        self.settle_slider.pack(fill="x", pady=(0, 12))

        # 7. Audio Input & Output devices
        self._add_label(container, "Audio Input Device (AUDIO_INPUT_DEVICE)")
        self.audio_in_combo = ctk.CTkComboBox(
            container,
            values=in_devices,
            fg_color="#1B1F2A",
            border_color="#2B3140",
            button_color="#2B3140",
        )
        self.audio_in_combo.set(match_device_label(raw["AUDIO_INPUT_DEVICE"], in_devices))
        self.audio_in_combo.pack(fill="x", pady=(0, 10))

        self._add_label(container, "Audio Output Device (AUDIO_OUTPUT_DEVICE)")
        self.audio_out_combo = ctk.CTkComboBox(
            container,
            values=out_devices,
            fg_color="#1B1F2A",
            border_color="#2B3140",
            button_color="#2B3140",
        )
        self.audio_out_combo.set(match_device_label(raw["AUDIO_OUTPUT_DEVICE"], out_devices))
        self.audio_out_combo.pack(fill="x", pady=(0, 10))

        # 8. Start Minimized toggle
        self.start_minimized_var = tk.BooleanVar(
            value=_parse_bool(raw.get("START_MINIMIZED"), default=False)
        )
        self.start_minimized_switch = ctk.CTkSwitch(
            container,
            text="Start Minimized to System Tray (START_MINIMIZED)",
            variable=self.start_minimized_var,
            text_color="#CBD5E1",
            progress_color="#2563EB",
        )
        self.start_minimized_switch.pack(anchor="w", pady=(4, 8))

        self.error_label = ctk.CTkLabel(
            self,
            text="",
            text_color="#F87171",
            font=ctk.CTkFont(size=12),
        )
        self.error_label.pack(fill="x", padx=16)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=16, pady=(6, 14))
        ctk.CTkButton(
            footer,
            text="Cancel",
            width=100,
            fg_color="#242A38",
            hover_color="#323A4E",
            command=self.destroy,
        ).pack(side="left")
        ctk.CTkButton(
            footer,
            text="Save & Reconnect",
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self._handle_save,
        ).pack(side="right", fill="x", expand=True, padx=(10, 0))

    def _add_label(self, parent: Any, text: str) -> ctk.CTkLabel:
        lbl = ctk.CTkLabel(
            parent,
            text=text,
            text_color="#CBD5E1",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        lbl.pack(anchor="w", pady=(2, 4))
        return lbl

    def _toggle_api_key_visibility(self) -> None:
        self._show_key = not self._show_key
        self.api_key_entry.configure(show="" if self._show_key else "*")
        self._key_toggle_btn.configure(text="Hide" if self._show_key else "Show")

    def _handle_voice_preview(self) -> None:
        if self._preview_in_progress:
            return
        api_key = self.api_key_entry.get().strip()
        if not api_key:
            api_key = read_raw_env_settings(self._env_file).get("GEMINI_API_KEY", "").strip()
        if not api_key:
            self.error_label.configure(text="Enter GEMINI_API_KEY to preview voices.")
            return

        voice_name = self.voice_combo.get().strip() or "Puck"
        live_model = self.live_combo.get().strip() or "gemini-4-live"
        output_device = parse_device_selection(self.audio_out_combo.get())

        self._preview_in_progress = True
        self.error_label.configure(text="")
        self.voice_preview_btn.configure(state="disabled", text="Playing...")

        def _worker() -> None:
            err_msg = ""
            try:
                preview_voice(
                    api_key,
                    voice_name,
                    output_device=output_device,
                    live_model=live_model,
                )
            except Exception as exc:
                logger.warning("Voice preview failed for %s: %s", voice_name, exc)
                err_msg = f"Voice preview failed: {exc}"

            def _finish() -> None:
                self._preview_in_progress = False
                try:
                    if not self.winfo_exists():
                        return
                    self.voice_preview_btn.configure(state="normal", text="Preview")
                    if err_msg:
                        self.error_label.configure(text=err_msg)
                except tk.TclError:
                    pass

            try:
                self.after(0, _finish)
            except tk.TclError:
                self._preview_in_progress = False

        threading.Thread(
            target=_worker,
            name=f"alfred-voice-preview-{voice_name}",
            daemon=True,
        ).start()

    def _on_fps_change(self, value: float) -> None:
        self._fps_label.configure(
            text=f"Screen Stream Rate (SCREEN_FPS): {value:.2f} FPS"
        )

    def _on_settle_change(self, value: float) -> None:
        self._settle_label.configure(
            text=f"Window Focus Settle Delay (FOCUS_SETTLE_MS): {int(round(value))} ms"
        )

    def _handle_save(self) -> None:
        try:
            cfg = AlfredConfig(
                gemini_api_key=self.api_key_entry.get().strip(),
                voice_name=self.voice_combo.get().strip() or "Puck",
                thinking_level=self.thinking_seg.get().strip().upper(),  # type: ignore[arg-type]
                planner_model=self.planner_combo.get().strip() or "gemini-4-hydrogen",
                live_model=self.live_combo.get().strip() or "gemini-4-live",
                screen_fps=round(float(self.fps_slider.get()), 2),
                focus_settle_ms=int(round(float(self.settle_slider.get()))),
                audio_input_device=parse_device_selection(self.audio_in_combo.get()),
                audio_output_device=parse_device_selection(self.audio_out_combo.get()),
                start_minimized=bool(self.start_minimized_var.get()),
            )
        except ValueError as exc:
            self.error_label.configure(text=str(exc))
            return

        save_config_to_env(cfg, self._env_file)
        self._on_save(cfg)
        self.destroy()


class AlfredUI:
    """Compact always-on-top dark-mode floating bar + expandable log + pystray icon."""

    BAR_WIDTH = 620
    COLLAPSED_HEIGHT = 60
    EXPANDED_HEIGHT = 276
    DETAIL_ROW_HEIGHT = 22

    def __init__(
        self,
        controller: BackendController,
        env_file: str | Path | None = None,
        *,
        start_minimized: bool = False,
        enable_tray: bool = True,
    ) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self._controller = controller
        self._env_file = Path(env_file) if env_file is not None else default_env_path()
        self._enable_tray = enable_tray

        self._muted = False
        self._status = "IDLE"
        self._detail_text = ""
        self._log_expanded = False
        self._settings_win: SettingsWindow | None = None
        self._tray_icon: pystray.Icon | None = None
        self._drag_offset = (0, 0)
        self._closing = False
        self._anim_running = False
        self._anim_after_id: str | None = None

        self.root = ctk.CTk()
        self.root.title("Alfred")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(fg_color="#111318")
        self._apply_window_icon()

        screen_w = self.root.winfo_screenwidth()
        x_pos = max(20, (screen_w - self.BAR_WIDTH) // 2)
        self.root.geometry(f"{self.BAR_WIDTH}x{self.COLLAPSED_HEIGHT}+{x_pos}+24")

        self._build_layout()
        self.set_status("IDLE")

        if self._enable_tray:
            self._start_tray()

        self.root.protocol("WM_DELETE_WINDOW", self.hide_bar)
        self.root.after(60, self._poll_events)
        if start_minimized:
            self.hide_bar()
        else:
            self._start_animation_loop()

    def _apply_window_icon(self) -> None:
        ico_file = resource_path("assets/alfred.ico")
        if ico_file.exists():
            try:
                self.root.iconbitmap(str(ico_file))
            except Exception:
                logger.debug("Could not set window iconbitmap", exc_info=True)

    def _build_layout(self) -> None:
        self._outer = ctk.CTkFrame(
            self.root,
            fg_color="#111318",
            border_color="#2B3140",
            border_width=1,
            corner_radius=14,
        )
        self._outer.pack(fill="both", expand=True)

        # Top compact bar
        self._bar = ctk.CTkFrame(self._outer, fg_color="transparent", height=54)
        self._bar.pack(fill="x", padx=10, pady=6)
        self._bar.pack_propagate(False)

        # Drag handle + brand label
        self._brand = ctk.CTkLabel(
            self._bar,
            text="Alfred",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#F8FAFC",
            cursor="fleur",
        )
        self._brand.pack(side="left", padx=(4, 8))

        # 60 FPS Material 3 Expressive canvas visualizer
        self.visualizer = MaterialVisualizer(self._bar)
        self.visualizer.pack(side="left", padx=(0, 8), pady=6)

        for drag_widget in (self._bar, self._brand, self.visualizer):
            drag_widget.bind("<ButtonPress-1>", self._start_drag)
            drag_widget.bind("<B1-Motion>", self._on_drag)

        # Visual Status Pill
        self._pill_frame = ctk.CTkFrame(
            self._bar,
            fg_color="#1A2233",
            corner_radius=999,
            height=30,
        )
        self._pill_frame.pack(side="left", padx=(0, 8))
        self._status_dot = ctk.CTkLabel(
            self._pill_frame,
            text="●",
            font=ctk.CTkFont(size=11),
            text_color="#8AB4F8",
        )
        self._status_dot.pack(side="left", padx=(9, 4), pady=2)
        self._status_label = ctk.CTkLabel(
            self._pill_frame,
            text="Idle",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#E2E8F0",
        )
        self._status_label.pack(side="left", padx=(0, 10), pady=2)

        # Right-side action buttons
        self._hide_btn = ctk.CTkButton(
            self._bar,
            text="—",
            width=30,
            height=30,
            corner_radius=8,
            fg_color="#1B1F2A",
            hover_color="#2B3140",
            command=self.hide_bar,
        )
        self._hide_btn.pack(side="right", padx=(4, 0))

        self._settings_btn = ctk.CTkButton(
            self._bar,
            text="⚙",
            width=34,
            height=30,
            corner_radius=8,
            fg_color="#1B1F2A",
            hover_color="#2B3140",
            font=ctk.CTkFont(size=15),
            command=self.open_settings,
        )
        self._settings_btn.pack(side="right", padx=(4, 0))

        self._log_btn = ctk.CTkButton(
            self._bar,
            text="▾",
            width=30,
            height=30,
            corner_radius=8,
            fg_color="#1B1F2A",
            hover_color="#2B3140",
            command=self.toggle_activity_log,
        )
        self._log_btn.pack(side="right", padx=(4, 0))

        self._stop_btn = ctk.CTkButton(
            self._bar,
            text="Stop",
            width=56,
            height=30,
            corner_radius=8,
            fg_color="#3B1A1E",
            hover_color="#5A232A",
            text_color="#FCA5A5",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_stop_clicked,
        )
        self._stop_btn.pack(side="right", padx=(4, 0))

        self._mute_btn = ctk.CTkButton(
            self._bar,
            text="Mute",
            width=66,
            height=30,
            corner_radius=8,
            fg_color="#1E293B",
            hover_color="#334155",
            text_color="#E2E8F0",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_mute_clicked,
        )
        self._mute_btn.pack(side="right", padx=(4, 0))

        # Compact muted planner action sub-label (shown below main bar when active)
        self._detail_label = ctk.CTkLabel(
            self._outer,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
            anchor="w",
            height=18,
            cursor="fleur",
        )
        self._detail_label.bind("<ButtonPress-1>", self._start_drag)
        self._detail_label.bind("<B1-Motion>", self._on_drag)

        # Expandable Mini Activity Log (initially hidden)
        self._log_frame = ctk.CTkFrame(self._outer, fg_color="#0D0F14", corner_radius=10)
        self._log_box = ctk.CTkTextbox(
            self._log_frame,
            fg_color="#0D0F14",
            text_color="#CBD5E1",
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="word",
            state="disabled",
        )
        self._log_box.pack(fill="both", expand=True, padx=6, pady=6)

    def _start_drag(self, event: Any) -> None:
        self._drag_offset = (event.x, event.y)

    def _on_drag(self, event: Any) -> None:
        x = self.root.winfo_x() + event.x - self._drag_offset[0]
        y = self.root.winfo_y() + event.y - self._drag_offset[1]
        self.root.geometry(f"+{x}+{y}")

    @property
    def detail_text(self) -> str:
        """Current muted planner sub-label text (empty when idle)."""
        return self._detail_text

    def _update_window_geometry(self) -> None:
        base_h = self.EXPANDED_HEIGHT if self._log_expanded else self.COLLAPSED_HEIGHT
        extra_h = self.DETAIL_ROW_HEIGHT if self._detail_text else 0
        x, y = self.root.winfo_x(), self.root.winfo_y()
        self.root.geometry(f"{self.BAR_WIDTH}x{base_h + extra_h}+{x}+{y}")

    def set_detail_text(self, text: str) -> None:
        """Update or clear the compact muted sub-label under the floating bar header."""
        cleaned = " ".join(text.split())
        if len(cleaned) > 84:
            cleaned = cleaned[:83].rstrip() + "…"
        if cleaned == self._detail_text:
            return
        self._detail_text = cleaned
        self._detail_label.configure(text=cleaned)
        if cleaned:
            if not self._detail_label.winfo_manager():
                pack_kwargs: dict[str, Any] = {
                    "fill": "x",
                    "padx": 14,
                    "pady": (0, 6),
                }
                if self._log_expanded and self._log_frame.winfo_manager():
                    pack_kwargs["before"] = self._log_frame
                self._detail_label.pack(**pack_kwargs)
        else:
            if self._detail_label.winfo_manager():
                self._detail_label.pack_forget()
        self._update_window_geometry()

    def set_status(
        self,
        status: str,
        detail: str = "",
        detail_text: str | None = None,
    ) -> None:
        canonical = normalize_agent_state(status)
        self._status = canonical
        self.visualizer.set_state(canonical)

        dot_color, pill_bg = STATUS_COLORS.get(canonical, STATUS_COLORS["IDLE"])
        base_label = STATUS_DISPLAY_LABELS.get(canonical, canonical.title())
        if detail and canonical in {"PLANNING", "EXECUTING_TOOL"}:
            label_text = detail
        else:
            label_text = base_label
        if len(label_text) > 22:
            label_text = label_text[:21] + "…"
        self._pill_frame.configure(fg_color=pill_bg)
        self._status_dot.configure(text_color=dot_color)
        self._status_label.configure(text=label_text)

        if detail_text is not None:
            self.set_detail_text(detail_text)
        elif canonical not in {"PLANNING", "EXECUTING_TOOL"}:
            self.set_detail_text("")

    def set_muted_visual(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self._mute_btn.configure(
                text="Unmute",
                fg_color="#4C1D95",
                hover_color="#5B21B6",
                text_color="#F5F3FF",
            )
            if self._status in {"LISTENING", "IDLE"}:
                self.set_status("MUTED")
        else:
            self._mute_btn.configure(
                text="Mute",
                fg_color="#1E293B",
                hover_color="#334155",
                text_color="#E2E8F0",
            )
            if self._status == "MUTED":
                self.set_status("LISTENING")
        if self._tray_icon is not None:
            try:
                self._tray_icon.update_menu()
            except Exception:
                pass

    def _read_audio_levels(self) -> tuple[float, float]:
        getter = getattr(self._controller, "get_audio_levels", None)
        if callable(getter):
            try:
                in_lvl, out_lvl = getter()
                return float(in_lvl), float(out_lvl)
            except Exception:
                return 0.0, 0.0
        return 0.0, 0.0

    def _start_animation_loop(self) -> None:
        if self._closing or self._anim_running:
            return
        self._anim_running = True
        self._animate_frame()

    def _stop_animation_loop(self) -> None:
        self._anim_running = False
        if self._anim_after_id is not None:
            try:
                self.root.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

    def _animate_frame(self) -> None:
        if self._closing or not self._anim_running:
            self._anim_after_id = None
            return
        in_lvl, out_lvl = self._read_audio_levels()
        self.visualizer.step(in_lvl, out_lvl)
        self._anim_after_id = self.root.after(ANIMATION_INTERVAL_MS, self._animate_frame)

    def append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._log_box.configure(state="normal")
        self._log_box.insert("end", f"[{ts}] {line}\n")
        # Keep log bounded to last ~200 lines
        line_count = int(self._log_box.index("end-1c").split(".")[0])
        if line_count > 200:
            self._log_box.delete("1.0", f"{line_count - 200}.0")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def toggle_activity_log(self) -> None:
        self._log_expanded = not self._log_expanded
        if self._log_expanded:
            self._log_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))
            self._log_btn.configure(text="▴")
        else:
            self._log_frame.pack_forget()
            self._log_btn.configure(text="▾")
        self._update_window_geometry()

    def _set_muted(self, muted: bool) -> None:
        setter = getattr(self._controller, "set_muted", None)
        if callable(setter):
            actual = bool(setter(muted))
        else:
            if self._muted != muted:
                actual = bool(self._controller.toggle_mute())
            else:
                actual = self._muted
        self.set_muted_visual(actual)

    def _on_mute_clicked(self) -> None:
        muted = self._controller.toggle_mute()
        self.set_muted_visual(muted)

    def _on_stop_clicked(self) -> None:
        cancelled = self._controller.cancel_actions()
        self.set_detail_text("")
        self.append_log(f"Cancelled {cancelled} active action(s)")

    def handle_escape_hotkey(self) -> None:
        """Cancel active actions, or hide the bar to the tray if nothing is running."""
        cancelled = self._controller.cancel_actions()
        if cancelled > 0:
            self.set_detail_text("")
            self.append_log(f"[Esc] Cancelled {cancelled} active action(s)")
        elif self.is_bar_visible():
            self.hide_bar()

    def handle_mute_hotkey(self) -> None:
        """Toggle mic mute via Ctrl+Shift+M when the floating bar is visible."""
        if self.is_bar_visible():
            self._on_mute_clicked()

    def open_settings(self) -> None:
        if self._settings_win is not None and self._settings_win.winfo_exists():
            self._settings_win.lift()
            self._settings_win.focus_force()
            return
        self._settings_win = SettingsWindow(
            self.root,
            env_file=self._env_file,
            on_save=self._on_settings_saved,
        )

    def _on_settings_saved(self, new_config: AlfredConfig) -> None:
        self.append_log(
            f"Saved settings (voice={new_config.voice_name}, planner={new_config.planner_model}, "
            f"thinking={new_config.thinking_level}). Reconnecting..."
        )
        self.set_status("IDLE")
        self._controller.reload_config(new_config)

    def is_bar_visible(self) -> bool:
        return self.root.state() != "withdrawn"

    def show_bar(self) -> None:
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.root.lift()
        try:
            self.root.focus_force()
        except Exception:
            pass
        self._start_animation_loop()
        self._set_muted(False)

    def hide_bar(self) -> None:
        self._stop_animation_loop()
        self.root.withdraw()
        self._set_muted(True)

    def toggle_bar_visibility(self) -> None:
        if not self.is_bar_visible():
            self.show_bar()
        else:
            self.hide_bar()

    def _start_tray(self) -> None:
        menu = pystray.Menu(
            pystray.MenuItem(
                "Show / Hide Alfred (Ctrl+Space)",
                lambda _icon, _item: self.root.after(0, self.toggle_bar_visibility),
                default=True,
            ),
            pystray.MenuItem(
                "Mute / Unmute Mic",
                lambda _icon, _item: self.root.after(0, self._on_mute_clicked),
            ),
            pystray.MenuItem(
                "Settings",
                lambda _icon, _item: self.root.after(0, self.open_settings),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Quit Alfred",
                lambda _icon, _item: self.root.after(0, self.quit_app),
            ),
        )
        self._tray_icon = pystray.Icon(
            "Alfred",
            build_tray_icon_image(),
            "Alfred Desktop AI",
            menu,
        )
        self._tray_icon.run_detached()

    def _poll_events(self) -> None:
        if self._closing:
            return
        try:
            for _ in range(32):
                event = self._controller.event_queue.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass
        if not self._closing:
            self.root.after(60, self._poll_events)

    def _handle_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "status":
            self.set_status(
                str(event.get("status", "Idle")),
                str(event.get("detail", "")),
                detail_text=event.get("detail_text"),
            )
        elif etype == "planner_detail":
            self.set_detail_text(str(event.get("detail_text", "")))
        elif etype == "mute":
            self.set_muted_visual(bool(event.get("muted", False)))
        elif etype == "transcript":
            role = event.get("role", "Alfred")
            text = event.get("text", "")
            self.append_log(f"{role}: {text}")
        elif etype == "tool":
            name = event.get("name", "tool")
            state = event.get("state", "")
            if state == "start":
                args = event.get("args", {})
                self.append_log(f"▶ {name}({args})")
            else:
                status = event.get("status", "ok")
                self.append_log(f"✓ {name} [{status}]")
        elif etype == "log":
            self.append_log(str(event.get("message", "")))

    def quit_app(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stop_animation_loop()
        if self._tray_icon is not None:
            try:
                self._tray_icon.stop()
            except Exception:
                pass
            self._tray_icon = None
        self._controller.shutdown()
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        """Start the Tkinter main loop on the main thread."""
        try:
            self.root.mainloop()
        finally:
            self.quit_app()
