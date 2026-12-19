"""Configuration loading and validation for Alfred."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, load_dotenv, set_key

ThinkingLevel = Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"]
VALID_THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("MINIMAL", "LOW", "MEDIUM", "HIGH")


def _parse_optional_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return stripped


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def resource_path(relative_path: str | Path) -> Path:
    """Resolve bundled asset path for both source runs and PyInstaller onefile (_MEIPASS)."""
    meipass = getattr(sys, "_MEIPASS", None)
    base_dir = Path(meipass) if meipass else Path(__file__).resolve().parent
    return base_dir / relative_path


def default_env_path() -> Path:
    """Resolve .env next to the executable when frozen, or in the current directory."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / ".env"
    return Path(".env")


@dataclass(frozen=True)
class AlfredConfig:
    """Runtime settings for Alfred loaded from environment variables."""

    gemini_api_key: str
    voice_name: str = "Puck"
    thinking_level: ThinkingLevel = "LOW"
    planner_model: str = "gemini-4-hydrogen"
    live_model: str = "gemini-4-live"
    api_version: str = "v1beta"
    screen_fps: float = 0.5
    screen_max_width: int = 1280
    screen_jpeg_quality: int = 75
    focus_settle_ms: int = 300
    chrome_cdp_url: str = "http://127.0.0.1:9222"
    audio_input_device: int | str | None = None
    audio_output_device: int | str | None = None
    half_duplex: bool = True
    start_minimized: bool = False
    auto_start_on_summon: bool = True
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if not self.gemini_api_key or not self.gemini_api_key.strip():
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in your environment or .env file."
            )

        level_upper = self.thinking_level.strip().upper()
        if level_upper not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid THINKING_LEVEL={self.thinking_level!r}. "
                f"Must be one of {', '.join(VALID_THINKING_LEVELS)} "
                "(XHIGH and thinking_budget are not supported on gemini-4-live)."
            )
        object.__setattr__(self, "thinking_level", level_upper)

        if self.screen_fps <= 0:
            raise ValueError("SCREEN_FPS must be greater than 0.")
        if self.screen_fps > 1.0:
            object.__setattr__(self, "screen_fps", 1.0)

        if self.screen_max_width < 320:
            raise ValueError("SCREEN_MAX_WIDTH must be at least 320.")

        if not (10 <= self.screen_jpeg_quality <= 95):
            raise ValueError("SCREEN_JPEG_QUALITY must be between 10 and 95.")

        clamped_settle = max(250, min(400, int(self.focus_settle_ms)))
        object.__setattr__(self, "focus_settle_ms", clamped_settle)

        if self.api_version != "v1beta":
            object.__setattr__(self, "api_version", "v1beta")

    @property
    def focus_settle_seconds(self) -> float:
        return self.focus_settle_ms / 1000.0

    @property
    def frame_interval_seconds(self) -> float:
        return 1.0 / self.screen_fps


def load_config(env_file: str | Path | None = None, *, override: bool = False) -> AlfredConfig:
    """Load AlfredConfig from .env and process environment."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=override)
    else:
        default_env = default_env_path()
        if default_env.exists():
            load_dotenv(dotenv_path=default_env, override=override)
        else:
            load_dotenv(override=override)

    return AlfredConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        voice_name=os.getenv("VOICE_NAME", "Puck").strip() or "Puck",
        thinking_level=os.getenv("THINKING_LEVEL", "LOW").strip().upper(),  # type: ignore[arg-type]
        planner_model=os.getenv("PLANNER_MODEL", "gemini-4-hydrogen").strip()
        or "gemini-4-hydrogen",
        live_model=os.getenv("LIVE_MODEL", "gemini-4-live").strip() or "gemini-4-live",
        screen_fps=float(os.getenv("SCREEN_FPS", "0.5")),
        screen_max_width=int(os.getenv("SCREEN_MAX_WIDTH", "1280")),
        screen_jpeg_quality=int(os.getenv("SCREEN_JPEG_QUALITY", "75")),
        focus_settle_ms=int(os.getenv("FOCUS_SETTLE_MS", "300")),
        chrome_cdp_url=os.getenv("CHROME_CDP_URL", "http://127.0.0.1:9222").strip()
        or "http://127.0.0.1:9222",
        audio_input_device=_parse_optional_device(os.getenv("AUDIO_INPUT_DEVICE")),
        audio_output_device=_parse_optional_device(os.getenv("AUDIO_OUTPUT_DEVICE")),
        half_duplex=_parse_bool(os.getenv("HALF_DUPLEX"), default=True),
        start_minimized=_parse_bool(os.getenv("START_MINIMIZED"), default=False),
        auto_start_on_summon=_parse_bool(os.getenv("AUTO_START_ON_SUMMON"), default=True),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


def read_raw_env_settings(env_file: str | Path | None = None) -> dict[str, str]:
    """Read raw settings from .env merged with environment defaults (never fails on missing API key)."""
    env_path = Path(env_file) if env_file is not None else default_env_path()
    file_vals = {
        k: (v or "")
        for k, v in (dotenv_values(env_path).items() if env_path.exists() else [])
    }

    def _get(key: str, default: str) -> str:
        val = file_vals.get(key)
        if val is not None and val != "":
            return val
        return os.getenv(key, default)

    return {
        "GEMINI_API_KEY": _get("GEMINI_API_KEY", ""),
        "VOICE_NAME": _get("VOICE_NAME", "Puck"),
        "THINKING_LEVEL": _get("THINKING_LEVEL", "LOW").upper(),
        "PLANNER_MODEL": _get("PLANNER_MODEL", "gemini-4-hydrogen"),
        "LIVE_MODEL": _get("LIVE_MODEL", "gemini-4-live"),
        "SCREEN_FPS": _get("SCREEN_FPS", "0.5"),
        "FOCUS_SETTLE_MS": _get("FOCUS_SETTLE_MS", "300"),
        "AUDIO_INPUT_DEVICE": _get("AUDIO_INPUT_DEVICE", ""),
        "AUDIO_OUTPUT_DEVICE": _get("AUDIO_OUTPUT_DEVICE", ""),
        "START_MINIMIZED": "true"
        if _parse_bool(_get("START_MINIMIZED", "false"), default=False)
        else "false",
        "AUTO_START_ON_SUMMON": "true"
        if _parse_bool(_get("AUTO_START_ON_SUMMON", "true"), default=True)
        else "false",
    }


def save_config_to_env(
    config: AlfredConfig,
    env_file: str | Path | None = None,
) -> Path:
    """Persist AlfredConfig values to .env and update os.environ in-place."""
    env_path = Path(env_file) if env_file is not None else default_env_path()
    if not env_path.exists():
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text("", encoding="utf-8")

    updates = {
        "GEMINI_API_KEY": config.gemini_api_key,
        "VOICE_NAME": config.voice_name,
        "THINKING_LEVEL": config.thinking_level,
        "PLANNER_MODEL": config.planner_model,
        "LIVE_MODEL": config.live_model,
        "SCREEN_FPS": f"{config.screen_fps:.2f}".rstrip("0").rstrip("."),
        "FOCUS_SETTLE_MS": str(config.focus_settle_ms),
        "AUDIO_INPUT_DEVICE": ""
        if config.audio_input_device is None
        else str(config.audio_input_device),
        "AUDIO_OUTPUT_DEVICE": ""
        if config.audio_output_device is None
        else str(config.audio_output_device),
        "START_MINIMIZED": "true" if config.start_minimized else "false",
        "AUTO_START_ON_SUMMON": "true" if config.auto_start_on_summon else "false",
    }
    for key, value in updates.items():
        set_key(str(env_path), key, value, quote_mode="auto")
        os.environ[key] = value
    return env_path
