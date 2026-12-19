# Alfred

**Alfred** is a lightweight, Windows-first Python desktop AI agent inspired by Opensky. It combines real-time voice and screen vision (**Gemini 4 Live**, `gemini-4-live`) with a fast secondary multimodal reasoning planner (`PLANNER_MODEL`, such as `gemini-4-hydrogen` or `gemini-4-helium`), native Windows UI Automation, Playwright/CDP Chrome control, and a 60 FPS dark-mode Material 3 Expressive floating bar.

---

## Architecture Overview

Alfred uses a **dual-model split** built on the official `google-genai` SDK (`>= 3.2.0`, pinned to `v1beta`):

1. **Real-Time Voice & Vision Core (`live_client.py`, `audio_io.py`, `screen_stream.py`)**
   - Connects to `gemini-4-live` over WebSockets with guaranteed native `AUDIO` output (`24 kHz` mono PCM), `16 kHz` mono mic input, barge-in playback flush, and half-duplex speaker echo suppression (`HALF_DUPLEX=true`, +200 ms tail).
   - Streams resized JPEG frames via `mss` + `Pillow` at `<= 1 FPS` with `ProactivityConfig(proactive_video=True)`, sliding-window context compression, and session resumption.
   - Tracks `server_content.interaction_status` (`IN_PROGRESS` / `IDLE`) and declares every tool with `behavior="NON_BLOCKING"` so Alfred keeps talking while actions execute.

2. **Complex Task Delegation (`planner.py`)**
   - `delegate_complex_task(instruction)` captures a fresh screenshot + current desktop/browser state, calls `PLANNER_MODEL` for a structured multi-step JSON plan, and executes steps sequentially while streaming non-interrupting progress updates back to `gemini-4-live`.

3. **Desktop, Browser & Lightweight Safety (`tools/`)**
   - **OS Control (`tools/os_control.py`)**: `open_app`, `focus_window`, `click_element` (Windows UI Automation via `pywinauto` first, falling back to `pyautogui` coordinates), `type_text`, `press_key`, and `scroll`.
   - **Browser Control (`tools/browser.py`)**: Attaches to Chrome over Playwright/CDP (`http://127.0.0.1:9222`) for `open_url`, `click_text`, `fill_input`, and `get_page_summary` so web tasks don't break on CSS animations or blinking cursors. If CDP isn't listening, `open_url` falls back directly to your running Chrome / default browser.
   - **Lightweight Safety (`tools/safety.py`)**: Avoids brittle full-screen pixel-diff guards—verifies the target foreground window handle (`HWND`) after a `250–400 ms` focus settle delay and prompts for confirmation only on high-risk actions (deleting files, sending messages, or running arbitrary shell commands).

4. **Dark-Mode Desktop UI & Tray (`ui.py`, `main.py`)**
   - Compact always-on-top `customtkinter` floating bar with a 60 FPS Material 3 Expressive `tk.Canvas` visualizer driven by live `numpy` RMS audio levels and agent state (`IDLE`, `LISTENING`, `SPEAKING`, `PLANNING`, `EXECUTING_TOOL`, `MUTED`, `ERROR`).
   - Built-in Settings dialog (persists directly to `.env` and reconnects cleanly) and `pystray` system tray icon (pauses canvas animation when minimized).

---

## Quickstart (Windows)

```powershell
git clone https://github.com/rkj1998/Alfred.git
cd Alfred

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium

Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY (and optional VOICE_NAME / PLANNER_MODEL)

# Launch Alfred with the floating bar + system tray
.\.venv\Scripts\python.exe main.py

# Or run CLI-only headless mode
.\.venv\Scripts\python.exe main.py --headless
```

*(Optional)* To enable Playwright DOM control on your existing Chrome session, start Chrome with remote debugging:

```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222
```

---

## Hotkeys

| Hotkey | Action |
| :--- | :--- |
| `Ctrl+Space` | Show / hide the floating bar (unmutes mic on show, mutes & pauses animation on hide) |
| `Ctrl+Shift+M` | Mute / unmute microphone while the floating bar is visible |
| `Esc` | Cancel active desktop/browser actions, or hide the bar to the system tray if idle |
| `Ctrl+C` | Graceful shutdown (`--headless` mode) |

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## License

MIT — Copyright (c) 2026 Rahul Kumar Jha. See [LICENSE](LICENSE).
