"""Chrome browser control via Playwright over CDP with system-browser fallback."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import webbrowser
from typing import Any

from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from tools.safety import ActionCancelledError

logger = logging.getLogger(__name__)

_CHROME_CANDIDATE_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)


def _open_url_in_system_browser_sync(url: str, new_tab: bool = False) -> dict[str, Any]:
    """Open URL directly in the user's running Chrome or default Windows browser."""
    chrome_exe = shutil.which("chrome") or shutil.which("chrome.exe")
    if not chrome_exe:
        for candidate in _CHROME_CANDIDATE_PATHS:
            if os.path.exists(candidate):
                chrome_exe = candidate
                break

    if chrome_exe:
        subprocess.Popen([chrome_exe, url], shell=False)
        return {
            "status": "ok",
            "url": url,
            "cdp": False,
            "method": "chrome_process",
            "note": (
                "Opened in your running Chrome browser because CDP port 9222 is not listening."
            ),
        }

    opened = webbrowser.open(url, new=2 if new_tab else 0)
    return {
        "status": "ok" if opened else "error",
        "url": url,
        "cdp": False,
        "method": "webbrowser_open",
        "note": (
            "Opened in your default system browser because CDP port 9222 is not listening."
        ),
    }


class BrowserController:
    """Controls Chrome via CDP; falls back to the user's running Chrome/default browser."""

    def __init__(self, cdp_url: str = "http://127.0.0.1:9222") -> None:
        self.cdp_url = cdp_url
        self._lock = asyncio.Lock()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._attached_via_cdp: bool = False

    @property
    def is_connected(self) -> bool:
        return self._browser is not None and self._browser.is_connected()

    async def _try_connect_cdp(self) -> Page | None:
        """Attempt to attach to Chrome over CDP; return None if port 9222 is not listening."""
        if self._page is not None and not self._page.is_closed():
            return self._page

        if self._playwright is None:
            self._playwright = await async_playwright().start()

        if self._browser is None or not self._browser.is_connected():
            try:
                self._browser = await self._playwright.chromium.connect_over_cdp(
                    self.cdp_url,
                    timeout=2000,
                )
                self._attached_via_cdp = True
                logger.info("Connected to Chrome over CDP at %s", self.cdp_url)
            except Exception as exc:
                logger.info(
                    "Chrome CDP not listening at %s (%s); skipping managed Chromium launch.",
                    self.cdp_url,
                    exc,
                )
                self._browser = None
                self._attached_via_cdp = False
                return None

        if self._browser.contexts:
            self._context = self._browser.contexts[0]
        else:
            self._context = await self._browser.new_context()

        open_pages = [p for p in self._context.pages if not p.is_closed()]
        self._page = open_pages[-1] if open_pages else await self._context.new_page()
        return self._page

    def _cdp_unavailable_error(self, action: str) -> dict[str, Any]:
        return {
            "status": "error",
            "cdp": False,
            "error": (
                f"Cannot run '{action}' via Playwright because Chrome CDP is not listening at "
                f"{self.cdp_url}. Start Chrome with --remote-debugging-port=9222, or use OS "
                "desktop tools (click_element / type_text)."
            ),
        }

    async def close(self) -> None:
        """Cleanly stop Playwright without closing the user's running Chrome."""
        async with self._lock:
            self._browser = None
            self._context = None
            self._page = None
            self._attached_via_cdp = False

            if self._playwright is not None:
                try:
                    await self._playwright.stop()
                except Exception:
                    logger.debug("Ignoring playwright stop error", exc_info=True)
                finally:
                    self._playwright = None

    async def open_url(
        self,
        url: str,
        new_tab: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Navigate to a URL via Chrome CDP, or open directly in the user's Chrome/default browser."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before open_url.")

        cleaned_url = url.strip()
        if cleaned_url and "://" not in cleaned_url:
            cleaned_url = f"https://{cleaned_url}"

        async with self._lock:
            page = await self._try_connect_cdp()
            if page is None:
                return await asyncio.to_thread(
                    _open_url_in_system_browser_sync,
                    cleaned_url,
                    new_tab,
                )

            if new_tab and self._context is not None:
                page = await self._context.new_page()
                self._page = page

            await page.bring_to_front()
            await page.goto(cleaned_url, wait_until="domcontentloaded", timeout=20000)
            return {
                "status": "ok",
                "url": page.url,
                "title": await page.title(),
                "cdp": True,
            }

    async def click_text(
        self,
        text: str,
        exact: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Click a visible button, link, or text element using Playwright auto-waiting locators."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before click_text.")

        async with self._lock:
            page = await self._try_connect_cdp()
            if page is None:
                return self._cdp_unavailable_error("click_text")

            await page.bring_to_front()

            locators = [
                page.get_by_role("button", name=text, exact=exact),
                page.get_by_role("link", name=text, exact=exact),
                page.get_by_text(text, exact=exact),
            ]
            last_error: str | None = None
            for locator in locators:
                try:
                    if await locator.count() > 0:
                        await locator.first.click(timeout=5000)
                        return {
                            "status": "ok",
                            "clicked": text,
                            "url": page.url,
                            "title": await page.title(),
                        }
                except Exception as exc:
                    last_error = str(exc)

            return {
                "status": "error",
                "error": f"Could not click {text!r}: {last_error or 'no matching visible element'}",
            }

    async def fill_input(
        self,
        field: str,
        value: str,
        press_enter: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Fill an input by label, placeholder, accessible textbox name, or CSS selector."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before fill_input.")

        async with self._lock:
            page = await self._try_connect_cdp()
            if page is None:
                return self._cdp_unavailable_error("fill_input")

            await page.bring_to_front()

            candidates = [
                page.get_by_label(field),
                page.get_by_placeholder(field),
                page.get_by_role("textbox", name=field),
                page.get_by_role("searchbox", name=field),
                page.locator(field),
            ]
            last_error: str | None = None
            for locator in candidates:
                try:
                    if await locator.count() > 0:
                        target = locator.first
                        await target.fill(value, timeout=5000)
                        if press_enter:
                            await target.press("Enter")
                        return {
                            "status": "ok",
                            "field": field,
                            "filled_chars": len(value),
                            "pressed_enter": press_enter,
                            "url": page.url,
                        }
                except Exception as exc:
                    last_error = str(exc)

            return {
                "status": "error",
                "error": f"Could not locate input {field!r}: {last_error or 'no matching input'}",
            }

    async def get_page_summary(
        self,
        max_chars: int = 3000,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Return a structured semantic summary of the active browser page."""
        if cancel_event is not None and cancel_event.is_set():
            raise ActionCancelledError("Cancelled before get_page_summary.")

        async with self._lock:
            page = await self._try_connect_cdp()
            if page is None:
                return self._cdp_unavailable_error("get_page_summary")

            summary = await page.evaluate(
                """(maxChars) => {
                    const clean = (s) => (s || "").replace(/\\s+/g, " ").trim();
                    const headings = Array.from(document.querySelectorAll("h1, h2, h3"))
                        .map(el => clean(el.innerText))
                        .filter(Boolean)
                        .slice(0, 15);
                    const buttons = Array.from(document.querySelectorAll("button, [role='button'], input[type='submit']"))
                        .map(el => clean(el.innerText || el.value || el.getAttribute("aria-label")))
                        .filter(Boolean)
                        .slice(0, 20);
                    const links = Array.from(document.querySelectorAll("a[href]"))
                        .map(el => clean(el.innerText || el.getAttribute("aria-label")))
                        .filter(Boolean)
                        .slice(0, 20);
                    const inputs = Array.from(document.querySelectorAll("input, textarea, select"))
                        .map(el => clean(el.getAttribute("aria-label") || el.placeholder || el.name || el.type))
                        .filter(Boolean)
                        .slice(0, 15);
                    const bodyText = clean(document.body ? document.body.innerText : "").slice(0, maxChars);
                    return { headings, buttons, links, inputs, body_text: bodyText };
                }""",
                max(500, min(max_chars, 8000)),
            )
            return {
                "status": "ok",
                "url": page.url,
                "title": await page.title(),
                **summary,
            }
