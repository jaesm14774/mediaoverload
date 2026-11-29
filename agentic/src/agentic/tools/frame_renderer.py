"""Render a deterministic HTML page into transparent RGBA frames with headless Chrome.

The page contract (a page is code as frame):

- ``window.PARAMS``: set before the page's scripts run; holds ``width``, ``height``, ``fps`` and the caller's own keys.
- ``window.READY``: a Promise resolving to ``{"frames": N}`` once fonts and assets are loaded.
- ``window.renderFrame(i)``: draws frame ``i`` from ``i`` and ``PARAMS`` only. No wall clock, no ``Math.random``,
  no CSS transition or animation, nothing carried between frames.

A page that breaks the last rule is rejected when it is opened, never discovered as flicker in a finished video.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, sync_playwright

READY_TIMEOUT_SECONDS = 30.0


class FrameRenderError(RuntimeError):
    """The page broke the frame contract or the browser could not render it."""


class HtmlFrameRenderer:
    def __init__(
        self,
        page_path: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        params: dict[str, Any] | None = None,
        ready_timeout_seconds: float = READY_TIMEOUT_SECONDS,
    ) -> None:
        self.page_path = Path(page_path).expanduser().resolve()
        if not self.page_path.is_file():
            raise FileNotFoundError(f"Frame page does not exist: {self.page_path}")
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("width, height and fps must be positive")
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.params = {**(params or {}), "width": self.width, "height": self.height, "fps": self.fps}
        self.ready_timeout_ms = int(ready_timeout_seconds * 1000)
        self.frames = 0
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Page | None = None
        self._errors: list[str] = []
        self._closed = False
        # Playwright's sync API belongs to the thread that started it, while FFmpegAdapter pulls frames from a writer
        # thread. One private worker thread owns the browser; any thread may call render().
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="html-frame")

    def __enter__(self) -> "HtmlFrameRenderer":
        try:
            self._worker.submit(self._open).result()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._worker.submit(self._close).result()
        finally:
            self._worker.shutdown()

    def render(self, index: int) -> bytes:
        """Frame ``index`` as raw RGBA bytes (width * height * 4)."""
        if self._closed:
            raise FrameRenderError("renderer is closed")
        return self._worker.submit(self._render, index).result()

    def _close(self) -> None:
        try:
            if self._browser is not None:
                self._browser.close()
        except PlaywrightError:
            pass
        finally:
            try:
                if self._playwright is not None:
                    self._playwright.stop()
            except PlaywrightError:
                pass
            self._browser = self._playwright = self._page = None

    def _render(self, index: int) -> bytes:
        page = self._require_page()
        if not 0 <= index < self.frames:
            raise ValueError(f"frame {index} is outside 0..{self.frames - 1}")
        try:
            page.evaluate("(i) => window.renderFrame(i)", index)
            picture = Image.open(io.BytesIO(page.screenshot(omit_background=True, type="png")))
        except PlaywrightError as exc:
            raise FrameRenderError(self._with_page_errors(f"frame {index} failed to render: {exc}")) from exc
        if picture.size != (self.width, self.height):
            raise FrameRenderError(f"frame {index} is {picture.size}, expected {(self.width, self.height)}")
        return picture.convert("RGBA").tobytes()

    def rgba_frames(self, frame_count: int) -> Iterator[bytes]:
        """``frame_count`` frames in order; after the page's last frame, the last frame is held."""
        held: bytes | None = None
        for index in range(frame_count):
            if index < self.frames:
                yield self.render(index)
            else:
                held = held if held is not None else self.render(self.frames - 1)
                yield held

    def _open(self) -> None:
        try:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(
                channel="chrome", headless=True, args=["--disable-gpu"]
            )
        except PlaywrightError as exc:
            raise FrameRenderError(f"Chrome browser could not start: {exc}") from exc
        try:
            page = self._browser.new_page(viewport={"width": self.width, "height": self.height})
            self._page = page
            page.on("pageerror", lambda error: self._errors.append(str(error)))
            page.on("console", lambda message: self._errors.append(message.text) if message.type == "error" else None)
            page.add_init_script(f"window.PARAMS = {json.dumps(self.params, ensure_ascii=False)};")
            page.goto(self.page_path.as_uri())
        except PlaywrightError as exc:
            raise FrameRenderError(f"page could not be loaded: {exc}") from exc
        self.frames = self._await_ready(page)
        self._require_deterministic()

    def _await_ready(self, page: Page) -> int:
        page.evaluate(
            "() => { if (window.READY) Promise.resolve(window.READY).then("
            "(r) => { window.__readyInfo = r || {}; }, (e) => { window.__readyError = String(e); }); }"
        )
        try:
            page.wait_for_function(
                "() => window.__readyInfo !== undefined || window.__readyError !== undefined",
                timeout=self.ready_timeout_ms,
            )
        except PlaywrightError as exc:
            raise FrameRenderError(
                self._with_page_errors("page never resolved window.READY (is window.READY defined?)")
            ) from exc
        failure = page.evaluate("() => window.__readyError")
        if failure:
            raise FrameRenderError(self._with_page_errors(f"window.READY rejected: {failure}"))
        info = page.evaluate("() => window.__readyInfo")
        frames = info.get("frames") if isinstance(info, dict) else None
        if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
            raise FrameRenderError(f"window.READY must resolve to {{frames: positive integer}}, got {info!r}")
        if not page.evaluate("() => typeof window.renderFrame === 'function'"):
            raise FrameRenderError("page does not define window.renderFrame(i)")
        return frames

    def _require_deterministic(self) -> None:
        middle = self.frames // 2
        first = self._render(middle)
        self._render(0)
        if first != self._render(middle):
            raise FrameRenderError(
                f"page is not deterministic: frame {middle} rendered twice gave different pixels "
                "(look for Math.random, Date, CSS transitions or state carried between frames)"
            )

    def _require_page(self) -> Page:
        if self._page is None:
            raise FrameRenderError("renderer is not open; use it as a context manager")
        return self._page

    def _with_page_errors(self, message: str) -> str:
        return f"{message}. Page errors: {'; '.join(self._errors)}" if self._errors else message
