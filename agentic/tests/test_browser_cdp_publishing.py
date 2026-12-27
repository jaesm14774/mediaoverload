from __future__ import annotations

import base64
import html
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator
from urllib.parse import parse_qs

import requests
from PIL import Image
from playwright.sync_api import Browser, sync_playwright

from agentic.tools.browser_cdp import (
    BrowserCdpAuthError,
    BrowserCdpConfig,
    BrowserCdpError,
    BrowserCdpUnconfirmedError,
    list_joined_facebook_groups,
    publish_via_browser,
)
from agentic.tools.social_services import SocialServiceTools
from scripts.chrome_cdp_bridge import (
    clone_chrome_profile,
    create_bridge_server,
    ensure_chrome_running,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _find_chrome_executable() -> str:
    candidates = [
        os.getenv("CHROME_EXECUTABLE_PATH", "").strip(),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("Chrome executable not found for real CDP test")


# The fake pages mirror the DOM observed on the real facebook.com / x.com composers
# (2026-12-03). The Facebook mutation name and story_create fields come from the
# scripts facebook.com loads; only a real submitted post can confirm the live reply.
_FACEBOOK_HTML = """<!doctype html>
<html lang="zh-Hant">
<head><meta charset="utf-8"><title>Facebook</title></head>
<body>
  <div id="feed">
    <a href="/friend/posts/999">朋友的貼文</a>
    <div role="button" tabindex="0" id="open-composer"><span>在想些什麼？</span></div>
  </div>
  <div id="modal-root"></div>
  <script>
    const draft = "__DRAFT__";
    const state = { files: [] };
    document.getElementById("open-composer").addEventListener("click", () => {
      if (document.querySelector('div[role="dialog"]')) return;
      const dialog = document.createElement("div");
      dialog.setAttribute("role", "dialog");
      dialog.innerHTML = `
        <form>
          <div role="textbox" contenteditable="true" aria-label="在想些什麼？"></div>
          <input type="file" id="fb-file" multiple accept="image/*,video/*" style="display:none" />
          <div id="attachments"></div>
          <div role="button" tabindex="0"><div>貼文分享對象</div><div>所有人</div></div>
          <div role="button" aria-label="發佈" aria-disabled="true" id="submit-btn">發佈</div>
        </form>
      `;
      document.getElementById("modal-root").appendChild(dialog);
      const editor = dialog.querySelector('[contenteditable="true"]');
      editor.innerText = draft;
      const fileInput = dialog.querySelector("#fb-file");
      const submitBtn = dialog.querySelector("#submit-btn");
      const refresh = () => {
        const ready = Boolean(editor.innerText.trim() || state.files.length);
        submitBtn.setAttribute("aria-disabled", ready ? "false" : "true");
      };
      editor.addEventListener("input", refresh);
      // The real composer takes a pasted caption as it is.
      editor.addEventListener("paste", (event) => {
        event.preventDefault();
        document.execCommand("insertText", false, event.clipboardData.getData("text/plain"));
      });
      // Observed 2026-12-27: the tag suggestion over "PAY" takes Enter and becomes "LINE Pay".
      editor.addEventListener("keydown", (event) => {
        if (__TAG_SUGGESTION__ && event.key === "Enter" && editor.innerText.endsWith("PAY")) {
          event.preventDefault();
          editor.innerText = editor.innerText.slice(0, -3) + "LINE Pay";
        }
      });
      // The real composer asks before a page with a filled draft is left.
      window.addEventListener("beforeunload", (event) => {
        if (dialog.isConnected && editor.innerText.trim()) event.preventDefault();
      });
      fileInput.addEventListener("change", () => {
        state.files = Array.from(fileInput.files || []).map((f) => f.name);
        dialog.querySelector("#attachments").innerHTML = state.files
          .map((n) => `<div role="button" aria-label="${n.endsWith(".mp4") ? "移除影片" : "移除相片"}">x</div>`)
          .join("");
        refresh();
      });
      submitBtn.addEventListener("click", () => {
        if (submitBtn.getAttribute("aria-disabled") === "true") return;
        fetch("/api/graphql/", {
          method: "POST",
          body: new URLSearchParams({
            fb_api_req_friendly_name: "ComposerStoryCreateMutation",
            variables: JSON.stringify({ text: editor.innerText, files: state.files })
          })
        }).then(() => dialog.remove());
      });
    });
  </script>
</body>
</html>
"""

_TWITTER_HTML = """<!doctype html>
<html lang="zh-tw">
<head><meta charset="utf-8"><title>首頁 / X</title></head>
<body>
  <nav><a href="/kirby_tester" aria-label="個人資料">個人資料</a></nav>
  <form>
    <textarea aria-label="有什麼新鮮事？"></textarea>
    <input type="file" multiple accept="image/*,video/*" />
    <div id="attachments"></div>
    <button type="button" id="post-btn" disabled>貼文</button>
  </form>
  <article><a href="/someone_else/status/__OTHER_ID__">別人的貼文 Kirby star ride</a></article>
  <script>
    const editor = document.querySelector("textarea");
    const fileInput = document.querySelector('input[type="file"]');
    const attachments = document.getElementById("attachments");
    const postBtn = document.getElementById("post-btn");
    let attached = [];
    const light = (c) => c <= 0x10ff || (c >= 0x2000 && c <= 0x200d) ||
      (c >= 0x2010 && c <= 0x201f) || (c >= 0x2032 && c <= 0x2037);
    const weigh = (s) => Array.from(s).reduce((n, ch) => n + (light(ch.codePointAt(0)) ? 1 : 2), 0);
    const refresh = () => {
      postBtn.disabled = weigh(editor.value) > 280 || !(editor.value.trim() || attached.length);
    };
    editor.addEventListener("input", refresh);
    fileInput.addEventListener("change", () => {
      attached = Array.from(fileInput.files || []).map((f) => f.name);
      attachments.innerHTML = attached.map((n) => `<button type="button" aria-label="移除 ${n}">x</button>`).join("");
      refresh();
    });
    postBtn.addEventListener("click", () => {
      if (postBtn.disabled) return;
      fetch("/api/x-post", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: editor.value, files: attached })
      }).then(() => {
        editor.value = "";
        attached = [];
        attachments.innerHTML = "";
        refresh();
      });
    });
  </script>
</body>
</html>
"""

_TWITTER_LOGGED_OUT_HTML = """<!doctype html>
<html lang="zh-tw">
<head><meta charset="utf-8"><title>X</title></head>
<body><a href="/i/jf/onboarding/web?mode=login&amp;redirect_after_login=%2F">登入</a></body>
</html>
"""

_CHECKPOINT_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Log in to Facebook</title></head>
<body>
  <form action="/login" method="post">
    <input name="email" type="text" />
    <input name="pass" type="password" />
    <button type="submit">Log In</button>
  </form>
</body>
</html>
"""


# The joined-groups page as observed 2026-12-26: the heading states the total, each group has a name link
# and a "查看社團" link, and vanity addresses get their numeric ids from embedded and fetched data.
_JOINED_HTML = """<!doctype html>
<meta charset="utf-8">
<div role="main">
  <h2>你加入的所有社團（__TOTAL__）</h2>
  <a href="/groups/feed/">社團動態</a>
  <a href="/groups/123456789/">繪圖練習社</a><a href="/groups/123456789/">查看社團</a>
  <a href="/groups/video.lab/">影片研究社</a><a href="/groups/video.lab/">查看社團</a>
  <a href="/groups/PromptClub/">咒語研究社</a><a href="/groups/PromptClub/">查看社團</a>
</div>
<script type="application/json">{"node":{"__typename":"Group","id":"222222222","url":"https://www.facebook.com/groups/video.lab/"}}</script>
<script>fetch("/api/graphql/groups");</script>
"""


def _snowflake_id(offset_seconds: float = 0.0) -> int:
    millis = int((time.time() + offset_seconds) * 1000)
    return (millis - 1288834974657) << 22


class _SiteState:
    def __init__(self) -> None:
        self.fb_posts: list[dict[str, object]] = []
        self.group_paths: list[str] = []
        self.x_posts: list[dict[str, object]] = []
        self.x_ids: list[int] = []
        self.fb_draft = ""
        self.tag_suggestion = False
        self.fb_rejects = False
        self.fb_composer_is_page = False
        self.group_video_reply = False
        self.group_post_visible = True
        self.joined_total = 3
        self.x_drops_post = False
        self.x_recent_own_post = False
        self.x_profile_unreadable = False
        self.recent_id = _snowflake_id(-20)


@contextmanager
def _serve_social_pages() -> Iterator[tuple[str, _SiteState]]:
    state = _SiteState()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_text: str) -> None:
            self._send(html_text.encode("utf-8"), "text/html; charset=utf-8")

        def _send_json(self, payload: dict[str, object]) -> None:
            self._send(json.dumps(payload).encode("utf-8"), "application/json")

        def _profile(self) -> str:
            if state.x_profile_unreadable:
                return '<!doctype html><meta charset="utf-8"><p>稍後再試</p>'
            old = _snowflake_id(-86_400)
            recent = (
                [f'<article><a href="/kirby_tester/status/{state.recent_id}">剛剛</a><p>手動發的</p></article>']
                if state.x_recent_own_post
                else []
            )
            rows = recent + [
                f'<article><a href="/kirby_tester/status/{tweet_id}">剛剛</a>'
                f"<p>{html.escape(str(post['text']))}</p></article>"
                for tweet_id, post in zip(state.x_ids, state.x_posts)
            ]
            rows.append(
                f'<article><a href="/kirby_tester/status/{old}">昨天</a>'
                "<p>Kirby star ride</p></article>"
            )
            return '<!doctype html><meta charset="utf-8">' + "".join(rows)

        def do_GET(self) -> None:
            if self.path.startswith("/groups/joins/"):
                self._send_html(_JOINED_HTML.replace("__TOTAL__", str(state.joined_total)))
            elif self.path.startswith("/api/graphql/groups"):
                self._send_json({"data": {"node": {"__typename": "Group", "id": "333333333",
                                                   "url": "https://www.facebook.com/groups/promptclub/"}}})
            elif self.path.startswith("/fb/checkpoint"):
                self._send_html(_CHECKPOINT_HTML)
            elif self.path.startswith("/groups/11111111/"):
                self.send_response(302)  # numeric group that bounces to another group
                self.send_header("Location", "/groups/22222222/")
                self.end_headers()
            elif "/posts/4153449524950393" in self.path:
                # The real permalink (observed 2026-12-26) opens the post in a modal dialog above
                # the home feed. The feed, and the hidden notification dialog that quotes
                # captions, can hold the same text from another place.
                text = html.escape(str(state.fb_posts[-1]["text"])) if state.fb_posts else ""
                shown = (
                    '<div role="dialog" aria-modal="true"><h2>貼文</h2>'
                    f'<a href="/groups/3208727879422567/">社團</a><p>{text}</p></div>'
                ) if state.group_post_visible else ""
                notifications = f'<div role="dialog" aria-label="通知" style="display:none">{text}</div>'
                self._send_html(
                    f'<!doctype html><meta charset="utf-8"><div role="main"><p>{text}</p></div>{notifications}{shown}'
                )
            elif self.path.startswith("/groups/"):
                state.group_paths.append(self.path)
                self._send_html(
                    _FACEBOOK_HTML.replace("在想些什麼？</span>", "留個言吧……</span>", 1)
                    # The real group composer shows one counter button ("相片／影片，已新增N張／段")
                    # and a single remove-all button, never per-photo remove buttons.
                    .replace(
                        'aria-label="${n.endsWith(".mp4") ? "移除影片" : "移除相片"}">x</div>',
                        'aria-label="${n === state.files[0] ? "相片／影片，已新增" + state.files.length + "張／段" : "移除貼文附件"}">x</div>',
                    )
                    .replace("__DRAFT__", state.fb_draft)
                    .replace("__TAG_SUGGESTION__", "false")
                )
            elif self.path.startswith("/fb"):
                page = _FACEBOOK_HTML.replace("__DRAFT__", state.fb_draft).replace(
                    "__TAG_SUGGESTION__", "true" if state.tag_suggestion else "false"
                )
                if state.fb_composer_is_page:
                    # /post/create loaded as a page (observed 2026-12-26): same form, no dialog.
                    page = page.replace('dialog.setAttribute("role", "dialog");', "")
                    page = page.replace(
                        '<div id="feed">',
                        '<div id="feed"><form><div role="textbox" contenteditable="true" '
                        'aria-label="留言"></div></form>',
                    )
                self._send_html(page)
            elif self.path.startswith("/x/logged-out"):
                self._send_html(_TWITTER_LOGGED_OUT_HTML)
            elif self.path.startswith("/x"):
                self._send_html(_TWITTER_HTML.replace("__OTHER_ID__", str(_snowflake_id())))
            elif self.path.startswith("/kirby_tester"):
                self._send_html(self._profile())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            if self.path == "/api/graphql/":
                if state.fb_rejects:
                    self._send_json({"errors": [{"message": "temporarily blocked"}]})
                    return
                state.fb_posts.append(json.loads(parse_qs(raw)["variables"][0]))
                if state.group_video_reply:
                    # A group video (observed 2026-12-20..26) names the post only in story_id.
                    story_id = base64.b64encode(b"S:_I100000000000001:VK:4153449524950393").decode()
                    self._send_json({"data": {"story_create": {
                        "story_id": story_id, "post_id": None,
                        "publishing_flow": "FALLBACK", "story": None,
                    }}})
                    return
                url = f"http://127.0.0.1:{self.server.server_port}/user/posts/1001"
                self._send_json(
                    {"data": {"story_create": {"story_id": "S1", "post_id": "1001", "story": {"url": url}}}}
                )
                return
            if self.path == "/api/x-post":
                if not state.x_drops_post:
                    state.x_posts.insert(0, json.loads(raw))
                    state.x_ids.insert(0, _snowflake_id())
                self._send_json({"ok": True})
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


CHROME_STARTUP_TIMEOUT_SECONDS = 30


def _wait_for_cdp(proc: subprocess.Popen, cdp_url: str, log_path: Path) -> None:
    deadline = time.monotonic() + CHROME_STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            if requests.get(f"{cdp_url}/json/version", timeout=0.5).ok:
                return
        except requests.RequestException:
            pass
        threading.Event().wait(0.1)
    if proc.poll() is None:
        outcome = f"did not answer within {CHROME_STARTUP_TIMEOUT_SECONDS}s"
    else:
        outcome = f"exited with code {proc.returncode}"
    tail = log_path.read_bytes()[-2000:].decode("utf-8", "replace")
    raise RuntimeError(f"Real Chrome CDP did not start: Chrome {outcome}. stderr tail:\n{tail}")


@contextmanager
def _launch_real_chrome_cdp(user_data_dir: Path) -> Iterator[str]:
    chrome = _find_chrome_executable()
    port = _find_free_port()
    log_path = user_data_dir.with_name(f"chrome_{port}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            [
                chrome,
                f"--remote-debugging-port={port}",
                f"--user-data-dir={user_data_dir}",
                "--headless=new",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-gpu",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
    cdp_url = f"http://127.0.0.1:{port}"
    try:
        _wait_for_cdp(proc, cdp_url, log_path)
        yield cdp_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _open_tabs(cdp_url: str) -> dict[str, str]:
    targets = requests.get(f"{cdp_url}/json/list", timeout=5).json()
    return {t["id"]: t["url"] for t in targets if t["type"] == "page"}


@contextmanager
def _attached(cdp_url: str) -> Iterator[Browser]:
    with sync_playwright() as playwright:
        yield playwright.chromium.connect_over_cdp(cdp_url)


def _history_length(cdp_url: str) -> int:
    with _attached(cdp_url) as browser:
        return int(browser.contexts[0].pages[0].evaluate("history.length"))


def _window_bounds(cdp_url: str) -> dict[str, int]:
    with _attached(cdp_url) as browser:
        session = browser.contexts[0].new_cdp_session(browser.contexts[0].pages[0])
        return session.send("Browser.getWindowForTarget")["bounds"]


def _close_chrome(cdp_url: str) -> None:
    with _attached(cdp_url) as browser:
        browser.new_browser_cdp_session().send("Browser.close")
    for _ in range(100):
        try:
            requests.get(f"{cdp_url}/json/version", timeout=0.5)
        except requests.RequestException:
            return
        threading.Event().wait(0.1)


class BrowserCdpPublishingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Chrome helper processes can outlive the browser and keep files here open on Windows.
        cls._tmp = tempfile.TemporaryDirectory(prefix="browser-cdp-bdd-", ignore_cleanup_errors=True)
        cls.root = Path(cls._tmp.name)
        cls.profile_dir = cls.root / "chrome_profile"
        cls.profile_dir.mkdir(parents=True, exist_ok=True)
        cls.output_root = cls.root / "output"
        cls.output_root.mkdir(parents=True, exist_ok=True)
        cls.image_path = cls.output_root / "kirby_scene.png"
        Image.new("RGB", (64, 64), (245, 130, 170)).save(cls.image_path)
        # One real Chrome serves every test; each publish reuses its single tab and leaves it blank.
        cls._chrome_stack = ExitStack()
        cls.cdp_url = cls._chrome_stack.enter_context(_launch_real_chrome_cdp(cls.profile_dir))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._chrome_stack.close()
        cls._tmp.cleanup()

    @contextmanager
    def _chrome(self) -> Iterator[str]:
        yield self.cdp_url

    def test_user_given_logged_in_chrome_cdp_when_publishing_to_facebook_profile_then_text_and_media_are_posted_with_receipt(
        self,
    ) -> None:
        """User Given a logged-in Chrome CDP session and media When publishing to facebook_profile Then composer attaches media, posts, and records a verified receipt."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            config = BrowserCdpConfig(
                cdp_url=cdp_url,
                facebook_url=f"{base_url}/fb",
                action_delay_seconds=0.0,
                screenshot_dir=self.output_root / "screenshots",
            )
            receipt = publish_via_browser(
                "facebook_profile",
                caption="卡比今天也在散步",
                hashtags="#Kirby",
                media_paths=[str(self.image_path)],
                config=config,
            )

        self.assertTrue(receipt["verified"])
        self.assertEqual(receipt["visibility"], "public")
        self.assertEqual(receipt["status"], "published")
        self.assertIn("/posts/1001", receipt["external_id"])
        self.assertEqual(len(state.fb_posts), 1)
        self.assertIn("卡比今天也在散步", str(state.fb_posts[0]["text"]))
        self.assertIn("#Kirby", str(state.fb_posts[0]["text"]))
        self.assertEqual(state.fb_posts[0]["files"], ["kirby_scene.png"])

    def test_user_given_a_tag_suggestion_that_takes_over_enter_when_a_multiline_caption_is_posted_then_the_text_is_unchanged(
        self,
    ) -> None:
        """User Given a Facebook composer that offers a tag while a word is typed When a multiline caption is posted Then the posted text is exactly the caption."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.tag_suggestion = True
            config = BrowserCdpConfig(
                cdp_url=cdp_url,
                facebook_url=f"{base_url}/fb",
                action_delay_seconds=0.0,
                screenshot_dir=self.output_root / "screenshots",
            )
            publish_via_browser(
                "facebook_profile",
                caption="要用全盈+PAY\n有的話就等",
                media_paths=[str(self.image_path)],
                config=config,
            )

        self.assertEqual(str(state.fb_posts[0]["text"]).split(), ["要用全盈+PAY", "有的話就等"])

    def test_user_given_a_group_id_when_publishing_to_facebook_group_then_the_group_composer_posts_and_records_the_group(
        self,
    ) -> None:
        """Given a numeric group id When publishing to facebook_group Then the group page composer posts with a group receipt and check mode posts nothing."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            config = BrowserCdpConfig(
                cdp_url=cdp_url,
                facebook_url=f"{base_url}/fb",
                action_delay_seconds=0.0,
                screenshot_dir=self.output_root / "screenshots",
            )
            ready = publish_via_browser(
                "facebook_group",
                caption="群組預檢",
                media_paths=[str(self.image_path)],
                config=config,
                submit=False,
                group_id="3208727879422567",
            )
            self.assertEqual(state.fb_posts, [])
            receipt = publish_via_browser(
                "facebook_group",
                caption="卡比今天也在散步",
                hashtags="#Kirby",
                media_paths=[str(self.image_path)],
                config=config,
                group_id="3208727879422567",
            )

        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["details"]["group_id"], "3208727879422567")
        self.assertEqual(state.group_paths, ["/groups/3208727879422567/"] * 2)  # the page really requested
        self.assertEqual(receipt["status"], "published")
        self.assertFalse(receipt["verified"])  # submission proven, publication (approval queue) is not
        self.assertEqual(receipt["visibility"], "group")
        self.assertEqual(receipt["details"]["group_id"], "3208727879422567")
        self.assertEqual(len(state.fb_posts), 1)
        self.assertIn("卡比今天也在散步", str(state.fb_posts[0]["text"]))

    def _publish_group_video(self, *, visible: bool) -> dict[str, object]:
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.group_video_reply = True
            state.group_post_visible = visible
            try:
                return publish_via_browser(
                    "facebook_group",
                    caption="⚖️ 昨天明明只點沙拉\n\n模板在這裡",
                    media_paths=[str(self.image_path)],
                    config=BrowserCdpConfig(
                        cdp_url=cdp_url,
                        facebook_url=f"{base_url}/fb",
                        action_delay_seconds=0.0,
                        action_timeout_ms=3_000,
                        screenshot_dir=self.output_root / "screenshots",
                    ),
                    group_id="3208727879422567",
                )
            finally:
                self.assertEqual(len(state.fb_posts), 1)

    def test_user_given_a_group_video_whose_reply_has_no_post_id_when_the_post_is_visible_then_it_is_confirmed(
        self,
    ) -> None:
        """User Given Facebook answers a group video with only a story id When the post opens in the group Then the receipt is published with its link."""
        receipt = self._publish_group_video(visible=True)
        self.assertEqual(receipt["status"], "published")
        self.assertTrue(receipt["verified"])
        self.assertTrue(
            str(receipt["external_id"]).endswith("/groups/3208727879422567/posts/4153449524950393/")
        )

    def test_user_given_a_group_video_whose_reply_has_no_post_id_when_the_post_is_not_visible_then_success_is_not_claimed(
        self,
    ) -> None:
        """User Given only a story id When the post does not open and the caption appears only in the feed Then the result stays unconfirmed and names the link to check."""
        with self.assertRaisesRegex(BrowserCdpUnconfirmedError, "/posts/4153449524950393/"):
            self._publish_group_video(visible=False)

    def test_user_given_facebook_opens_the_composer_as_a_page_when_publishing_to_the_profile_then_it_is_posted(
        self,
    ) -> None:
        """User Given the profile composer is a full page beside a comment box When publishing Then the caption and media go into the composer and are posted once."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.fb_composer_is_page = True
            receipt = publish_via_browser(
                "facebook_profile",
                caption="整頁式發文",
                media_paths=[str(self.image_path)],
                config=BrowserCdpConfig(
                    cdp_url=cdp_url,
                    facebook_url=f"{base_url}/fb",
                    action_delay_seconds=0.0,
                    action_timeout_ms=3_000,
                    screenshot_dir=self.output_root / "screenshots",
                ),
            )
        self.assertEqual(receipt["status"], "published")
        self.assertEqual([post["text"] for post in state.fb_posts], ["整頁式發文"])
        self.assertEqual(state.fb_posts[0]["files"], ["kirby_scene.png"])

    @contextmanager
    def _bridge(self, base_url: str) -> Iterator[str]:
        server = create_bridge_server(
            port=0,
            allowed_output_root=self.output_root,
            base_config=BrowserCdpConfig(
                cdp_url=self.cdp_url,
                facebook_url=f"{base_url}/fb",
                action_delay_seconds=0.0,
                action_timeout_ms=3_000,
                post_submit_timeout_ms=10_000,
            ),
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_user_given_joined_groups_when_listing_them_through_the_bridge_then_each_has_its_name_and_numeric_id(
        self,
    ) -> None:
        """User Given groups with numeric and vanity addresses When the PC lists them through the bridge Then every group comes back with its full name and numeric id, and a foreign host name is refused."""
        with _serve_social_pages() as (base_url, _), self._bridge(base_url) as bridge_url:
            groups = list_joined_facebook_groups(BrowserCdpConfig(bridge_url=bridge_url))
            foreign = requests.get(f"{bridge_url}/groups", headers={"Host": "evil.example"}, timeout=10)

        self.assertEqual(
            sorted((group["id"], group["name"]) for group in groups),
            [("123456789", "繪圖練習社"), ("222222222", "影片研究社"), ("333333333", "咒語研究社")],
        )
        self.assertEqual(foreign.status_code, 403)

    def test_user_given_a_page_that_shows_fewer_groups_than_it_states_when_listing_then_no_partial_list_is_returned(
        self,
    ) -> None:
        """User Given only part of the joined groups loaded When the PC lists them Then it fails instead of returning a list that would drop groups."""
        with _serve_social_pages() as (base_url, state), self._bridge(base_url) as bridge_url:
            state.joined_total = 7
            with self.assertRaisesRegex(BrowserCdpError, "read 3 groups but the page states 7"):
                list_joined_facebook_groups(BrowserCdpConfig(bridge_url=bridge_url))

    def test_user_given_a_group_id_that_is_not_a_plain_number_when_publishing_then_nothing_is_attempted(self) -> None:
        """Given a missing, URL-shaped, or misplaced group id Then the call is refused before any browser is touched."""
        config = BrowserCdpConfig(cdp_url="http://127.0.0.1:1", action_delay_seconds=0.0)
        for bad in ("", "https://www.facebook.com/groups/123456", "123/../456"):
            with self.assertRaises(ValueError):
                publish_via_browser("facebook_group", caption="x", config=config, group_id=bad)
        with self.assertRaises(ValueError):
            publish_via_browser("facebook_group", caption="x", config=config, group_id="３２０８７２７８７９４２２５６７")
        with self.assertRaises(ValueError):
            publish_via_browser("twitter", caption="x", config=config, group_id="3208727879422567")

    def test_user_given_a_group_page_that_redirects_to_another_group_when_publishing_then_nothing_is_typed(self) -> None:
        """Given a group URL that lands on a different numeric group Then the publisher refuses before touching the composer."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            config = BrowserCdpConfig(
                cdp_url=cdp_url,
                facebook_url=f"{base_url}/fb",
                action_delay_seconds=0.0,
                screenshot_dir=self.output_root / "screenshots",
            )
            with self.assertRaises(BrowserCdpError):
                publish_via_browser(
                    "facebook_group", caption="x", config=config, submit=False, group_id="11111111"
                )
        self.assertEqual(state.fb_posts, [])

    def test_user_given_logged_in_chrome_cdp_when_publishing_to_twitter_then_tweet_and_media_are_posted_with_receipt(
        self,
    ) -> None:
        """User Given a logged-in Chrome CDP session and media When publishing to twitter Then tweet and media post via browser and return a verified status receipt."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            config = BrowserCdpConfig(
                cdp_url=cdp_url,
                twitter_url=f"{base_url}/x/home",
                action_delay_seconds=0.0,
                screenshot_dir=self.output_root / "screenshots",
            )
            receipt = publish_via_browser(
                "twitter",
                caption="Kirby star ride",
                hashtags="#Kirby",
                media_paths=[str(self.image_path)],
                config=config,
            )

        self.assertTrue(receipt["verified"])
        self.assertEqual(receipt["visibility"], "public")
        self.assertEqual(receipt["status"], "published")
        self.assertTrue(
            receipt["external_id"].endswith(f"/kirby_tester/status/{state.x_ids[0]}")
        )
        self.assertEqual(len(state.x_posts), 1)
        self.assertIn("Kirby star ride", str(state.x_posts[0]["text"]))
        self.assertEqual(state.x_posts[0]["files"], ["kirby_scene.png"])

    def test_user_given_checkpoint_or_login_screen_when_publishing_via_cdp_then_fail_fast_and_save_screenshot(
        self,
    ) -> None:
        """User Given Chrome CDP lands on a login or checkpoint page When publishing is attempted Then it aborts before typing, saves a failure screenshot, and raises BrowserCdpAuthError."""
        screenshot_dir = self.output_root / "auth_errors"
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            config = BrowserCdpConfig(
                cdp_url=cdp_url,
                facebook_url=f"{base_url}/fb/checkpoint",
                action_delay_seconds=0.0,
                screenshot_dir=screenshot_dir,
            )
            with self.assertRaises(BrowserCdpAuthError):
                publish_via_browser(
                    "facebook_profile",
                    caption="Should never post",
                    media_paths=[str(self.image_path)],
                    config=config,
                )

        self.assertEqual(state.fb_posts, [])
        self.assertTrue(list(screenshot_dir.glob("*.png")))

    def test_user_given_docker_bridge_server_when_publishing_container_paths_then_bridge_maps_paths_and_records_manifest(
        self,
    ) -> None:
        """User Given the Windows host bridge is running When SocialServiceTools publishes facebook_profile and twitter via bridge_url Then container paths resolve to host output files and publish_manifest.json records public receipts."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            bridge = create_bridge_server(
                host="127.0.0.1",
                port=0,
                repo_root=self.root,
                allowed_output_root=self.output_root,
                auth_token="secret-bridge-token",
                base_config=BrowserCdpConfig(
                    cdp_url=cdp_url,
                    facebook_url=f"{base_url}/fb",
                    twitter_url=f"{base_url}/x/home",
                        action_delay_seconds=0.0,
                ),
            )
            bridge_thread = threading.Thread(target=bridge.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            bridge_thread.start()
            try:
                bridge_url = f"http://127.0.0.1:{bridge.server_port}"
                tools = SocialServiceTools(self.output_root)
                result = tools.publish_social(
                    {
                        "media_paths": ["/app/output/kirby_scene.png"],
                        "caption": "Bridge test post",
                        "hashtags": "#Kirby",
                        "platforms": ["facebook_profile", "twitter"],
                        "platform_configs": {
                            "facebook_profile": {
                                "bridge_url": bridge_url,
                                "bridge_token": "secret-bridge-token",
                            },
                            "twitter": {
                                "mode": "browser_cdp",
                                "bridge_url": bridge_url,
                                "bridge_token": "secret-bridge-token",
                            },
                        },
                        "manifest_dir": str(self.output_root),
                    }
                )
            finally:
                bridge.shutdown()
                bridge.server_close()
                bridge_thread.join(timeout=2)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["publication_state"], "published")
        self.assertTrue(result["publicly_visible"])
        self.assertTrue(result["publish_receipts"]["facebook_profile"]["verified"])
        self.assertTrue(result["publish_receipts"]["twitter"]["verified"])
        self.assertEqual(len(state.fb_posts), 1)
        self.assertEqual(len(state.x_posts), 1)

    def test_user_given_safe_poc_publish_mode_when_dispatching_browser_platforms_then_live_posting_is_blocked(
        self,
    ) -> None:
        """User Given publish_mode is safe_poc When dispatching facebook_profile or twitter Then live browser posting is blocked."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            tools = SocialServiceTools(self.output_root)
            result = tools.publish_social(
                {
                    "media_paths": [str(self.image_path)],
                    "caption": "Safe POC should not post",
                    "platforms": ["facebook_profile", "twitter"],
                    "publish_mode": "safe_poc",
                    "platform_configs": {
                        "facebook_profile": {
                            "cdp_url": cdp_url,
                            "facebook_url": f"{base_url}/fb",
                        },
                        "twitter": {
                            "mode": "browser_cdp",
                            "cdp_url": cdp_url,
                            "twitter_url": f"{base_url}/x/home",
                        },
                    },
                }
            )

        self.assertEqual(result["status"], "partial_failure")
        self.assertFalse(result["results"]["facebook_profile"])
        self.assertFalse(result["results"]["twitter"])
        self.assertEqual(state.fb_posts, [])
        self.assertEqual(state.x_posts, [])

    def test_user_given_unreachable_cdp_when_authenticating_then_clear_error_is_raised(self) -> None:
        """User Given Chrome CDP is not listening When publish_via_browser runs Then a clear BrowserCdpError is raised."""
        unused_port = _find_free_port()
        with self.assertRaises(BrowserCdpError):
            publish_via_browser(
                "facebook_profile",
                caption="hello",
                config=BrowserCdpConfig(cdp_url=f"http://127.0.0.1:{unused_port}"),
            )

    def _config(self, cdp_url: str, base_url: str, **overrides: object) -> BrowserCdpConfig:
        options: dict[str, object] = {
            "cdp_url": cdp_url,
            "facebook_url": f"{base_url}/fb",
            "twitter_url": f"{base_url}/x/home",
            "action_delay_seconds": 0.0,
            "action_timeout_ms": 5_000,
            "post_submit_timeout_ms": 5_000,
            "screenshot_dir": self.output_root / "screenshots",
        }
        options.update(overrides)
        return BrowserCdpConfig(**options)  # type: ignore[arg-type]

    def test_user_given_an_open_automation_tab_when_checking_and_publishing_repeatedly_then_that_tab_is_reused(
        self,
    ) -> None:
        """User Given the automation browser already has a tab When I check (without posting) and then publish to both platforms Then the check reports ready, only the real publish posts, the same tab does the work, and it is left blank."""
        # Its own fresh Chrome: Chrome caps a tab's history at 50, which the shared one may already have reached.
        with _serve_social_pages() as (base_url, state), _launch_real_chrome_cdp(self.root / "tab_profile") as cdp_url:
            tabs_before = _open_tabs(cdp_url)
            checks = [
                publish_via_browser(
                    platform,
                    caption="預檢",
                    media_paths=[str(self.image_path)],
                    config=self._config(cdp_url, base_url),
                    submit=False,
                )
                for platform in ("facebook_profile", "twitter")
            ]
            for platform in ("facebook_profile", "twitter"):
                publish_via_browser(platform, caption="沿用分頁", config=self._config(cdp_url, base_url))
            tabs_after = _open_tabs(cdp_url)
            visits = _history_length(cdp_url)

        self.assertEqual([check["status"] for check in checks], ["ready", "ready"])
        self.assertEqual(list(tabs_after), list(tabs_before))
        self.assertEqual(list(tabs_after.values()), ["about:blank"])
        self.assertGreater(visits, 4)
        self.assertEqual(len(state.fb_posts), 1)
        self.assertEqual(len(state.x_posts), 1)

    @unittest.skipUnless(sys.platform == "win32", "the host bridge runs on the Windows desktop")
    def test_user_given_i_am_using_the_screen_when_the_bridge_starts_chrome_then_its_window_stays_off_screen(
        self,
    ) -> None:
        """User Given I am working on my screen When the bridge starts the automation Chrome Then the window is off-screen and the browser does not announce itself as headless."""
        port = _find_free_port()
        cdp_url = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryDirectory(prefix="chrome-hidden-", ignore_cleanup_errors=True) as profile:
            ensure_chrome_running(cdp_url, Path(profile))
            try:
                window = _window_bounds(cdp_url)
                agent = requests.get(f"{cdp_url}/json/version", timeout=5).json()["User-Agent"]
            finally:
                _close_chrome(cdp_url)

        self.assertLess(window["left"] + window["width"], 0)
        self.assertNotIn("Headless", agent)

    def test_user_given_a_long_chinese_caption_when_publishing_to_twitter_then_it_is_shortened_to_fit_and_posted(
        self,
    ) -> None:
        """User Given a Chinese caption longer than X allows When publishing to twitter Then it is shortened to fit the weighted limit and posted."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            receipt = publish_via_browser(
                "twitter",
                caption="卡比散步" * 60,
                config=self._config(cdp_url, base_url),
            )

        self.assertTrue(receipt["verified"])
        posted = str(state.x_posts[0]["text"])
        self.assertTrue(posted.startswith("卡比散步"))
        self.assertLessEqual(len(posted), 141)

    def test_user_given_a_leftover_facebook_draft_when_publishing_then_only_the_new_caption_is_posted(
        self,
    ) -> None:
        """User Given Facebook restores an old draft When publishing Then only the new caption is posted."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.fb_draft = "上次沒送出的草稿"
            publish_via_browser(
                "facebook_profile",
                caption="今天的新貼文",
                config=self._config(cdp_url, base_url),
            )

        self.assertEqual(str(state.fb_posts[0]["text"]).strip(), "今天的新貼文")

    def test_user_given_facebook_does_not_confirm_when_publishing_then_success_is_not_claimed(
        self,
    ) -> None:
        """User Given Facebook rejects a submitted post When publishing Then no success receipt is produced and the user is told to check the account first."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.fb_rejects = True
            with self.assertRaises(BrowserCdpUnconfirmedError):
                publish_via_browser(
                    "facebook_profile",
                    caption="Kirby star ride",
                    config=self._config(cdp_url, base_url, post_submit_timeout_ms=1_000),
                )

    def test_user_given_a_logged_out_x_session_when_publishing_then_login_is_requested(self) -> None:
        """User Given X shows its logged-out landing page When publishing to twitter Then an authentication error is raised and nothing is posted."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            with self.assertRaises(BrowserCdpAuthError):
                publish_via_browser(
                    "twitter",
                    caption="Should never post",
                    config=self._config(cdp_url, base_url, twitter_url=f"{base_url}/x/logged-out"),
                )

        self.assertEqual(state.x_posts, [])

    def test_user_given_a_missing_media_file_when_publishing_then_nothing_is_posted_without_it(self) -> None:
        """User Given a media file that no longer exists When publishing Then the post fails instead of going out as text only."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            with self.assertRaises(BrowserCdpError):
                publish_via_browser(
                    "facebook_profile",
                    caption="hello",
                    media_paths=[str(self.output_root / "gone.png")],
                    config=self._config(cdp_url, base_url),
                )

        self.assertEqual(state.fb_posts, [])

    def test_user_given_a_web_page_posting_to_the_bridge_when_it_is_not_a_json_request_then_nothing_is_published(
        self,
    ) -> None:
        """User Given some web page in a browser sends a form-style request to the bridge When it arrives Then it is refused and nothing is published."""
        with _serve_social_pages() as (base_url, state):
            bridge = create_bridge_server(
                host="127.0.0.1",
                port=0,
                repo_root=self.root,
                allowed_output_root=self.output_root,
                base_config=self._config("http://127.0.0.1:1", base_url),
            )
            thread = threading.Thread(target=bridge.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                response = requests.post(
                    f"http://127.0.0.1:{bridge.server_port}/publish",
                    data=json.dumps({"platform": "facebook_profile", "caption": "csrf"}),
                    headers={"Content-Type": "text/plain"},
                    timeout=30,
                )
            finally:
                bridge.shutdown()
                bridge.server_close()
                thread.join(timeout=2)

        self.assertEqual(response.status_code, 415)
        self.assertEqual(state.fb_posts, [])

    def test_user_given_a_recent_post_of_my_own_when_a_media_only_tweet_never_appears_then_the_older_post_is_not_claimed(
        self,
    ) -> None:
        """User Given I tweeted moments ago When a media-only submit produces no new tweet Then my earlier tweet is not reported as the new one."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.x_recent_own_post = True
            state.x_drops_post = True
            with self.assertRaises(BrowserCdpUnconfirmedError):
                publish_via_browser(
                    "twitter",
                    caption="",
                    media_paths=[str(self.image_path)],
                    config=self._config(cdp_url, base_url, post_submit_timeout_ms=1_000),
                )

    def test_user_given_an_unconfirmed_post_when_publishing_through_social_tools_then_it_is_recorded_as_unconfirmed(
        self,
    ) -> None:
        """User Given X never confirms a submitted post When the social tool records the result Then it is marked unconfirmed rather than plainly failed."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.x_drops_post = True
            result = SocialServiceTools(self.output_root).publish_social(
                {
                    "media_paths": [str(self.image_path)],
                    "caption": "Kirby star ride",
                    "platforms": ["twitter"],
                    "platform_configs": {
                        "twitter": {
                            "mode": "browser_cdp",
                            "cdp_url": cdp_url,
                            "twitter_url": f"{base_url}/x/home",
                            "action_delay_seconds": 0,
                            "action_timeout_ms": 5000,
                            "post_submit_timeout_ms": 1000,
                        }
                    },
                }
            )

        self.assertEqual(result["publication_state"], "unconfirmed")
        self.assertFalse(result["publicly_visible"])
        self.assertEqual(result["publish_receipts"]["twitter"]["status"], "unconfirmed")

    def test_user_given_the_bridge_connection_drops_after_a_publish_request_when_waiting_then_the_result_is_unconfirmed(
        self,
    ) -> None:
        """User Given the bridge accepts a publish request and the connection then drops When waiting for the result Then it is reported as unconfirmed, not as safely failed."""

        class DroppingBridge(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.close_connection = True

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), DroppingBridge)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with self.assertRaises(BrowserCdpUnconfirmedError):
                publish_via_browser(
                    "twitter",
                    caption="hello",
                    config=BrowserCdpConfig(bridge_url=f"http://127.0.0.1:{server.server_port}"),
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_user_given_the_own_profile_cannot_be_read_when_publishing_to_twitter_then_nothing_is_submitted(
        self,
    ) -> None:
        """User Given X fails to show my profile When publishing Then it stops before posting, because the result could not be verified."""
        with _serve_social_pages() as (base_url, state), self._chrome() as cdp_url:
            state.x_profile_unreadable = True
            with self.assertRaisesRegex(BrowserCdpError, "own profile") as raised:
                publish_via_browser(
                    "twitter",
                    caption="Kirby star ride",
                    config=self._config(cdp_url, base_url, action_timeout_ms=500),
                )

        self.assertNotIsInstance(raised.exception, BrowserCdpUnconfirmedError)
        self.assertEqual(state.x_posts, [])

    def test_user_given_a_bridge_without_a_token_when_reached_by_another_host_name_or_exposed_to_the_network_then_it_refuses(
        self,
    ) -> None:
        """User Given the bridge has no token When a foreign host name reaches it or it is asked to listen on the network Then it refuses."""
        with self.assertRaises(ValueError):
            create_bridge_server(host="0.0.0.0", port=0, repo_root=self.root)

        bridge = create_bridge_server(host="127.0.0.1", port=0, repo_root=self.root)
        thread = threading.Thread(target=bridge.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            response = requests.post(
                f"http://127.0.0.1:{bridge.server_port}/publish",
                json={"platform": "twitter", "caption": "rebound"},
                headers={"Host": "evil.example.com"},
                timeout=10,
            )
        finally:
            bridge.shutdown()
            bridge.server_close()
            thread.join(timeout=2)

        self.assertEqual(response.status_code, 403)

    def test_user_given_existing_chrome_user_data_when_cloning_profile_then_session_files_copy_without_caches(
        self,
    ) -> None:
        """User Given an existing Chrome User Data folder When cloning a profile Then Local State and session files copy while caches and lock files are skipped."""
        with tempfile.TemporaryDirectory(prefix="chrome-clone-src-") as src_tmp, tempfile.TemporaryDirectory(
            prefix="chrome-clone-dst-"
        ) as dst_tmp:
            src_root = Path(src_tmp)
            dst_root = Path(dst_tmp)
            (src_root / "Local State").write_text(
                json.dumps(
                    {
                        "os_crypt": {"app_bound_encrypted_key": "test"},
                        "profile": {
                            "info_cache": {
                                "Default": {"name": "Personal"},
                                "Profile 1": {"name": "Work"},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            (src_root / "Default").mkdir(parents=True, exist_ok=True)
            profile_dir = src_root / "Profile 1"
            (profile_dir / "Network").mkdir(parents=True, exist_ok=True)
            (profile_dir / "Network" / "Cookies").write_bytes(b"sqlite-cookies")
            (profile_dir / "Preferences").write_text("{}", encoding="utf-8")
            (profile_dir / "Cache" / "Cache_Data").mkdir(parents=True, exist_ok=True)
            (profile_dir / "Cache" / "Cache_Data" / "big.bin").write_bytes(b"cache")
            (src_root / "SingletonLock").write_text("lock", encoding="utf-8")

            cloned = clone_chrome_profile(
                source_user_data_dir=src_root,
                target_user_data_dir=dst_root,
                profile_directory="Profile 1",
            )

            self.assertEqual(cloned["profile_directory"], "Profile 1")
            self.assertTrue((dst_root / "Local State").is_file())
            self.assertTrue((dst_root / "Profile 1" / "Network" / "Cookies").is_file())
            self.assertTrue((dst_root / "Profile 1" / "Preferences").is_file())
            self.assertFalse((dst_root / "Profile 1" / "Cache").exists())
            self.assertFalse((dst_root / "SingletonLock").exists())


if __name__ == "__main__":
    unittest.main()
