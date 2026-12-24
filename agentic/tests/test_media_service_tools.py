from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from agentic.tools.comfyui.client import AgenticComfyCommunicator
from agentic.tools.social_native import (
    InstagramGraphPlatform,
    MediaPost,
    SocialMediaManager,
    ThreadsPlatform,
)
from agentic.tools.social_services import SocialServiceTools




class PublishingDeliveryVariantTests(unittest.TestCase):
    def test_user_given_landscape_video_when_preparing_delivery_then_reels_are_vertical_and_youtube_keeps_source(self) -> None:
        """User Given a generated landscape video When delivery is prepared Then each platform gets its contract."""
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg and ffprobe are required for delivery variant evidence")
        with tempfile.TemporaryDirectory(prefix="mediaoverload-delivery-variant-") as temp_dir:
            root = Path(temp_dir)
            source = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=orange:s=640x360:r=12:d=1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-y",
                    str(source),
                ],
                check=True,
            )

            variants = SocialServiceTools(root / "runtime").process_media(
                {
                    "media_paths": [str(source)],
                    "output_dir": str(root / "publish_ready"),
                    "platforms": ["instagram_graph", "facebook", "youtube"],
                }
            )["delivery_variants"]

            instagram_delivery = variants["instagram_graph"]["delivery"][0]
            facebook_delivery = variants["facebook"]["delivery"][0]
            youtube_delivery = variants["youtube"]["delivery"][0]
            self.assertEqual(instagram_delivery["aspect_ratio"], "9:16")
            self.assertEqual((instagram_delivery["width"], instagram_delivery["height"]), (720, 1280))
            self.assertEqual(facebook_delivery["media_path"], instagram_delivery["media_path"])
            self.assertEqual(youtube_delivery["media_path"], str(source))
            self.assertEqual(youtube_delivery["aspect_ratio"], "16:9")

    def test_user_given_transparent_png_when_preparing_publication_media_then_jpeg_is_written_and_source_is_preserved(self) -> None:
        """User Given a transparent PNG When publication media is prepared Then an opaque JPEG is staged and the original image remains available."""
        with tempfile.TemporaryDirectory(prefix="mediaoverload-image-delivery-") as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "source"
            source_dir.mkdir()
            source = source_dir / "cover.png"
            image = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
            image.paste((220, 20, 30, 255), (0, 0, 32, 32))
            image.save(source)
            output_dir = root / "publish_ready"

            result = SocialServiceTools(root / "runtime").process_media(
                {
                    "media_paths": [str(source)],
                    "output_dir": str(output_dir),
                    "platforms": ["instagram_graph"],
                }
            )

            converted = Path(result["media_paths"][0])
            self.assertEqual(converted, output_dir / "cover.jpg")
            self.assertTrue(source.is_file())
            self.assertEqual(
                result["delivery_variants"]["instagram_graph"]["media_paths"],
                [str(converted)],
            )
            with Image.open(converted) as saved:
                self.assertEqual(saved.format, "JPEG")
                self.assertEqual(saved.size, (640, 320))
                rgb = saved.convert("RGB")
                self.assertGreater(rgb.getpixel((160, 160))[0], 170)
                self.assertGreater(min(rgb.getpixel((480, 160))), 235)

    def test_user_given_a_tall_hires_render_when_preparing_publication_media_then_only_the_width_is_capped(self) -> None:
        """User Given 4:5, 9:16 and 1:2 renders larger than social limits When publication media is prepared Then each is delivered at the full 1440 width with its whole height, not shrunk by its long side."""
        with tempfile.TemporaryDirectory(prefix="mediaoverload-tall-delivery-") as temp_dir:
            root = Path(temp_dir)
            sources = {(1792, 2240): (1440, 1800), (1440, 2560): (1440, 2560), (1440, 2880): (1440, 2880)}
            for width, height in sources:
                Image.new("RGB", (width, height), "#203050").save(root / f"{width}x{height}.png")

            result = SocialServiceTools(root / "runtime").process_media(
                {
                    "media_paths": [str(root / f"{w}x{h}.png") for w, h in sources],
                    "output_dir": str(root / "publish_ready"),
                    "platforms": [],
                }
            )

            for path, expected in zip(result["media_paths"], sources.values(), strict=True):
                with Image.open(path) as delivered:
                    self.assertEqual(delivered.size, expected)

    def test_user_given_a_9x16_still_when_preparing_delivery_then_instagram_gets_the_whole_picture_in_4x5_and_others_keep_9x16(self) -> None:
        """User Given a 9:16 still When delivery is prepared Then Instagram, which rejects feed images taller than 4:5, gets a 4:5 frame holding the whole picture, and other platforms get the original shape."""
        with tempfile.TemporaryDirectory(prefix="mediaoverload-tall-still-") as temp_dir:
            root = Path(temp_dir)
            source = root / "tall.png"
            picture = Image.new("RGB", (720, 1280), (40, 60, 90))
            picture.paste((230, 30, 30), (0, 0, 720, 80))
            picture.paste((30, 200, 60), (0, 1200, 720, 1280))
            picture.save(source)

            variants = SocialServiceTools(root / "runtime").process_media(
                {
                    "media_paths": [str(source)],
                    "output_dir": str(root / "publish_ready"),
                    "platforms": ["instagram_graph", "threads"],
                }
            )["delivery_variants"]

            instagram = variants["instagram_graph"]["delivery"][0]
            self.assertEqual(instagram["aspect_ratio"], "4:5")
            self.assertLessEqual(instagram["width"], 1440)
            self.assertEqual(variants["threads"]["delivery"][0]["aspect_ratio"], "9:16")
            with Image.open(instagram["media_path"]) as delivered:
                self.assertEqual(delivered.format, "JPEG")
                middle = delivered.width // 2
                top = delivered.convert("RGB").getpixel((middle, 10))
                bottom = delivered.convert("RGB").getpixel((middle, delivered.height - 10))
            self.assertGreater(top[0], 180)
            self.assertLess(top[1], 90)
            self.assertGreater(bottom[1], 150)
            self.assertLess(bottom[0], 90)

    def test_user_given_landscape_and_tall_stills_together_when_preparing_delivery_then_instagram_shows_every_picture_whole(self) -> None:
        """User Given a landscape and a tall picture published as one set, in either order When delivery is prepared Then Instagram, which crops a carousel to its first picture, gets every picture whole in one shared shape, and other platforms get the original shapes."""
        with tempfile.TemporaryDirectory(prefix="mediaoverload-mixed-stills-") as temp_dir:
            root = Path(temp_dir)
            landscape = Image.new("RGB", (1280, 720), (40, 60, 90))
            landscape.paste((230, 30, 30), (0, 0, 80, 720))
            landscape.paste((30, 200, 60), (1200, 0, 1280, 720))
            landscape.save(root / "landscape.png")
            Image.new("RGB", (1440, 2560), (90, 60, 40)).save(root / "tall.png")

            for order in (["landscape", "tall"], ["tall", "landscape"]):
                with self.subTest(order=order):
                    variants = SocialServiceTools(root / "runtime").process_media(
                        {
                            "media_paths": [str(root / f"{name}.png") for name in order],
                            "output_dir": str(root / "_".join(order)),
                            "platforms": ["instagram_graph", "threads"],
                        }
                    )["delivery_variants"]

                    instagram = variants["instagram_graph"]["delivery"]
                    self.assertEqual({item["aspect_ratio"] for item in instagram}, {"4:5"})
                    self.assertEqual(
                        {item["aspect_ratio"] for item in variants["threads"]["delivery"]}, {"16:9", "9:16"}
                    )
                    with Image.open(instagram[order.index("landscape")]["media_path"]) as delivered:
                        self.assertGreaterEqual(delivered.width, 1280)
                        middle = delivered.height // 2
                        left = delivered.convert("RGB").getpixel((20, middle))
                        right = delivered.convert("RGB").getpixel((delivered.width - 20, middle))
                    self.assertGreater(left[0], 180)
                    self.assertLess(left[1], 90)
                    self.assertGreater(right[1], 150)
                    self.assertLess(right[0], 90)

    def test_user_given_landscape_stills_of_one_shape_when_preparing_delivery_then_instagram_keeps_that_shape(self) -> None:
        """User Given several pictures that all share one landscape shape When delivery is prepared Then Instagram gets them unframed."""
        with tempfile.TemporaryDirectory(prefix="mediaoverload-same-stills-") as temp_dir:
            root = Path(temp_dir)
            sources = [(1280, 720), (1024, 576)]
            for width, height in sources:
                Image.new("RGB", (width, height), "#203050").save(root / f"{width}.png")

            delivery = SocialServiceTools(root / "runtime").process_media(
                {
                    "media_paths": [str(root / f"{width}.png") for width, _ in sources],
                    "output_dir": str(root / "publish_ready"),
                    "platforms": ["instagram_graph"],
                }
            )["delivery_variants"]["instagram_graph"]["delivery"]

            self.assertEqual([item["aspect_ratio"] for item in delivery], ["16:9", "16:9"])


_PREVIEW = {"filename": "ComfyUI_temp_preview_00001_.png", "subfolder": "", "type": "temp"}
_PREVIEW_BYTES = b"preview-bytes"
_COMFY_HISTORY = {
    "/history/prompt-history-success": {"prompt-history-success": {"status": {"completed": True, "status_str": "success"}}},
    "/history/prompt-1": {"prompt-1": {"outputs": {"preview": {"images": [_PREVIEW]}}}},
}


class _ComfyHistoryHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in _COMFY_HISTORY:
            body, content_type = json.dumps(_COMFY_HISTORY[self.path]).encode(), "application/json"
        elif self.path.startswith("/view?"):
            body, content_type = _PREVIEW_BYTES, "image/png"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


class AgenticComfyCommunicatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _ComfyHistoryHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_user_given_comfyui_drops_the_final_websocket_event_when_waiting_then_history_still_finishes_the_render(self) -> None:
        """User Given ComfyUI finished a render but its last websocket event never arrives When the run waits Then the finished history ends the wait instead of hanging."""
        communicator = AgenticComfyCommunicator(host="127.0.0.1", port=self.server.server_port, timeout=1)

        class SilentSocket:
            connected = True
            sock = None

            def settimeout(self, value: float) -> None:
                del value

            def recv(self):
                raise socket.timeout()

        communicator.ws = SilentSocket()  # type: ignore[assignment]
        communicator.wait_for_completion("prompt-history-success")

    def test_save_results_uses_preview_when_comfy_history_has_no_persistent_media(self) -> None:
        """User Given ComfyUI history contains only a temporary preview When results are saved Then the preview is downloaded into the run directory."""
        communicator = AgenticComfyCommunicator(host="127.0.0.1", port=self.server.server_port)
        with tempfile.TemporaryDirectory() as temp_dir:
            success, saved_files = communicator.save_results("prompt-1", str(Path(temp_dir) / "outputs"), "render")
            self.assertTrue(success)
            self.assertEqual(len(saved_files), 1)
            self.assertEqual(Path(saved_files[0]).read_bytes(), _PREVIEW_BYTES)


class SocialServiceToolsTests(unittest.TestCase):
    def test_publish_social_skips_youtube_for_image_only_media(self) -> None:
        tools = SocialServiceTools(Path.cwd())

        class FakePublishing:
            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                del platform_name, platform_config

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                del post, platforms
                raise AssertionError("YouTube must not receive image-only media")

        tools._publishing = FakePublishing()  # type: ignore[assignment]
        result = tools.publish_social(
            {
                "media_paths": ["still.png"],
                "caption": "image post",
                "platforms": ["youtube"],
                "platform_configs": {"youtube": {"config_folder_path": "configs/yt"}},
            }
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["dispatch_status"], "skipped")
        self.assertEqual(result["skipped_platforms"], {"youtube": "requires_video_media"})
        self.assertEqual(result["publication_state"], "not_applicable")

    def test_publish_social_collects_partial_failures(self) -> None:
        """User Given one publisher fails When publishing to multiple platforms Then each result is retained and the overall run reports partial failure."""
        tools = SocialServiceTools(Path.cwd())

        class FakePublishing:
            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                del platform_name, platform_config

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                del post
                platform_name = (platforms or ["instagram_graph"])[0]
                if platform_name == "twitter":
                    raise RuntimeError("404 Not Found")
                return {platform_name: True}

        tools._publishing = FakePublishing()  # type: ignore[assignment]

        result = tools.publish_social(
            {
                "media_paths": ["clip.mp4"],
                "caption": "launch",
                "hashtags": "#kirby",
                "platforms": ["instagram_graph", "twitter"],
                "platform_configs": {
                    "instagram_graph": {"config_folder_path": "configs/ig"},
                    "twitter": {"config_folder_path": "configs/twitter"},
                },
            }
        )

        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["results"], {"instagram_graph": True, "twitter": False})
        self.assertIn("twitter", result["errors"])

    def test_publish_social_writes_external_receipts_to_manifest(self) -> None:
        tools = SocialServiceTools(Path(tempfile.mkdtemp()))

        class FakePublishing:
            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                del platform_name, platform_config

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                del post
                platform_name = (platforms or ["facebook"])[0]
                return {platform_name: True}

            def get_publish_receipts(self) -> dict[str, dict[str, object]]:
                return {
                    "facebook": {
                        "platform": "facebook",
                        "external_id": "video-1",
                        "status": "draft_ready",
                        "verified": True,
                        "visibility": "draft",
                    }
                }

        manifest_dir = Path(tempfile.mkdtemp())
        tools._publishing = FakePublishing()  # type: ignore[assignment]
        result = tools.publish_social(
            {
                "media_paths": ["clip.mp4"],
                "caption": "manifest test",
                "platforms": ["facebook"],
                "platform_configs": {"facebook": {"config_folder_path": "configs/fb"}},
                "platform_bundle": {
                    "facebook": {
                        "caption": "manifest test",
                        "hashtags": "#kirby",
                        "format": "reel",
                        "additional_params": {"facebook_use_reels": True},
                        "content_strategy": {
                            "strategy_version": "2026-08-25.v1",
                            "platform": "facebook",
                            "format": "reel",
                        },
                        "validation": {
                            "is_publish_ready": True,
                            "is_platform_publish_ready": True,
                        },
                    }
                },
                "manifest_dir": str(manifest_dir),
            }
        )

        manifest_path = Path(str(result["manifest_path"]))
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["publish_receipts"]["facebook"]["external_id"], "video-1")
        self.assertEqual(manifest["publication_state"], "staged")
        self.assertFalse(manifest["publicly_visible"])

    def test_publish_social_reports_public_only_after_verified_public_receipts(self) -> None:
        """User Given a publisher reports success When its receipt verifies public visibility Then the result may be reported as publicly published."""
        tools = SocialServiceTools(Path(tempfile.mkdtemp()))

        class FakePublishing:
            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                del platform_name, platform_config

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                del post
                platform_name = (platforms or ["youtube"])[0]
                return {platform_name: True}

            def get_publish_receipts(self) -> dict[str, dict[str, object]]:
                return {
                    "youtube": {
                        "platform": "youtube",
                        "external_id": "public-video-1",
                        "status": "processed",
                        "verified": True,
                        "visibility": "public",
                    }
                }

        tools._publishing = FakePublishing()  # type: ignore[assignment]
        result = tools.publish_social(
            {
                "media_paths": ["clip.mp4"],
                "caption": "public test",
                "platforms": ["youtube"],
                "platform_configs": {"youtube": {"config_folder_path": "configs/yt"}},
            }
        )

        self.assertEqual(result["publication_state"], "published")
        self.assertTrue(result["publicly_visible"])


class _NoCloudinaryUpload:
    def upload(self, _path: str) -> None:
        return None


class InstagramGraphPlatformTests(unittest.TestCase):
    """Reels publishing against a local Graph API that answers like Meta's."""

    def setUp(self) -> None:
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg and ffprobe are required to build a reel")
        self.container_statuses: list[dict[str, str]] = []
        self.published: list[str] = []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _write_json(self, body: dict[str, str]) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                if path.endswith("/me"):
                    self._write_json({"user_id": "123", "username": "kirby"})
                elif path.endswith("/container-1"):
                    status = test.container_statuses.pop(0) if len(test.container_statuses) > 1 else test.container_statuses[0]
                    self._write_json(status)
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                fields = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                if path.endswith("/123/media"):
                    self._write_json({"id": "container-1"})
                elif path.endswith("/123/media_publish"):
                    test.published.append(fields["creation_id"][0])
                    self._write_json({"id": "media-1"})
                else:
                    self.send_error(404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

        directory = Path(tempfile.mkdtemp(prefix="mediaoverload-ig-"))
        self.addCleanup(shutil.rmtree, directory, True)
        (directory / "instagram_graph.env").write_text(
            "IG_GRAPH_ACCESS_TOKEN=test-access-token\n"
            f"IG_GRAPH_ACCESS_TOKEN_EXPIRES_AT={int(time.time()) + 45 * 86400}\n"
            "IG_USER_ID=123\n"
            f"IG_GRAPH_MEDIA_BASE_URL={base_url}/media\n",
            encoding="utf-8",
        )
        self.reel = directory / "reel.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=orange:s=720x1280:r=12:d=1",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(self.reel)],
            check=True,
        )
        local_platform = type(
            "LocalInstagramGraphPlatform",
            (InstagramGraphPlatform,),
            {"GRAPH_API_BASE": base_url, "CONTAINER_POLL_SECONDS": 0.0},
        )
        self.platform = local_platform(str(directory))
        self.platform.cloudinary = _NoCloudinaryUpload()

    def test_user_given_meta_reports_a_transient_container_error_when_publishing_a_reel_then_it_waits_and_publishes(self) -> None:
        """User Given Meta first reports ERROR for a reel container that later finishes When the reel is published Then the post goes out with the published media id."""
        self.container_statuses[:] = [
            {"status_code": "ERROR", "status": "Temporary processing failure"},
            {"status_code": "IN_PROGRESS", "status": "Media is still being processed"},
            {"status_code": "FINISHED", "status": "Media is ready"},
        ]

        result = self.platform.upload_post(MediaPost(media_paths=[str(self.reel)], caption="caption"))

        self.assertTrue(result)
        self.assertEqual(self.published, ["container-1"])
        self.assertEqual(self.platform.last_publish_receipt["external_id"], "media-1")  # type: ignore[index]

    def test_user_given_meta_expires_the_reel_container_when_publishing_then_nothing_is_published_and_the_status_is_reported(self) -> None:
        """User Given Meta reports the reel container EXPIRED When the reel is published Then nothing is published and the error names Meta's last status."""
        self.container_statuses[:] = [{"status_code": "EXPIRED", "status": "Expired: the container is no longer available"}]

        with self.assertRaisesRegex(
            RuntimeError,
            r"container-1 .*status_code=EXPIRED status=Expired: the container is no longer available",
        ):
            self.platform.upload_post(MediaPost(media_paths=[str(self.reel)], caption="caption"))
        self.assertEqual(self.published, [])


def _write_fresh_threads_credentials(directory: str) -> None:
    Path(directory, "threads.env").write_text(
        f"THREADS_ACCESS_TOKEN=test-access-token\nTHREADS_ACCESS_TOKEN_EXPIRES_AT={int(time.time()) + 45 * 86400}\n",
        encoding="utf-8",
    )


class ThreadsPlatformTests(unittest.TestCase):
    def test_user_given_threads_briefly_missing_a_finished_container_when_publishing_then_the_post_still_goes_public(self) -> None:
        """User Given Threads reports a FINISHED container as missing on the first publish call When publishing Then the post is retried and verified public."""
        publish_calls: list[int] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _write_json(self, body: dict[str, object], status: int = 200) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path.endswith("/me"):
                    self._write_json({"id": "threads-user-1", "username": "kirby"})
                elif parsed.path.endswith("/container-1"):
                    self._write_json({"id": "container-1", "status": "FINISHED"})
                elif parsed.path.endswith("/post-1"):
                    self._write_json({"id": "post-1", "permalink": "https://www.threads.net/@kirby/post/late"})
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                parsed = urlsplit(self.path)
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if parsed.path.endswith("/threads"):
                    self._write_json({"id": "container-1"})
                elif parsed.path.endswith("/threads_publish"):
                    publish_calls.append(1)
                    if len(publish_calls) == 1:
                        self._write_json(
                            {
                                "error": {
                                    "message": "The requested resource does not exist",
                                    "code": 24,
                                    "error_subcode": 4279009,
                                    "is_transient": False,
                                }
                            },
                            status=400,
                        )
                    else:
                        self._write_json({"id": "post-1"})
                else:
                    self.send_error(404)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_address[1]}"

            class LocalThreadsPlatform(ThreadsPlatform):
                GRAPH_API_BASE = base_url
                CONTAINER_POLL_SECONDS = 0
                PUBLISH_RETRY_SECONDS = 0

            with tempfile.TemporaryDirectory() as directory:
                _write_fresh_threads_credentials(directory)
                platform = LocalThreadsPlatform(directory)
                result = platform.upload_post(MediaPost(media_paths=[], caption="late container"))

            self.assertTrue(result)
            receipt = platform.last_publish_receipt or {}
            self.assertEqual(receipt["visibility"], "public")
            self.assertTrue(receipt["verified"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_user_given_safe_poc_when_threads_container_is_ready_then_post_is_staged_without_publication(self) -> None:
        """User Given safe_poc mode and a ready Threads container When uploading media Then the result stays staged and no public post is created."""

        class ContainerOnlyThreadsPlatform(ThreadsPlatform):
            def __init__(self) -> None:
                self.user_id = "threads-user-1"
                self.access_token = "test-access-token"
                self.last_container_status = {"status": "FINISHED"}
                self.last_publish_receipt = None

            def _require_media_url(self, _local_path: str) -> str:
                return "https://cdn.example/clip.mp4"

            def _create_media_container(
                self,
                *,
                media_type: str,
                media_field: str,
                media_url: str,
                caption: str,
            ) -> str:
                del media_type, media_field, media_url, caption
                return "container-1"

            def _wait_container_ready(self, _container_id: str) -> bool:
                return True

            def _publish_container(self, _container_id: str) -> str:
                raise AssertionError("safe_poc must not publish the Threads container")

        with tempfile.TemporaryDirectory() as directory:
            video_path = str(Path(directory) / "clip.mp4")
            Path(video_path).write_bytes(b"video fixture")
            platform = ContainerOnlyThreadsPlatform()
            result = platform.upload_post(
                MediaPost(
                    media_paths=[video_path],
                    caption="safe POC",
                    additional_params={"threads_publish_mode": "container_only"},
                )
            )

        self.assertTrue(result)
        receipt = platform.last_publish_receipt or {}
        self.assertEqual(receipt["status"], "container_ready")
        self.assertEqual(receipt["visibility"], "container_only")
        self.assertTrue(receipt["verified"])

    def test_user_given_threads_upload_without_verified_receipt_when_dispatching_then_result_is_not_accepted(self) -> None:
        """User Given a Threads provider without a verified post receipt When dispatching Then the upload is rejected as unverified."""

        class UnverifiedThreadsProvider:
            last_publish_receipt = {"status": "uploading", "verified": False}

            def authenticate(self) -> None:
                return

            def upload_post(self, _post: MediaPost) -> bool:
                return True

        manager = SocialMediaManager()
        manager.register_platform("threads", UnverifiedThreadsProvider())

        with self.assertRaisesRegex(RuntimeError, "verified external artifact"):
            manager.upload_to_platform("threads", MediaPost(media_paths=["clip.mp4"], caption="caption"))

    def test_user_given_threads_token_and_video_when_publishing_then_meta_publishes_and_returns_a_verified_permalink(self) -> None:
        """User Given a Threads token and public video URL When publishing Then the completed post is verified by permalink."""
        requests_seen: list[dict[str, object]] = []

        class Handler(BaseHTTPRequestHandler):
            get_responses = {
                "me": {"id": "threads-user-1", "username": "kirby"},
                "container-1": {"id": "container-1", "status": "FINISHED"},
                "post-1": {
                    "id": "post-1",
                    "permalink": "https://www.threads.net/@kirby/post/abc123",
                },
            }
            post_responses = {
                "threads": {"id": "container-1"},
                "threads_publish": {"id": "post-1"},
            }

            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _write_json(self, body: dict[str, str]) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                requests_seen.append(
                    {
                        "method": "GET",
                        "path": parsed.path,
                        "query": parse_qs(parsed.query),
                        "authorization": self.headers.get("Authorization", ""),
                    }
                )
                response = self.get_responses.get(parsed.path.rsplit("/", 1)[-1])
                if response is None:
                    self.send_error(404)
                    return
                self._write_json(response)

            def do_POST(self) -> None:
                parsed = urlsplit(self.path)
                body_length = int(self.headers.get("Content-Length", "0"))
                fields = parse_qs(self.rfile.read(body_length).decode("utf-8"))
                requests_seen.append(
                    {
                        "method": "POST",
                        "path": parsed.path,
                        "form": fields,
                        "authorization": self.headers.get("Authorization", ""),
                    }
                )
                response = self.post_responses.get(parsed.path.rsplit("/", 1)[-1])
                if response is None:
                    self.send_error(404)
                    return
                self._write_json(response)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_address[1]}"

            class LocalThreadsPlatform(ThreadsPlatform):
                GRAPH_API_BASE = base_url

            with tempfile.TemporaryDirectory() as directory:
                video_path = str(Path(directory) / "clip.mp4")
                Path(video_path).write_bytes(b"video fixture")
                _write_fresh_threads_credentials(directory)
                with Path(directory, "threads.env").open("a", encoding="utf-8") as credentials:
                    credentials.write(f"THREADS_MEDIA_BASE_URL={base_url}/media\n")
                platform = LocalThreadsPlatform(directory)
                platform.cloudinary = _NoCloudinaryUpload()
                result = platform.upload_post(
                    MediaPost(
                        media_paths=[video_path],
                        caption="A small adventure",
                        hashtags="#kirby",
                    )
                )

            self.assertTrue(result)
            receipt = platform.last_publish_receipt or {}
            self.assertEqual(receipt["visibility"], "public")
            self.assertTrue(receipt["verified"])
            self.assertEqual(
                receipt["details"]["permalink"],
                "https://www.threads.net/@kirby/post/abc123",
            )
            create_request = next(request for request in requests_seen if request["path"].endswith("/threads"))
            self.assertEqual(create_request["form"]["video_url"], [f"{base_url}/media/clip.mp4"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


class SocialServiceToolsYouTubeTests(unittest.TestCase):

    def test_publish_social_explicit_params_override_derived_platform_defaults(self) -> None:
        tools = SocialServiceTools(Path.cwd())
        captured_posts: dict[str, object] = {}

        class FakePublishing:
            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                del platform_name, platform_config

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                platform_name = (platforms or ["youtube"])[0]
                captured_posts[platform_name] = post
                return {platform_name: True}

        tools._publishing = FakePublishing()  # type: ignore[assignment]
        tools.publish_social(
            {
                "media_paths": ["clip.mp4"],
                "caption": "caption",
                "platforms": ["youtube"],
                "platform_configs": {"youtube": {"config_folder_path": "configs/yt"}},
                "additional_params": {
                    "youtube_title": "Explicit reviewed title",
                    "youtube_contains_synthetic_media": False,
                },
                "platform_bundle": {
                    "youtube": {
                        "metadata_source": "derived",
                        "content_strategy": {"synthetic_media_disclosed": True},
                        "additional_params": {
                            "youtube_title": "Derived fallback title",
                            "youtube_contains_synthetic_media": True,
                        },
                        "validation": {
                            "is_publish_ready": True,
                            "is_platform_publish_ready": True,
                        },
                    }
                },
            }
        )

        yt_post = captured_posts["youtube"]
        self.assertEqual(
            yt_post.additional_params.get("youtube_title"),  # type: ignore[union-attr]
            "Explicit reviewed title",
        )
        self.assertTrue(
            yt_post.additional_params.get("youtube_contains_synthetic_media")  # type: ignore[union-attr]
        )

    def test_user_given_safe_poc_mode_when_dispatching_threads_then_container_only_is_forced(self) -> None:
        """User Given safe_poc mode When dispatching to Threads Then container-only mode is forced alongside existing platform safeguards."""
        tools = SocialServiceTools(Path.cwd())
        captured_posts: dict[str, object] = {}

        class FakePublishing:
            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                del platform_name, platform_config

            def process_media(self, media_paths: list[str], output_dir: str) -> list[str]:
                return media_paths

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                platform_name = (platforms or ["youtube"])[0]
                captured_posts[platform_name] = post
                return {platform_name: True}

        tools._publishing = FakePublishing()  # type: ignore[assignment]
        result = tools.publish_social(
            {
                "media_paths": ["clip.mp4"],
                "caption": "safe POC",
                "platforms": ["youtube", "facebook", "instagram_graph", "threads"],
                "platform_configs": {
                    "youtube": {"config_folder_path": "configs/yt"},
                    "facebook": {"config_folder_path": "configs/fb"},
                    "instagram_graph": {"config_folder_path": "configs/ig"},
                    "threads": {"config_folder_path": "configs/threads"},
                },
                "publish_mode": "safe_poc",
                "platform_bundle": {
                    "youtube": {"additional_params": {"youtube_privacy_status": "public"}},
                    "facebook": {"additional_params": {"facebook_video_state": "PUBLISHED"}},
                },
            }
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(captured_posts["youtube"].additional_params["youtube_privacy_status"], "private")  # type: ignore[union-attr]
        self.assertEqual(captured_posts["facebook"].additional_params["facebook_video_state"], "DRAFT")  # type: ignore[union-attr]
        self.assertTrue(captured_posts["facebook"].additional_params["facebook_use_reels"])  # type: ignore[union-attr]
        self.assertEqual(captured_posts["instagram_graph"].additional_params["instagram_publish_mode"], "container_only")  # type: ignore[union-attr]
        self.assertEqual(captured_posts["threads"].additional_params["threads_publish_mode"], "container_only")  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
