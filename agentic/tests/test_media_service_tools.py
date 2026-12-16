from __future__ import annotations

import os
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
from unittest.mock import Mock, patch

from PIL import Image

from agentic.tools.comfyui.client import AgenticComfyCommunicator
from agentic.tools.social_native import (
    InstagramGraphPlatform,
    MediaPost,
    SocialMediaManager,
    ThreadsPlatform,
    YouTubePlatform,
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

    def test_user_given_a_jpeg_with_jpeg_suffix_when_preparing_publication_media_then_original_bytes_are_reused(self) -> None:
        """User Given a JPEG image When publication media is prepared Then its existing encoding and source file are reused without recompression."""
        with tempfile.TemporaryDirectory(prefix="mediaoverload-jpeg-delivery-") as temp_dir:
            root = Path(temp_dir)
            source = root / "cover.jpeg"
            Image.new("RGB", (24, 16), (30, 100, 180)).save(
                source,
                format="JPEG",
                quality=92,
            )
            source_bytes = source.read_bytes()

            result = SocialServiceTools(root / "runtime").process_media(
                {
                    "media_paths": [str(source)],
                    "output_dir": str(root / "publish_ready"),
                    "platforms": ["instagram_graph"],
                }
            )

            self.assertEqual(result["media_paths"], [str(source)])
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual(
                result["delivery_variants"]["instagram_graph"]["media_paths"],
                [str(source)],
            )


class AgenticComfyCommunicatorTests(unittest.TestCase):

    def test_wait_for_completion_recovers_when_terminal_websocket_event_is_lost(self) -> None:
        communicator = AgenticComfyCommunicator(host="127.0.0.1", port=8188, timeout=1)

        class FakeSocket:
            connected = True
            sock = None

            def settimeout(self, value: float) -> None:
                del value

            def recv(self):
                raise socket.timeout()

        communicator.ws = FakeSocket()  # type: ignore[assignment]
        with patch.object(
            communicator,
            "get_history",
            return_value={"prompt-history-success": {"status": {"completed": True, "status_str": "success"}}},
        ):
            communicator.wait_for_completion("prompt-history-success")

    def test_save_results_uses_preview_when_comfy_history_has_no_persistent_media(self) -> None:
        """User Given ComfyUI history contains only a temporary preview When results are saved Then the preview is downloaded into the run directory."""
        preview = {
            "filename": "ComfyUI_temp_preview_00001_.png",
            "subfolder": "",
            "type": "temp",
        }
        preview_bytes = b"preview-bytes"

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/history/prompt-1":
                    body = json.dumps(
                        {"prompt-1": {"outputs": {"preview": {"images": [preview]}}}}
                    ).encode()
                    content_type = "application/json"
                elif self.path.startswith("/view?"):
                    body = preview_bytes
                    content_type = "image/png"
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

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            communicator = AgenticComfyCommunicator(
                host="127.0.0.1", port=server.server_port
            )
            with tempfile.TemporaryDirectory() as temp_dir:
                output_dir = Path(temp_dir) / "outputs"
                success, saved_files = communicator.save_results(
                    "prompt-1", str(output_dir), "render"
                )
                saved_media = Path(saved_files[0]) if saved_files else None
                self.assertTrue(success)
                self.assertEqual(len(saved_files), 1)
                self.assertIsNotNone(saved_media)
                self.assertEqual(saved_media.read_bytes(), preview_bytes)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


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

    def test_publish_social_uses_platform_bundle_payloads(self) -> None:
        tools = SocialServiceTools(Path.cwd())

        class FakePublishing:
            def __init__(self) -> None:
                self.registered: list[tuple[str, dict[str, object]]] = []
                self.published: list[tuple[object, list[str] | None]] = []

            def process_media(self, media_paths: list[str], output_dir: str) -> list[str]:
                return media_paths

            def register_platform(self, platform_name: str, platform_config: dict[str, object]) -> None:
                self.registered.append((platform_name, platform_config))

            def publish(self, post: object, platforms: list[str] | None = None) -> dict[str, bool]:
                self.published.append((post, platforms))
                platform_name = (platforms or ["instagram_graph"])[0]
                return {platform_name: True}

        fake = FakePublishing()
        tools._publishing = fake  # type: ignore[assignment]

        result = tools.publish_social(
            {
                "media_paths": ["shared-a.jpg", "shared-b.jpg"],
                "caption": "generic",
                "hashtags": "#generic",
                "platforms": ["instagram_graph", "facebook"],
                "platform_configs": {
                    "instagram_graph": {"config_folder_path": "configs/ig"},
                    "facebook": {"config_folder_path": "configs/fb"},
                },
                "platform_bundle": {
                    "instagram_graph": {
                        "caption": "ig caption",
                        "hashtags": "#ig",
                        "media_paths": ["shared-a.jpg", "shared-b.jpg"],
                    },
                    "facebook": {
                        "caption": "fb caption",
                        "hashtags": "#fb",
                        "media_paths": ["shared-a.jpg", "shared-b.jpg"],
                    },
                },
                "delivery_variants": {
                    "instagram_graph": {
                        "media_paths": ["ig-a.9x16.mp4", "ig-b.9x16.mp4"],
                        "delivery": [{"aspect_ratio": "9:16", "transform": "pad_to_9:16"}],
                    },
                    "facebook": {
                        "media_paths": ["fb-a.9x16.mp4", "fb-b.9x16.mp4"],
                        "delivery": [{"aspect_ratio": "9:16", "transform": "pad_to_9:16"}],
                    },
                },
            }
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["results"], {"instagram_graph": True, "facebook": True})
        self.assertEqual(len(fake.published), 2)
        ig_post = fake.published[0][0]
        fb_post = fake.published[1][0]
        self.assertEqual(ig_post.caption, "ig caption")
        self.assertEqual(ig_post.hashtags, "#ig")
        self.assertEqual(ig_post.media_paths, ["ig-a.9x16.mp4", "ig-b.9x16.mp4"])
        self.assertEqual(fb_post.caption, "fb caption")
        self.assertEqual(fb_post.hashtags, "#fb")
        self.assertEqual(fb_post.media_paths, ["fb-a.9x16.mp4", "fb-b.9x16.mp4"])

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
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(manifest["publication_state"], "staged")
        self.assertFalse(manifest["publicly_visible"])
        self.assertEqual(manifest["platform_content"]["facebook"]["format"], "reel")
        self.assertEqual(
            manifest["platform_content"]["facebook"]["derived_metadata"]["facebook_use_reels"],
            True,
        )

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


class InstagramGraphPlatformTests(unittest.TestCase):

    @patch.object(InstagramGraphPlatform, "authenticate")
    @patch.object(InstagramGraphPlatform, "load_config")
    def test_publish_video_reconciles_transient_error_before_publishing(
        self, load_config_mock, authenticate_mock
    ) -> None:
        del load_config_mock, authenticate_mock
        platform = InstagramGraphPlatform("configs/social_media/credentials/kirby")
        platform.ig_user_id = "123"
        platform.access_token = "token"
        platform._prepare_reel_canvas = lambda path: path  # type: ignore[method-assign]
        platform.cloudinary = type(
            "CloudinaryStub", (), {"upload": staticmethod(lambda _: "https://cdn.example/video.mp4")}
        )()
        events: list[str] = []

        def response(body: dict[str, str]) -> Mock:
            mocked = Mock()
            mocked.json.return_value = body
            mocked.raise_for_status.return_value = None
            return mocked

        post_responses = [response({"id": "container-3"}), response({"id": "media-3"})]
        get_responses = [
            response({"status_code": "ERROR", "status": "Temporary processing failure"}),
            response({"status_code": "IN_PROGRESS", "status": "Media is still being processed"}),
            response({"status_code": "FINISHED", "status": "Media is ready"}),
        ]

        def post_side_effect(*args, **kwargs):
            del kwargs
            events.append(f"post:{args[0].rsplit('/', 1)[-1]}")
            return post_responses.pop(0)

        def get_side_effect(*args, **kwargs):
            del kwargs
            events.append(f"get:{args[0].rsplit('/', 1)[-1]}")
            return get_responses.pop(0)

        with patch("agentic.tools.social_native.requests.post", side_effect=post_side_effect), patch(
            "agentic.tools.social_native.requests.get", side_effect=get_side_effect
        ), patch("agentic.tools.social_native.time.sleep"):
            result = platform._publish_video_url("sample.mp4", "caption")

        self.assertTrue(result)
        self.assertEqual(
            events,
            ["post:media", "get:container-3", "get:container-3", "get:container-3", "post:media_publish"],
        )
        self.assertEqual(platform.last_publish_receipt["external_id"], "media-3")  # type: ignore[index]

    @patch.object(InstagramGraphPlatform, "authenticate")
    @patch.object(InstagramGraphPlatform, "load_config")
    def test_publish_video_reports_last_container_status(
        self, load_config_mock, authenticate_mock
    ) -> None:
        del load_config_mock, authenticate_mock
        platform = InstagramGraphPlatform("configs/social_media/credentials/kirby")
        platform.ig_user_id = "123"
        platform.access_token = "token"
        platform._prepare_reel_canvas = lambda path: path  # type: ignore[method-assign]
        platform.cloudinary = type(
            "CloudinaryStub", (), {"upload": staticmethod(lambda _: "https://cdn.example/video.mp4")}
        )()

        response = Mock()
        response.json.return_value = {
            "status_code": "EXPIRED",
            "status": "Expired: the container is no longer available",
        }
        response.raise_for_status.return_value = None
        with patch(
            "agentic.tools.social_native.requests.post", return_value=Mock(
                json=Mock(return_value={"id": "container-4"}),
                raise_for_status=Mock(return_value=None),
            )
        ), patch("agentic.tools.social_native.requests.get", return_value=response):
            with self.assertRaisesRegex(
                RuntimeError,
                r"container-4 .*status_code=EXPIRED status=Expired: the container is no longer available",
            ):
                platform._publish_video_url("sample.mp4", "caption")


def _write_fresh_threads_credentials(directory: str) -> None:
    Path(directory, "threads.env").write_text(
        f"THREADS_ACCESS_TOKEN=test-access-token\nTHREADS_ACCESS_TOKEN_EXPIRES_AT={int(time.time()) + 45 * 86400}\n",
        encoding="utf-8",
    )


class ThreadsPlatformTests(unittest.TestCase):
    def test_user_given_text_only_test_post_when_publishing_to_threads_then_public_permalink_is_verified(self) -> None:
        """User Given a text-only test post When publishing through Threads Then the public permalink is verified."""
        requests_seen: list[dict[str, object]] = []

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
                parsed = urlsplit(self.path)
                requests_seen.append({"method": "GET", "path": parsed.path})
                if parsed.path.endswith("/me"):
                    self._write_json({"id": "threads-user-1", "username": "kirby"})
                elif parsed.path.endswith("/container-1"):
                    self._write_json({"id": "container-1", "status": "FINISHED"})
                elif parsed.path.endswith("/post-1"):
                    self._write_json(
                        {
                            "id": "post-1",
                            "permalink": "https://www.threads.net/@kirby/post/test123",
                        }
                    )
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                parsed = urlsplit(self.path)
                body_length = int(self.headers.get("Content-Length", "0"))
                fields = parse_qs(self.rfile.read(body_length).decode("utf-8"))
                requests_seen.append(
                    {"method": "POST", "path": parsed.path, "form": fields}
                )
                if parsed.path.endswith("/threads"):
                    self._write_json({"id": "container-1"})
                elif parsed.path.endswith("/threads_publish"):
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

            with tempfile.TemporaryDirectory() as directory:
                _write_fresh_threads_credentials(directory)
                platform = LocalThreadsPlatform(directory)
                result = platform.upload_post(
                    MediaPost(media_paths=[], caption="Threads API test post")
                )

            self.assertTrue(result)
            receipt = platform.last_publish_receipt or {}
            self.assertEqual(receipt["status"], "published")
            self.assertEqual(receipt["visibility"], "public")
            self.assertTrue(receipt["verified"])
            self.assertEqual(
                receipt["details"]["permalink"],
                "https://www.threads.net/@kirby/post/test123",
            )
            create_request = next(
                request
                for request in requests_seen
                if request["method"] == "POST"
                and str(request["path"]).endswith("/threads")
            )
            self.assertEqual(create_request["form"]["media_type"], ["TEXT"])
            self.assertEqual(create_request["form"]["text"], ["Threads API test post"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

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
                with patch.dict(os.environ, {"THREADS_MEDIA_BASE_URL": f"{base_url}/media"}):
                    platform = LocalThreadsPlatform(directory)

                class NoCloudinaryUpload:
                    def upload(self, _path: str) -> None:
                        return None

                platform.cloudinary = NoCloudinaryUpload()
                result = platform.upload_post(
                    MediaPost(
                        media_paths=[video_path],
                        caption="A small adventure",
                        hashtags="#kirby",
                    )
                )

            self.assertTrue(result)
            self.assertIsNotNone(platform.last_publish_receipt)
            receipt = platform.last_publish_receipt or {}
            self.assertEqual(receipt["external_id"], "post-1")
            self.assertEqual(receipt["status"], "published")
            self.assertEqual(receipt["visibility"], "public")
            self.assertTrue(receipt["verified"])
            self.assertEqual(
                receipt["details"]["permalink"],
                "https://www.threads.net/@kirby/post/abc123",
            )
            self.assertEqual(
                [request["path"].rsplit("/", 1)[-1] for request in requests_seen],
                ["me", "threads", "container-1", "threads_publish", "post-1"],
            )
            create_request = requests_seen[1]
            self.assertEqual(create_request["form"]["media_type"], ["VIDEO"])
            self.assertEqual(create_request["form"]["video_url"], [f"{base_url}/media/clip.mp4"])
            self.assertEqual(create_request["form"]["text"], ["A small adventure\n#kirby"])
            self.assertTrue(
                all(request["authorization"] == "Bearer test-access-token" for request in requests_seen)
            )
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


class SocialServiceToolsYouTubeTests(unittest.TestCase):

    def test_publish_social_platform_bundle_additional_params_merged_with_global(self) -> None:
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

        tools.publish_social(
            {
                "media_paths": ["video.mp4"],
                "caption": "caption",
                "hashtags": "#kirby",
                "platforms": ["youtube"],
                "platform_configs": {"youtube": {"config_folder_path": "configs/yt"}},
                "additional_params": {"youtube_made_for_kids": False},
                "platform_bundle": {
                    "youtube": {
                        "caption": "YT caption",
                        "media_paths": ["video.mp4"],
                        "additional_params": {"youtube_title": "Title Override"},
                    }
                },
            }
        )

        yt_post = captured_posts["youtube"]
        self.assertEqual(yt_post.additional_params.get("youtube_title"), "Title Override")  # type: ignore[union-attr]
        self.assertFalse(yt_post.additional_params.get("youtube_made_for_kids"))  # type: ignore[union-attr]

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


class YouTubePlatformTests(unittest.TestCase):
    @patch.object(YouTubePlatform, "authenticate")
    @patch.object(YouTubePlatform, "load_config")
    def test_build_video_request_derives_metadata_from_caption(self, load_config_mock, authenticate_mock) -> None:
        del load_config_mock, authenticate_mock
        platform = YouTubePlatform("configs/social_media/credentials/kirby")
        platform.default_privacy_status = "private"
        platform.default_category_id = "22"
        platform.default_notify_subscribers = False
        platform.default_made_for_kids = False
        platform.default_contains_synthetic_media = True

        body, notify_subscribers = platform._build_video_request(
            MediaPost(media_paths=["clip.mp4"], caption="Kirby launch\nWith neon rain", hashtags="#kirby #mediaoverload"),
            "clip.mp4",
        )

        self.assertEqual(body["snippet"]["title"], "Kirby launch")
        self.assertIn("With neon rain", body["snippet"]["description"])
        self.assertEqual(body["snippet"]["categoryId"], "22")
        self.assertEqual(body["status"]["privacyStatus"], "private")
        self.assertTrue(body["status"]["containsSyntheticMedia"])
        self.assertEqual(body["snippet"]["tags"], ["kirby", "mediaoverload"])
        self.assertFalse(notify_subscribers)

    @patch.object(YouTubePlatform, "authenticate")
    @patch.object(YouTubePlatform, "load_config")
    def test_upload_post_requires_verified_video_id(self, load_config_mock, authenticate_mock) -> None:
        del load_config_mock, authenticate_mock
        platform = YouTubePlatform("configs/social_media/credentials/kirby")
        platform.default_privacy_status = "private"
        platform.channel_id = "channel-1"

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
            video_path = handle.name
        self.addCleanup(lambda: Path(video_path).unlink(missing_ok=True))

        class FakeRequest:
            def next_chunk(self):
                return None, {
                    "id": "yt-video-1",
                    "snippet": {"channelId": "channel-1"},
                    "status": {"privacyStatus": "private"},
                }

        class FakeVideos:
            def insert(self, **kwargs):
                del kwargs
                return FakeRequest()

            def list(self, **kwargs):
                del kwargs

                class FakeExecute:
                    @staticmethod
                    def execute():
                        return {
                            "items": [
                                {
                                    "id": "yt-video-1",
                                    "snippet": {"channelId": "channel-1"},
                                    "status": {"uploadStatus": "processed", "privacyStatus": "private"},
                                    "processingDetails": {"processingStatus": "succeeded"},
                                }
                            ]
                        }

                return FakeExecute()

        class FakeService:
            def videos(self):
                return FakeVideos()

        platform.service = FakeService()
        platform._build_media_upload = lambda _path: object()  # type: ignore[method-assign]

        result = platform.upload_post(MediaPost(media_paths=[video_path], caption="verify"))

        self.assertTrue(result)
        self.assertEqual(platform.last_publish_receipt["external_id"], "yt-video-1")  # type: ignore[index]
        self.assertTrue(platform.last_publish_receipt["verified"])  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
