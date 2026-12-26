#!/usr/bin/env python3
"""Deploy cloudflare/publish-hub and write what the PC needs into media_overload.env.

Needs `npx wrangler login` once. Safe to run again: the database schema and the secrets stay.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import tempfile
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = REPO_ROOT / "cloudflare" / "publish-hub"
# Worker secret name -> the name the same value has in media_overload.env.
SECRETS = {"RUNNER_KEY": "PUBLISH_HUB_RUNNER_KEY", "OWNER_PASSWORD": "PUBLISH_HUB_OWNER_PASSWORD"}


def set_env_value(path: Path, key: str, value: str) -> None:
    """Replace the key's line, or append it; every other line keeps its bytes, line endings included."""
    data = path.read_bytes() if path.is_file() else b""
    ending = b"\r\n" if b"\r\n" in data else b"\n"
    kept = [line for line in data.splitlines(keepends=True) if line.split(b"=", 1)[0].strip() != key.encode()]
    if kept and not kept[-1].endswith((b"\n", b"\r")):
        kept[-1] += ending
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(b"".join(kept) + f"{key}={value}".encode() + ending)
    os.replace(partial, path)  # this file holds every credential: never leave half of it


def wrangler(*args: str, **kwargs: object) -> None:
    # A token in the environment would override the login, and the project's token cannot deploy.
    env = {key: value for key, value in os.environ.items() if key != "CLOUDFLARE_API_TOKEN"}
    env.update(kwargs.pop("env", {}))
    npx = shutil.which("npx")
    if not npx:
        raise SystemExit("Node.js with npx is required")
    subprocess.run([npx, "wrangler", *args], cwd=WORKER_DIR, env=env, check=True, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / "media_overload.env")
    env_file = parser.parse_args().env_file

    current = dotenv_values(env_file) if env_file.is_file() else {}
    values = {name: current.get(env_name) or secrets.token_urlsafe(24) for name, env_name in SECRETS.items()}
    for name, env_name in SECRETS.items():
        set_env_value(env_file, env_name, values[name])

    wrangler("d1", "execute", "publish-hub", "--remote", "--yes", "--file", "schema.sql")
    wrangler("r2", "bucket", "lifecycle", "set", "publish-hub-media", "--file", "lifecycle.json", "--force")
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "deploy.ndjson"
        wrangler("deploy", env={"WRANGLER_OUTPUT_FILE_PATH": str(report)})
        entries = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines() if line.strip()]
    targets = [target for entry in entries if entry.get("type") == "deploy" for target in entry.get("targets") or []]
    urls = [target.split()[0] for target in targets if target.startswith("https://")]
    if not urls:
        raise SystemExit("deployed, but no https address was reported; is a workers.dev subdomain registered?")
    for name, value in values.items():
        wrangler("secret", "put", name, input=value, text=True)
    set_env_value(env_file, "PUBLISH_HUB_URL", urls[0])

    print(f"\n連接器網址（加到 claude.ai）：{urls[0]}/mcp")
    print(f"連接時要的密碼在 {env_file} 的 PUBLISH_HUB_OWNER_PASSWORD")


if __name__ == "__main__":
    main()
