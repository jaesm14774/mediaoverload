"""Persistent state and fail-closed lineage for explicit serial video runs."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import re
from typing import Any, Iterator, Sequence
import uuid

import pymysql
from pymysql.cursors import DictCursor

from agentic.runtime.serial_character import MAX_COMPANIONS
from agentic.runtime.serial_episode_plan import episode_route, episode_story_text, episode_summary
from agentic.runtime.serial_ledger import (
    EpisodeDelta,
    PriorEpisodeNotAccepted,
    Thread,
    apply_delta,
    is_final_episode,
    parse_episode_delta,
    render_ledger,
    render_recap,
    validate_cast_matches_story,
    validate_episode_delta,
    validate_route_cast,
    validate_episode_seconds,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# A killed or crashed run leaves its episode in 'rendering' or 'planned' with no
# further writes. A live run writes at every render, review and tail step, so an
# episode silent for this long has no owner and automation may resume it.
INTERRUPTED_EPISODE_SILENCE = timedelta(hours=2)
RESUMABLE_EPISODE_STATUSES = ("blocked", "rendering", "planned")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _project_root() -> Path:
    module_root = Path(__file__).resolve().parents[4]
    if os.name == "nt":
        return module_root
    container_root = Path("/app")
    if (container_root / "docker-compose.yml").is_file():
        return container_root.resolve()
    return module_root


PROJECT_ROOT = _project_root()
_JSON_PATH_FIELDS = {"path", "output_dir", "saved_files"}


def _is_absolute_path(value: str) -> bool:
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _database_path(value: str | Path) -> str:
    raw = str(value).strip()
    if not raw:
        return raw
    if os.name != "nt" and PureWindowsPath(raw).is_absolute():
        raise ValueError("Windows absolute paths cannot be stored by a non-Windows runtime.")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / raw.replace("\\", "/")
    resolved = path.resolve(strict=False)
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("Serial database asset paths must be inside the project root.") from exc
    if relative == Path("."):
        raise ValueError("Serial database asset paths must identify a project file or directory.")
    return relative.as_posix()


def _runtime_path(value: str | Path) -> str:
    raw = str(value).strip()
    if not raw:
        return raw
    if _is_absolute_path(raw):
        raise ValueError("Serial database asset paths must be project-relative.")
    relative = Path(raw.replace("\\", "/"))
    if any(part == ".." for part in relative.parts):
        raise ValueError("Serial database asset paths cannot escape the project root.")
    resolved = (PROJECT_ROOT / relative).resolve(strict=False)
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("Serial database asset paths cannot escape the project root.") from exc
    return str(resolved)


def _is_json_path_field(name: str) -> bool:
    return name in _JSON_PATH_FIELDS or name.endswith("_path") or name.endswith("_paths")


def _transform_json_paths(value: Any, *, to_database: bool) -> Any:
    if isinstance(value, dict):
        transformed: dict[Any, Any] = {}
        for key, child in value.items():
            if _is_json_path_field(str(key)):
                transformed[key] = _transform_json_path_value(child, to_database=to_database)
            else:
                transformed[key] = _transform_json_paths(child, to_database=to_database)
        return transformed
    if isinstance(value, list):
        return [_transform_json_paths(child, to_database=to_database) for child in value]
    return value


def _transform_json_path_value(value: Any, *, to_database: bool) -> Any:
    if isinstance(value, (str, Path)):
        if not str(value).strip():
            return str(value)
        return _database_path(value) if to_database else _runtime_path(value)
    if isinstance(value, list):
        return [_transform_json_path_value(child, to_database=to_database) for child in value]
    if isinstance(value, dict):
        return _transform_json_paths(value, to_database=to_database)
    return value


def _database_parameter(value: Any) -> Any:
    if isinstance(value, Path):
        return _database_path(value)
    if not isinstance(value, str):
        return value
    if _is_absolute_path(value):
        return _database_path(value)
    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value
    transformed = _transform_json_paths(payload, to_database=True)
    return _json(transformed) if transformed != payload else value


def _runtime_row(row: dict[str, Any]) -> dict[str, Any]:
    transformed = dict(row)
    for name, value in transformed.items():
        if not isinstance(value, str) or not value:
            continue
        if name == "path" or name.endswith("_path"):
            transformed[name] = _runtime_path(value)
        elif name.endswith("_json"):
            try:
                payload = json.loads(value)
            except json.JSONDecodeError:
                continue
            resolved = _transform_json_paths(payload, to_database=False)
            if resolved != payload:
                transformed[name] = _json(resolved)
    return transformed


def _existing_file(value: str | Path) -> Path:
    raw = str(value).strip()
    if os.name != "nt" and PureWindowsPath(raw).is_absolute():
        raise ValueError("Windows absolute paths cannot be resolved by a non-Windows runtime.")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Serial reference or media is not a file: {path}")
    return path


def continuity_state_text(outline: str) -> str:
    """Keep the human-readable ending state from an approved episode outline."""
    text = str(outline or "").strip()
    if not text:
        return ""
    heading = re.search(
        r"(?im)^(?:#{1,6}\s*)?(?:[一二三四五六七八九十]+[、.．]\s*)?"
        r"(?:本集結尾狀態卡|本集結束後的連續狀態)(?:[^\n]*)$",
        text,
    )
    if heading is None:
        return text
    body_start = heading.end()
    next_section = re.search(
        r"(?m)^(?:#{1,6}\s+|[一二三四五六七八九十]+[、.．])",
        text[body_start:],
    )
    body_end = body_start + next_section.start() if next_section else len(text)
    state = text[body_start:body_end].strip()
    return state or text


def resolve_serial_opening_reference(
    *,
    episode_number: int,
    serial_cast: str,
    reference_manifest: Sequence[dict[str, Any]],
    prior_ending_frame: str = "",
) -> tuple[str, str]:
    """Return (reference_image_path, reference_mode) for a solo serial episode opening keyframe.

    Episode 1 anchors on the series' approved master identity reference image (`identity`).
    Episode 2+ anchors on Episode N-1's actual rendered ending frame (`prior_episode_tail`) when
    present on disk so setting, architecture, lighting, palette, protagonist, and prop state
    continue seamlessly instead of inventing a disconnected room, falling back cleanly to the
    master identity image if the tail file is unavailable. Multi-character episodes (`serial_cast`
    non-empty) use Ref2VA directly and return ("", "").
    """
    if str(serial_cast or "").strip():
        return "", ""
    master_identity_path = next(
        (
            str(item.get("path") or "").strip()
            for item in reference_manifest
            if isinstance(item, dict)
            and str(item.get("role") or "") in {"identity", "subject"}
            and str(item.get("path") or "").strip()
        ),
        "",
    )
    prior_path = str(prior_ending_frame or "").strip()
    if int(episode_number) > 1 and prior_path and Path(prior_path).is_file():
        return prior_path, "prior_episode_tail"
    if master_identity_path:
        return master_identity_path, "identity"
    return "", ""


def _delta_to_json(delta: EpisodeDelta) -> dict[str, Any]:
    return {
        "adds": [[text, main] for text, main in delta.adds],
        "advances": [list(item) for item in delta.advances],
        "pays": [list(item) for item in delta.pays],
        "present": list(delta.present),
        "next_goal": delta.next_goal,
    }


def _delta_from_json(payload: dict[str, Any]) -> EpisodeDelta:
    return EpisodeDelta(
        adds=tuple((str(text), bool(main)) for text, main in payload["adds"]),
        advances=tuple((str(a), str(b)) for a, b in payload["advances"]),
        pays=tuple((str(a), str(b)) for a, b in payload["pays"]),
        next_goal=str(payload["next_goal"]),
        present=tuple(str(name) for name in payload["present"]),
    )


def _story_state_payload(value: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value or "{}"))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _state_matches_episode(
    value: str | dict[str, Any] | None,
    episode_id: str,
    episode_number: int,
    final_video_sha256: str = "",
) -> bool:
    state = _story_state_payload(value)
    try:
        return (
            state.get("version") == 1
            and state.get("source_episode_id") == str(episode_id)
            and int(state.get("episode_number") or 0) == int(episode_number)
            and bool(str(state.get("state_text") or "").strip())
            and (
                not final_video_sha256
                or state.get("final_video_sha256") == str(final_video_sha256)
            )
        )
    except (TypeError, ValueError):
        return False


class _QueryResult:
    def __init__(self, rows: list[dict[str, Any]], rowcount: int) -> None:
        self._rows = rows
        self.rowcount = rowcount

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class _MySQLSession:
    """Small DB-API session that keeps queries parameterized and returns dictionaries."""

    def __init__(self, connection: pymysql.connections.Connection) -> None:
        self._connection = connection

    def execute(self, statement: str, parameters: Sequence[Any] = ()) -> _QueryResult:
        with self._connection.cursor() as cursor:
            normalized_parameters = tuple(_database_parameter(value) for value in parameters)
            cursor.execute(statement.replace("?", "%s"), normalized_parameters)
            rows = [_runtime_row(row) for row in cursor.fetchall()] if cursor.description else []
            return _QueryResult(rows, int(cursor.rowcount))

    def executemany(
        self,
        statement: str,
        parameter_rows: Sequence[Sequence[Any]],
    ) -> _QueryResult:
        if not parameter_rows:
            return _QueryResult([], 0)
        with self._connection.cursor() as cursor:
            cursor.executemany(
                statement.replace("?", "%s"),
                [tuple(_database_parameter(value) for value in parameters) for parameters in parameter_rows],
            )
            rows = [_runtime_row(row) for row in cursor.fetchall()] if cursor.description else []
            return _QueryResult(rows, int(cursor.rowcount))


class SerialVideoStore:
    """MySQL ledger for series, episode versions, renders, reviews, and publications."""

    # The Ref2VA workflow takes four images: the prior episode's ending frame plus the
    # protagonist and any recurring characters on screen in the first beat.
    REFERENCE_BUNDLE_LIMIT = 4
    IDENTITY_REFERENCE_LIMIT = 3
    MAX_COMPANIONS = MAX_COMPANIONS
    DEFAULT_DATABASE = "mediaoverload_serial"
    _SCHEMA = (
        """CREATE TABLE IF NOT EXISTS series (
            series_id VARCHAR(191) PRIMARY KEY,
            character_name VARCHAR(191) NOT NULL,
            lifecycle_status VARCHAR(16) NOT NULL DEFAULT 'active',
            lifecycle_note TEXT NOT NULL DEFAULT (''),
            lifecycle_updated_at VARCHAR(40) NOT NULL DEFAULT (''),
            story_state_json LONGTEXT NOT NULL DEFAULT ('{}'),
            created_at VARCHAR(40) NOT NULL,
            updated_at VARCHAR(40) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS episodes (
            episode_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            episode_number INT NOT NULL,
            version INT NOT NULL,
            is_current TINYINT NOT NULL DEFAULT 1,
            prompt LONGTEXT NOT NULL,
            episode_topic VARCHAR(512) NOT NULL,
            target_duration_seconds INT NOT NULL,
            status VARCHAR(32) NOT NULL,
            previous_episode_id CHAR(32) NULL,
            story_context_json LONGTEXT NOT NULL DEFAULT ('{}'),
            story_json LONGTEXT NOT NULL DEFAULT ('[]'),
            plan_sha256 VARCHAR(64) NOT NULL DEFAULT '',
            final_video_path TEXT NOT NULL DEFAULT (''),
            final_video_sha256 VARCHAR(64) NOT NULL DEFAULT '',
            error TEXT NOT NULL DEFAULT (''),
            created_at VARCHAR(40) NOT NULL,
            updated_at VARCHAR(40) NOT NULL,
            UNIQUE KEY uq_episode_version(series_id, episode_number, version),
            KEY idx_episodes_series_number(series_id, episode_number, is_current),
            CONSTRAINT fk_episode_series FOREIGN KEY(series_id) REFERENCES series(series_id),
            CONSTRAINT fk_episode_previous FOREIGN KEY(previous_episode_id) REFERENCES episodes(episode_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS episode_plans (
            episode_id CHAR(32) PRIMARY KEY,
            plan_sha256 CHAR(64) NOT NULL,
            plan_json LONGTEXT NOT NULL,
            created_at VARCHAR(40) NOT NULL,
            CONSTRAINT fk_plan_episode FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS segments (
            segment_id CHAR(32) PRIMARY KEY,
            episode_id CHAR(32) NOT NULL,
            ordinal INT NOT NULL,
            target_duration_seconds DECIMAL(8,3) NOT NULL,
            story_json LONGTEXT NOT NULL DEFAULT ('{}'),
            status VARCHAR(32) NOT NULL,
            current_render_id CHAR(32) NULL,
            approved_render_id CHAR(32) NULL,
            tail_asset_id CHAR(32) NULL,
            created_at VARCHAR(40) NOT NULL,
            updated_at VARCHAR(40) NOT NULL,
            UNIQUE KEY uq_segment_ordinal(episode_id, ordinal),
            KEY idx_segments_episode_ordinal(episode_id, ordinal),
            CONSTRAINT fk_segment_episode FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS render_attempts (
            render_id CHAR(32) PRIMARY KEY,
            segment_id CHAR(32) NOT NULL,
            attempt_number INT NOT NULL,
            status VARCHAR(32) NOT NULL,
            workflow_name VARCHAR(191) NOT NULL,
            h3_mode VARCHAR(32) NOT NULL,
            conditioning_json LONGTEXT NOT NULL,
            input_sha256 CHAR(64) NOT NULL,
            generated_output_path TEXT NOT NULL DEFAULT (''),
            generated_output_sha256 VARCHAR(64) NOT NULL DEFAULT '',
            output_path TEXT NOT NULL DEFAULT (''),
            output_sha256 VARCHAR(64) NOT NULL DEFAULT '',
            error TEXT NOT NULL DEFAULT (''),
            started_at VARCHAR(40) NOT NULL,
            finished_at VARCHAR(40) NOT NULL DEFAULT (''),
            UNIQUE KEY uq_render_attempt(segment_id, attempt_number),
            KEY idx_render_segment_status(segment_id, status),
            CONSTRAINT fk_render_segment FOREIGN KEY(segment_id) REFERENCES segments(segment_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS reviews (
            review_id CHAR(32) PRIMARY KEY,
            segment_id CHAR(32) NOT NULL,
            render_id CHAR(32) NOT NULL UNIQUE,
            video_sha256 CHAR(64) NOT NULL,
            technical_status VARCHAR(32) NOT NULL,
            technical_json LONGTEXT NOT NULL,
            human_decision VARCHAR(32) NOT NULL DEFAULT 'pending',
            human_json LONGTEXT NOT NULL DEFAULT ('{}'),
            stale TINYINT NOT NULL DEFAULT 0,
            created_at VARCHAR(40) NOT NULL,
            updated_at VARCHAR(40) NOT NULL,
            CONSTRAINT fk_review_segment FOREIGN KEY(segment_id) REFERENCES segments(segment_id),
            CONSTRAINT fk_review_render FOREIGN KEY(render_id) REFERENCES render_attempts(render_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS reference_assets (
            asset_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            episode_id CHAR(32) NULL,
            segment_number INT NOT NULL DEFAULT 0,
            role VARCHAR(32) NOT NULL,
            source_render_id CHAR(32) NULL,
            path TEXT NOT NULL,
            sha256 CHAR(64) NOT NULL,
            status VARCHAR(32) NOT NULL,
            created_at VARCHAR(40) NOT NULL,
            KEY idx_reference_assets_episode_role(episode_id, role, status),
            CONSTRAINT fk_reference_series FOREIGN KEY(series_id) REFERENCES series(series_id),
            CONSTRAINT fk_reference_episode FOREIGN KEY(episode_id) REFERENCES episodes(episode_id),
            CONSTRAINT fk_reference_render FOREIGN KEY(source_render_id) REFERENCES render_attempts(render_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS episode_publications (
            publication_id CHAR(32) PRIMARY KEY,
            episode_id CHAR(32) NOT NULL,
            attempt_number INT NOT NULL,
            platform VARCHAR(64) NOT NULL,
            episode_topic VARCHAR(512) NOT NULL,
            caption LONGTEXT NOT NULL,
            hashtags TEXT NOT NULL,
            media_path TEXT NOT NULL,
            media_sha256 CHAR(64) NOT NULL,
            status VARCHAR(32) NOT NULL,
            review_decision VARCHAR(32) NOT NULL DEFAULT 'pending',
            review_session_id VARCHAR(191) NOT NULL DEFAULT (''),
            receipt_json LONGTEXT NOT NULL DEFAULT ('{}'),
            error TEXT NOT NULL DEFAULT (''),
            started_at VARCHAR(40) NOT NULL,
            finished_at VARCHAR(40) NOT NULL DEFAULT (''),
            UNIQUE KEY uq_publication_attempt(episode_id, platform, attempt_number),
            KEY idx_publication_episode_status(episode_id, status),
            CONSTRAINT fk_publication_episode FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS series_story_plans (
            story_plan_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            version INT NOT NULL,
            status VARCHAR(24) NOT NULL,
            user_idea LONGTEXT NOT NULL,
            inspiration_json LONGTEXT NOT NULL DEFAULT ('{}'),
            story_treatment LONGTEXT NOT NULL,
            story_sha256 CHAR(64) NOT NULL,
            reviewed_treatment LONGTEXT NOT NULL DEFAULT (''),
            reviewed_sha256 VARCHAR(64) NOT NULL DEFAULT ('') ,
            approved_sha256 VARCHAR(64) NOT NULL DEFAULT ('') ,
            prompt_sha256 CHAR(64) NOT NULL DEFAULT ('') ,
            model_id VARCHAR(191) NOT NULL DEFAULT ('') ,
            artifact_path TEXT NOT NULL DEFAULT ('') ,
            review_decision VARCHAR(24) NOT NULL DEFAULT ('pending'),
            reviewer VARCHAR(191) NOT NULL DEFAULT ('') ,
            review_notes TEXT NOT NULL DEFAULT ('') ,
            created_at VARCHAR(40) NOT NULL,
            reviewed_at VARCHAR(40) NOT NULL DEFAULT ('') ,
            updated_at VARCHAR(40) NOT NULL,
            UNIQUE KEY uq_series_story_version(series_id, version),
            KEY idx_series_story_status(series_id, status, version)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS series_character_cards (
            character_card_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            story_plan_id CHAR(32) NOT NULL,
            version INT NOT NULL,
            status VARCHAR(24) NOT NULL,
            character_name VARCHAR(191) NOT NULL DEFAULT ('') ,
            user_preferences LONGTEXT NOT NULL,
            character_card LONGTEXT NOT NULL,
            card_sha256 CHAR(64) NOT NULL,
            reviewed_card LONGTEXT NOT NULL DEFAULT ('') ,
            reviewed_sha256 VARCHAR(64) NOT NULL DEFAULT ('') ,
            approved_sha256 VARCHAR(64) NOT NULL DEFAULT ('') ,
            reference_assets_json LONGTEXT NOT NULL DEFAULT ('[]'),
            prompt_sha256 CHAR(64) NOT NULL DEFAULT ('') ,
            model_id VARCHAR(191) NOT NULL DEFAULT ('') ,
            artifact_path TEXT NOT NULL DEFAULT ('') ,
            review_decision VARCHAR(24) NOT NULL DEFAULT ('pending'),
            reviewer VARCHAR(191) NOT NULL DEFAULT ('') ,
            review_notes TEXT NOT NULL DEFAULT ('') ,
            created_at VARCHAR(40) NOT NULL,
            reviewed_at VARCHAR(40) NOT NULL DEFAULT ('') ,
            updated_at VARCHAR(40) NOT NULL,
            UNIQUE KEY uq_series_character_version(series_id, version),
            KEY idx_series_character_status(series_id, status, version),
            KEY idx_character_story(story_plan_id, status)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS series_episode_outlines (
            outline_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            episode_number INT NOT NULL,
            version INT NOT NULL,
            status VARCHAR(24) NOT NULL,
            episode_topic VARCHAR(512) NOT NULL,
            episode_direction LONGTEXT NOT NULL,
            story_plan_id CHAR(32) NOT NULL,
            story_sha256 CHAR(64) NOT NULL,
            character_card_id CHAR(32) NOT NULL,
            character_sha256 CHAR(64) NOT NULL,
            outline_text LONGTEXT NOT NULL,
            outline_sha256 CHAR(64) NOT NULL,
            reviewed_outline LONGTEXT NOT NULL DEFAULT ('') ,
            reviewed_sha256 VARCHAR(64) NOT NULL DEFAULT ('') ,
            approved_sha256 VARCHAR(64) NOT NULL DEFAULT ('') ,
            prompt_sha256 CHAR(64) NOT NULL DEFAULT ('') ,
            model_id VARCHAR(191) NOT NULL DEFAULT ('') ,
            artifact_path TEXT NOT NULL DEFAULT ('') ,
            review_decision VARCHAR(24) NOT NULL DEFAULT ('pending'),
            reviewer VARCHAR(191) NOT NULL DEFAULT ('') ,
            review_notes TEXT NOT NULL DEFAULT ('') ,
            created_at VARCHAR(40) NOT NULL,
            reviewed_at VARCHAR(40) NOT NULL DEFAULT ('') ,
            updated_at VARCHAR(40) NOT NULL,
            UNIQUE KEY uq_series_episode_outline_version(series_id, episode_number, version),
            KEY idx_series_episode_outline_status(series_id, episode_number, status, version),
            KEY idx_episode_outline_lineage(story_plan_id, character_card_id, status)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS episode_onboarding_lineage (
            episode_id CHAR(32) PRIMARY KEY,
            story_plan_id CHAR(32) NOT NULL,
            story_sha256 CHAR(64) NOT NULL,
            character_card_id CHAR(32) NOT NULL,
            character_sha256 CHAR(64) NOT NULL,
            outline_id CHAR(32) NOT NULL,
            outline_sha256 CHAR(64) NOT NULL,
            reference_assets_json LONGTEXT NOT NULL,
            created_at VARCHAR(40) NOT NULL,
            KEY idx_onboarding_lineage_story(story_plan_id),
            KEY idx_onboarding_lineage_character(character_card_id),
            KEY idx_onboarding_lineage_outline(outline_id),
            CONSTRAINT fk_onboarding_lineage_episode FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS series_episode_ledger (
            episode_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            episode_number INT NOT NULL,
            topic VARCHAR(512) NOT NULL,
            summary LONGTEXT NOT NULL,
            next_goal LONGTEXT NOT NULL,
            delta_json LONGTEXT NOT NULL,
            created_at VARCHAR(40) NOT NULL,
            KEY idx_episode_ledger_series(series_id, episode_number),
            CONSTRAINT fk_episode_ledger_episode FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
        """CREATE TABLE IF NOT EXISTS series_companions (
            companion_id CHAR(32) PRIMARY KEY,
            series_id VARCHAR(191) NOT NULL,
            name VARCHAR(191) NOT NULL,
            appearance LONGTEXT NOT NULL,
            reference_path TEXT NOT NULL,
            reference_sha256 CHAR(64) NOT NULL,
            status VARCHAR(24) NOT NULL,
            created_at VARCHAR(40) NOT NULL,
            KEY idx_series_companions_series(series_id, status)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
    )

    def __init__(
        self,
        database_name: str | None = None,
        *,
        mysql_options: dict[str, Any] | None = None,
    ) -> None:
        self.database_name = str(
            database_name or os.getenv("serial_video_mysql_database") or self.DEFAULT_DATABASE
        ).strip()
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.database_name):
            raise ValueError("Serial video MySQL database names may contain only letters, digits, and underscores.")
        configured = mysql_options or {
            "host": os.getenv("mysql_host", ""),
            "port": os.getenv("mysql_port", "3306"),
            "user": os.getenv("serial_video_mysql_user", ""),
            "password": os.getenv("serial_video_mysql_password", ""),
        }
        if not all(str(configured.get(key) or "").strip() for key in ("host", "user", "password")):
            raise ValueError(
                "Serial video requires mysql_host, serial_video_mysql_user, "
                "serial_video_mysql_password, and serial_video_mysql_database in media_overload.env."
            )
        self.mysql_options = {
            "host": str(configured["host"]),
            "port": int(configured.get("port") or 3306),
            "user": str(configured["user"]),
            "password": str(configured["password"]),
            "database": self.database_name,
            "charset": "utf8mb4",
            "cursorclass": DictCursor,
            "autocommit": False,
            "connect_timeout": 5,
            "read_timeout": 30,
            "write_timeout": 30,
        }
        self._initialize_schema()

    def _connect(self) -> pymysql.connections.Connection:
        return pymysql.connect(**self.mysql_options)

    def _initialize_schema(self) -> None:
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                for statement in self._SCHEMA:
                    cursor.execute(statement)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[_MySQLSession]:
        connection = self._connect()
        try:
            connection.begin()
            yield _MySQLSession(connection)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _identity_paths(paths: Sequence[str | Path]) -> list[str]:
        normalized_paths: list[str] = []
        for value in paths:
            path = _existing_file(value)
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                raise ValueError(f"Character identity reference must be an image: {path}")
            normalized_paths.append(str(path))
        if len(normalized_paths) > SerialVideoStore.IDENTITY_REFERENCE_LIMIT:
            raise ValueError(
                f"A series can use at most {SerialVideoStore.IDENTITY_REFERENCE_LIMIT} fixed character images; "
                "Ref2VA also needs room for the prior episode tail."
            )
        if len(set(normalized_paths)) != len(normalized_paths):
            raise ValueError("A character identity image can only be registered once per series.")
        return sorted(normalized_paths)

    @classmethod
    def _identity_files(cls, paths: Sequence[str | Path]) -> list[dict[str, str]]:
        return [
            {"path": path, "sha256": _sha256(Path(path))}
            for path in cls._identity_paths(paths)
        ]

    def _active_identity_files(
        self, connection: _MySQLSession, series_id: str
    ) -> list[dict[str, str]]:
        rows = connection.execute(
            """SELECT path, sha256 FROM reference_assets
               WHERE series_id = ? AND episode_id IS NULL
                 AND role = 'character_identity' AND status = 'active'""",
            (series_id,),
        ).fetchall()
        return sorted(
            ({"path": row["path"], "sha256": row["sha256"]} for row in rows),
            key=lambda item: item["path"],
        )

    @staticmethod
    def choose_auto_next_mode(
        roll: float,
        *,
        has_continuation_candidates: bool,
        series_selection_weights: dict[str, Any] | None = None,
    ) -> str:
        """Choose new onboarding or continuation using configured relative weights."""
        value = float(roll)
        if not 0 <= value < 1:
            raise ValueError("The automatic series choice roll must be in [0, 1).")
        raw_weights = (
            {"new": 0.5, "continue": 0.5}
            if series_selection_weights is None
            else series_selection_weights
        )
        if not isinstance(raw_weights, dict) or set(raw_weights) != {"new", "continue"}:
            raise ValueError(
                "generation.serial_video.series_selection_weights must define exactly new and continue."
            )
        weights: dict[str, float] = {}
        for mode, raw_weight in raw_weights.items():
            if isinstance(raw_weight, bool):
                raise ValueError("Automatic series selection weights must be finite non-negative numbers.")
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Automatic series selection weights must be finite non-negative numbers."
                ) from exc
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Automatic series selection weights must be finite non-negative numbers.")
            weights[mode] = weight
        total_weight = weights["new"] + weights["continue"]
        if total_weight <= 0:
            raise ValueError("At least one automatic series selection weight must be positive.")
        if not has_continuation_candidates:
            return "new"
        return "new" if value < weights["new"] / total_weight else "continue"

    @staticmethod
    def _story_plan_payload(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        payload = dict(row)
        try:
            payload["inspiration"] = json.loads(payload.pop("inspiration_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            payload["inspiration"] = {}
        payload["approved_treatment"] = (
            str(payload.get("reviewed_treatment") or "")
            if payload.get("approved_sha256")
            else ""
        )
        return payload

    def save_series_story_draft(
        self,
        series_id: str,
        story_treatment: str,
        *,
        user_idea: str = "",
        inspiration: dict[str, Any] | None = None,
        prompt_sha256: str = "",
        model_id: str = "",
        artifact_path: str = "",
        story_plan_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one editable story treatment version before a production series exists."""
        normalized_series_id = str(series_id or "").strip()
        treatment = str(story_treatment or "")
        if not normalized_series_id:
            raise ValueError("A serial story draft requires a series ID.")
        if not treatment.strip():
            raise ValueError("A serial story draft cannot be empty.")
        plan_id = str(story_plan_id or uuid.uuid4().hex).strip()
        if not re.fullmatch(r"[A-Fa-f0-9]{32}", plan_id):
            raise ValueError("A serial story plan ID must contain 32 hexadecimal characters.")
        now = _now()
        story_sha = hashlib.sha256(treatment.encode("utf-8")).hexdigest()
        with self._connection(write=True) as connection:
            version_row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM series_story_plans WHERE series_id = ?",
                (normalized_series_id,),
            ).fetchone()
            version = int(version_row["version"]) + 1 if version_row else 1
            connection.execute(
                "UPDATE series_story_plans SET status = 'superseded', updated_at = ? WHERE series_id = ? AND status = 'pending_review'",
                (now, normalized_series_id),
            )
            connection.execute(
                """INSERT INTO series_story_plans(
                       story_plan_id, series_id, version, status, user_idea,
                       inspiration_json, story_treatment, story_sha256,
                       prompt_sha256, model_id, artifact_path, created_at, updated_at
                   ) VALUES (?, ?, ?, 'pending_review', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    plan_id,
                    normalized_series_id,
                    version,
                    str(user_idea or "").strip(),
                    _json(dict(inspiration or {})),
                    treatment,
                    story_sha,
                    str(prompt_sha256 or "").strip(),
                    str(model_id or "").strip(),
                    str(artifact_path or "").strip(),
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM series_story_plans WHERE story_plan_id = ?", (plan_id,)
            ).fetchone()
        payload = self._story_plan_payload(row)
        if payload is None:
            raise RuntimeError("The serial story draft could not be read after saving.")
        return payload

    def get_series_story_plan(self, story_plan_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM series_story_plans WHERE story_plan_id = ?",
                (str(story_plan_id or "").strip(),),
            ).fetchone()
        payload = self._story_plan_payload(row)
        if payload is None:
            raise ValueError("Serial story plan does not exist.")
        return payload

    def get_latest_approved_series_story(self, series_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT * FROM series_story_plans
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (str(series_id or "").strip(),),
            ).fetchone()
        return self._story_plan_payload(row)

    def list_recent_refusal_notes(self, *, limit: int = 6) -> list[str]:
        """What the creator wrote when turning down recent serial work, newest first."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT review_notes AS notes, '' AS details, reviewed_at AS decided_at
                     FROM series_story_plans WHERE review_decision = 'rejected' AND review_notes <> ''
                   UNION ALL
                   SELECT review_notes, '', reviewed_at
                     FROM series_episode_outlines WHERE review_decision = 'rejected' AND review_notes <> ''
                   UNION ALL
                   SELECT '', human_json, updated_at
                     FROM reviews WHERE human_decision IN ('rejected', 'regeneration_requested')
                   UNION ALL
                   SELECT '', receipt_json, started_at
                     FROM episode_publications WHERE review_decision = 'rejected'
                   ORDER BY decided_at DESC"""
            ).fetchall()
        notes = (str(row["notes"] or "").strip() or _review_notes(row["details"]) for row in rows)
        return list(dict.fromkeys(note for note in notes if note))[: int(limit)]

    def get_refused_episode_outline(self, series_id: str, episode_number: int) -> dict[str, str]:
        """The latest outline of this episode when the creator turned it down, with the reason."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT review_decision, outline_text, review_notes FROM series_episode_outlines
                   WHERE series_id = ? AND episode_number = ? ORDER BY version DESC LIMIT 1""",
                (str(series_id), int(episode_number)),
            ).fetchone()
        if row is None or row["review_decision"] != "rejected":
            return {"outline": "", "notes": ""}
        return {"outline": str(row["outline_text"]), "notes": str(row["review_notes"] or "")}

    def list_recent_series_themes(
        self,
        *,
        limit: int = 8,
        exclude_series_id: str = "",
    ) -> list[str]:
        """Return concise theme summaries of recent series so new story drafts avoid repetition."""
        target = max(0, int(limit))
        if target == 0:
            return []
        excluded = str(exclude_series_id or "").strip()
        fetch_limit = max(target * 5, 20)
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT series_id, story_treatment, reviewed_treatment, inspiration_json
                   FROM series_story_plans
                   ORDER BY created_at DESC, version DESC
                   LIMIT ?""",
                (fetch_limit,),
            ).fetchall()
        summaries: list[str] = []
        seen_series: set[str] = set()
        for row in rows:
            sid = str(row.get("series_id") or "").strip()
            if not sid or sid == excluded or sid in seen_series:
                continue
            seen_series.add(sid)
            text = str(row.get("reviewed_treatment") or row.get("story_treatment") or "")
            premise = ""
            for raw_line in text.splitlines():
                line = raw_line.strip().lstrip("#*-• ").strip()
                line = line.replace("**", "").strip()
                if not line:
                    continue
                if re.match(r"^[一二三四五六七八九十\d]+[、.．]\s*片名", line):
                    continue
                premise = line[:80]
                break
            try:
                inspiration = json.loads(str(row.get("inspiration_json") or "{}"))
            except (TypeError, json.JSONDecodeError):
                inspiration = {}
            material = inspiration.get("material") if isinstance(inspiration, dict) else None
            parts = [premise] if premise else []
            if isinstance(material, dict):
                for key in ("place", "thing"):
                    val = " ".join(str(material.get(key) or "").split())[:40]
                    if val and val not in premise:
                        parts.append(val)
            summary = "｜".join(part for part in parts if part)
            if summary:
                summaries.append(summary)
                if len(summaries) >= target:
                    break
        return summaries

    def record_series_story_decision(
        self,
        story_plan_id: str,
        decision: str,
        *,
        reviewed_treatment: str = "",
        reviewer: str = "operator",
        notes: str = "",
    ) -> dict[str, Any]:
        normalized_decision = str(decision or "").strip().lower()
        if normalized_decision not in {"accepted", "rejected"}:
            raise ValueError("A serial story decision must be accepted or rejected.")
        reviewed_text = str(reviewed_treatment or "")
        if normalized_decision == "accepted" and not reviewed_text.strip():
            raise ValueError("Approving a serial story requires the exact reviewed story text.")
        reviewed_sha = (
            hashlib.sha256(reviewed_text.encode("utf-8")).hexdigest()
            if reviewed_text
            else ""
        )
        now = _now()
        plan_id = str(story_plan_id or "").strip()
        with self._connection(write=True) as connection:
            plan = connection.execute(
                "SELECT * FROM series_story_plans WHERE story_plan_id = ?",
                (plan_id,),
            ).fetchone()
            if plan is None:
                raise ValueError("Serial story plan does not exist.")
            if plan["status"] != "pending_review":
                raise ValueError("Only a pending serial story draft can receive a human decision.")
            status = "approved" if normalized_decision == "accepted" else "rejected"
            if status == "approved":
                connection.execute(
                    """UPDATE series_story_plans SET status = 'superseded', updated_at = ?
                       WHERE series_id = ? AND status = 'approved'""",
                    (now, plan["series_id"]),
                )
                connection.execute(
                    """UPDATE series_character_cards SET status = 'superseded', updated_at = ?
                       WHERE series_id = ? AND status IN ('approved', 'pending_review')""",
                    (now, plan["series_id"]),
                )
                connection.execute(
                    """UPDATE series_episode_outlines SET status = 'superseded', updated_at = ?
                       WHERE series_id = ? AND status IN ('approved', 'pending_review')""",
                    (now, plan["series_id"]),
                )
                connection.execute(
                    """UPDATE reference_assets SET status = 'stale'
                       WHERE series_id = ? AND role = 'character_identity' AND status = 'active'""",
                    (plan["series_id"],),
                )
                connection.execute(
                    "UPDATE series_companions SET status = 'stale' WHERE series_id = ? AND status = 'active'",
                    (plan["series_id"],),
                )
                self._stale_series_episode_trees(connection, str(plan["series_id"]))
            connection.execute(
                """UPDATE series_story_plans SET status = ?, review_decision = ?,
                       reviewed_treatment = ?, reviewed_sha256 = ?, approved_sha256 = ?,
                       reviewer = ?, review_notes = ?, reviewed_at = ?, updated_at = ?
                   WHERE story_plan_id = ? AND status = 'pending_review'""",
                (
                    status,
                    normalized_decision,
                    reviewed_text,
                    reviewed_sha,
                    reviewed_sha if status == "approved" else "",
                    str(reviewer or "operator").strip(),
                    str(notes or "").strip(),
                    now,
                    now,
                    plan_id,
                ),
            )
            row = connection.execute(
                "SELECT * FROM series_story_plans WHERE story_plan_id = ?", (plan_id,)
            ).fetchone()
        payload = self._story_plan_payload(row)
        if payload is None:
            raise RuntimeError("The serial story decision could not be read after saving.")
        return payload

    @staticmethod
    def _character_card_payload(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        payload = dict(row)
        try:
            payload["reference_assets"] = json.loads(
                payload.pop("reference_assets_json") or "[]"
            )
        except (TypeError, json.JSONDecodeError):
            payload["reference_assets"] = []
        payload["approved_card"] = (
            str(payload.get("reviewed_card") or "")
            if payload.get("approved_sha256")
            else ""
        )
        return payload

    def save_series_character_card_draft(
        self,
        series_id: str,
        story_plan_id: str,
        character_card: str,
        *,
        user_preferences: str = "",
        prompt_sha256: str = "",
        model_id: str = "",
        artifact_path: str = "",
        character_card_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a character proposal derived from the latest approved story."""
        normalized_series_id = str(series_id or "").strip()
        normalized_story_id = str(story_plan_id or "").strip()
        card_text = str(character_card or "")
        if not normalized_series_id or not normalized_story_id:
            raise ValueError("A character card requires a series ID and approved story plan ID.")
        if not card_text.strip():
            raise ValueError("A character card draft cannot be empty.")
        card_id = str(character_card_id or uuid.uuid4().hex).strip()
        if not re.fullmatch(r"[A-Fa-f0-9]{32}", card_id):
            raise ValueError("A character card ID must contain 32 hexadecimal characters.")
        now = _now()
        card_sha = hashlib.sha256(card_text.encode("utf-8")).hexdigest()
        with self._connection(write=True) as connection:
            story = connection.execute(
                """SELECT * FROM series_story_plans
                   WHERE series_id = ? AND story_plan_id = ? AND status = 'approved'""",
                (normalized_series_id, normalized_story_id),
            ).fetchone()
            if story is None:
                raise ValueError("Character design requires the matching approved series story.")
            latest_story = connection.execute(
                """SELECT story_plan_id FROM series_story_plans
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (normalized_series_id,),
            ).fetchone()
            if latest_story is None or latest_story["story_plan_id"] != normalized_story_id:
                raise ValueError("Character design must use the latest approved series story.")
            version_row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM series_character_cards WHERE series_id = ?",
                (normalized_series_id,),
            ).fetchone()
            version = int(version_row["version"]) + 1 if version_row else 1
            connection.execute(
                """UPDATE series_character_cards SET status = 'superseded', updated_at = ?
                   WHERE series_id = ? AND status = 'pending_review'""",
                (now, normalized_series_id),
            )
            connection.execute(
                """INSERT INTO series_character_cards(
                       character_card_id, series_id, story_plan_id, version, status,
                       user_preferences, character_card, card_sha256, prompt_sha256,
                       model_id, artifact_path, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, 'pending_review', ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    card_id,
                    normalized_series_id,
                    normalized_story_id,
                    version,
                    str(user_preferences or "").strip(),
                    card_text,
                    card_sha,
                    str(prompt_sha256 or "").strip(),
                    str(model_id or "").strip(),
                    str(artifact_path or "").strip(),
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM series_character_cards WHERE character_card_id = ?", (card_id,)
            ).fetchone()
        payload = self._character_card_payload(row)
        if payload is None:
            raise RuntimeError("The serial character card draft could not be read after saving.")
        return payload

    def get_series_character_card(self, character_card_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM series_character_cards WHERE character_card_id = ?",
                (str(character_card_id or "").strip(),),
            ).fetchone()
        payload = self._character_card_payload(row)
        if payload is None:
            raise ValueError("Serial character card does not exist.")
        return payload

    def get_latest_approved_character_card(self, series_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT * FROM series_character_cards
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (str(series_id or "").strip(),),
            ).fetchone()
        return self._character_card_payload(row)

    def _series_onboarding(
        self,
        connection: _MySQLSession,
        series_id: str,
    ) -> dict[str, Any]:
        normalized_series_id = str(series_id or "").strip()
        story_row = connection.execute(
            """SELECT * FROM series_story_plans
               WHERE series_id = ? AND status = 'approved'
               ORDER BY version DESC LIMIT 1""",
            (normalized_series_id,),
        ).fetchone()
        character_row = connection.execute(
            """SELECT * FROM series_character_cards
               WHERE series_id = ? AND status = 'approved'
               ORDER BY version DESC LIMIT 1""",
            (normalized_series_id,),
        ).fetchone()
        story = self._story_plan_payload(story_row)
        character = self._character_card_payload(character_row)
        if character and (not story or character.get("story_plan_id") != story.get("story_plan_id")):
            character = None
        return {
            "story": story,
            "character": character,
            "is_complete": bool(story and character),
        }

    def get_series_onboarding(self, series_id: str) -> dict[str, Any]:
        """Return the current approved story and a character card pinned to that story."""
        with self._connection() as connection:
            return self._series_onboarding(connection, series_id)

    def production_series_exists(self, series_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT series_id FROM series WHERE series_id = ?",
                (str(series_id or "").strip(),),
            ).fetchone()
        return row is not None

    def get_production_series_character_name(self, series_id: str) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT character_name FROM series WHERE series_id = ?",
                (str(series_id or "").strip(),),
            ).fetchone()
        return str(row["character_name"]) if row else None

    def get_episode_onboarding_lineage(self, episode_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM episode_onboarding_lineage WHERE episode_id = ?",
                (str(episode_id or "").strip(),),
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        try:
            payload["reference_assets"] = json.loads(payload.pop("reference_assets_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            payload["reference_assets"] = []
        return payload

    def _prepare_character_card_decision(
        self,
        decision: str,
        character_name: str,
        reviewed_card: str,
        reference_paths: Sequence[str | Path],
    ) -> tuple[str, str, str, list[dict[str, str]], str, str]:
        normalized = str(decision or "").strip().lower()
        if normalized not in {"accepted", "rejected"}:
            raise ValueError("A character card decision must be accepted or rejected.")
        name = str(character_name or "").strip()
        reviewed_text = str(reviewed_card or "")
        assets: list[dict[str, str]] = []
        reviewed_sha = ""
        status = "rejected"
        if normalized == "accepted":
            if not name:
                raise ValueError("Approving a character card requires the final character name.")
            if not reviewed_text.strip():
                raise ValueError("Approving a character card requires the exact reviewed card text.")
            if len(reference_paths) > 3:
                raise ValueError("A character card can lock at most three identity reference images.")
            assets = self._identity_files(reference_paths)
            reviewed_sha = hashlib.sha256(reviewed_text.encode("utf-8")).hexdigest()
            status = "approved"
        return normalized, name, reviewed_text, assets, reviewed_sha, status

    def record_series_character_card_decision(
        self,
        character_card_id: str,
        decision: str,
        *,
        character_name: str = "",
        reviewed_card: str = "",
        reference_paths: Sequence[str | Path] = (),
        reviewer: str = "operator",
        notes: str = "",
    ) -> dict[str, Any]:
        (
            normalized_decision,
            name,
            reviewed_text,
            assets,
            reviewed_sha,
            status,
        ) = self._prepare_character_card_decision(
            decision,
            character_name,
            reviewed_card,
            reference_paths,
        )
        now = _now()
        card_id = str(character_card_id or "").strip()
        with self._connection(write=True) as connection:
            card = connection.execute(
                "SELECT * FROM series_character_cards WHERE character_card_id = ?",
                (card_id,),
            ).fetchone()
            if card is None:
                raise ValueError("Serial character card does not exist.")
            if card["status"] != "pending_review":
                raise ValueError("Only a pending character card can receive a human decision.")
            latest_story = connection.execute(
                """SELECT story_plan_id FROM series_story_plans
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (card["series_id"],),
            ).fetchone()
            if latest_story is None or latest_story["story_plan_id"] != card["story_plan_id"]:
                raise ValueError("This character card is stale because its approved story has changed.")
            if status == "approved":
                connection.execute(
                    """UPDATE series_character_cards SET status = 'superseded', updated_at = ?
                       WHERE series_id = ? AND status = 'approved'""",
                    (now, card["series_id"]),
                )
                connection.execute(
                    """UPDATE series_episode_outlines SET status = 'superseded', updated_at = ?
                       WHERE series_id = ? AND status IN ('approved', 'pending_review')""",
                    (now, card["series_id"]),
                )
                connection.execute(
                    """UPDATE reference_assets SET status = 'stale'
                       WHERE series_id = ? AND role = 'character_identity' AND status = 'active'""",
                    (card["series_id"],),
                )
                connection.execute(
                    "UPDATE series_companions SET status = 'stale' WHERE series_id = ? AND status = 'active'",
                    (card["series_id"],),
                )
                self._stale_series_episode_trees(connection, str(card["series_id"]))
            connection.execute(
                """UPDATE series_character_cards SET status = ?, character_name = ?,
                       review_decision = ?, reviewed_card = ?, reviewed_sha256 = ?,
                       approved_sha256 = ?, reference_assets_json = ?, reviewer = ?,
                       review_notes = ?, reviewed_at = ?, updated_at = ?
                   WHERE character_card_id = ? AND status = 'pending_review'""",
                (
                    status,
                    name if status == "approved" else "",
                    normalized_decision,
                    reviewed_text if status == "approved" else "",
                    reviewed_sha,
                    reviewed_sha if status == "approved" else "",
                    _json(assets),
                    str(reviewer or "operator").strip(),
                    str(notes or "").strip(),
                    now,
                    now,
                    card_id,
                ),
            )
            row = connection.execute(
                "SELECT * FROM series_character_cards WHERE character_card_id = ?", (card_id,)
            ).fetchone()
        payload = self._character_card_payload(row)
        if payload is None:
            raise RuntimeError("The serial character card decision could not be read after saving.")
        return payload

    @staticmethod
    def _episode_outline_payload(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        payload = dict(row)
        payload["approved_outline"] = (
            str(payload.get("reviewed_outline") or "")
            if payload.get("approved_sha256")
            else ""
        )
        return payload

    def save_series_episode_outline_draft(
        self,
        series_id: str,
        episode_number: int,
        episode_topic: str,
        outline_text: str,
        *,
        episode_direction: str = "",
        prompt_sha256: str = "",
        model_id: str = "",
        artifact_path: str = "",
        outline_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one episode outline pinned to the current approved story and card."""
        normalized_series_id = str(series_id or "").strip()
        number = int(episode_number)
        topic = str(episode_topic or "").strip()
        text = str(outline_text or "")
        if not normalized_series_id or number < 1:
            raise ValueError("An episode outline requires a series ID and positive episode number.")
        if not topic or not text.strip():
            raise ValueError("An episode outline requires a topic and readable outline text.")
        plan_id = str(outline_id or uuid.uuid4().hex).strip()
        if not re.fullmatch(r"[A-Fa-f0-9]{32}", plan_id):
            raise ValueError("An episode outline ID must contain 32 hexadecimal characters.")
        now = _now()
        outline_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._connection(write=True) as connection:
            story = connection.execute(
                """SELECT * FROM series_story_plans
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (normalized_series_id,),
            ).fetchone()
            if story is None:
                raise ValueError("Episode planning requires an approved series story.")
            character = connection.execute(
                """SELECT * FROM series_character_cards
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (normalized_series_id,),
            ).fetchone()
            if character is None or character["story_plan_id"] != story["story_plan_id"]:
                raise ValueError("Episode planning requires a character card approved for the current story.")
            version_row = connection.execute(
                """SELECT COALESCE(MAX(version), 0) AS version FROM series_episode_outlines
                   WHERE series_id = ? AND episode_number = ?""",
                (normalized_series_id, number),
            ).fetchone()
            version = int(version_row["version"]) + 1 if version_row else 1
            connection.execute(
                """UPDATE series_episode_outlines SET status = 'superseded', updated_at = ?
                   WHERE series_id = ? AND episode_number = ? AND status = 'pending_review'""",
                (now, normalized_series_id, number),
            )
            connection.execute(
                """INSERT INTO series_episode_outlines(
                       outline_id, series_id, episode_number, version, status,
                       episode_topic, episode_direction, story_plan_id, story_sha256,
                       character_card_id, character_sha256, outline_text, outline_sha256,
                       prompt_sha256, model_id, artifact_path, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, 'pending_review', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    plan_id,
                    normalized_series_id,
                    number,
                    version,
                    topic,
                    str(episode_direction or "").strip(),
                    story["story_plan_id"],
                    story["approved_sha256"],
                    character["character_card_id"],
                    character["approved_sha256"],
                    text,
                    outline_sha,
                    str(prompt_sha256 or "").strip(),
                    str(model_id or "").strip(),
                    str(artifact_path or "").strip(),
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM series_episode_outlines WHERE outline_id = ?", (plan_id,)
            ).fetchone()
        payload = self._episode_outline_payload(row)
        if payload is None:
            raise RuntimeError("The serial episode outline could not be read after saving.")
        return payload

    def get_series_episode_outline(self, outline_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM series_episode_outlines WHERE outline_id = ?",
                (str(outline_id or "").strip(),),
            ).fetchone()
        payload = self._episode_outline_payload(row)
        if payload is None:
            raise ValueError("Serial episode outline does not exist.")
        return payload

    def get_latest_approved_series_episode_outline(
        self, series_id: str, episode_number: int
    ) -> dict[str, Any] | None:
        normalized_series_id = str(series_id or "").strip()
        number = int(episode_number)
        with self._connection() as connection:
            row = connection.execute(
                """SELECT * FROM series_episode_outlines
                   WHERE series_id = ? AND episode_number = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (normalized_series_id, number),
            ).fetchone()
            story = connection.execute(
                """SELECT story_plan_id, approved_sha256 FROM series_story_plans
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (normalized_series_id,),
            ).fetchone()
            character = connection.execute(
                """SELECT character_card_id, approved_sha256 FROM series_character_cards
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (normalized_series_id,),
            ).fetchone()
        if row is None or story is None or character is None:
            return None
        if (
            row["story_plan_id"] != story["story_plan_id"]
            or row["story_sha256"] != story["approved_sha256"]
            or row["character_card_id"] != character["character_card_id"]
            or row["character_sha256"] != character["approved_sha256"]
        ):
            return None
        return self._episode_outline_payload(row)

    def record_series_episode_outline_decision(
        self,
        outline_id: str,
        decision: str,
        *,
        reviewed_outline: str = "",
        reviewer: str = "operator",
        notes: str = "",
    ) -> dict[str, Any]:
        normalized_decision = str(decision or "").strip().lower()
        if normalized_decision not in {"accepted", "rejected"}:
            raise ValueError("An episode outline decision must be accepted or rejected.")
        reviewed_text = str(reviewed_outline or "")
        if normalized_decision == "accepted" and not reviewed_text.strip():
            raise ValueError("Approving an episode outline requires the exact reviewed text.")
        reviewed_sha = (
            hashlib.sha256(reviewed_text.encode("utf-8")).hexdigest()
            if normalized_decision == "accepted"
            else ""
        )
        now = _now()
        plan_id = str(outline_id or "").strip()
        if normalized_decision == "accepted":
            pending = self.get_series_episode_outline(plan_id)
            if pending["status"] != "pending_review":
                raise ValueError("Only a pending episode outline can receive a human decision.")
            self.validate_episode_outline(
                str(pending["series_id"]), int(pending["episode_number"]), reviewed_text
            )
        with self._connection(write=True) as connection:
            outline = connection.execute(
                "SELECT * FROM series_episode_outlines WHERE outline_id = ?", (plan_id,)
            ).fetchone()
            if outline is None:
                raise ValueError("Serial episode outline does not exist.")
            if outline["status"] != "pending_review":
                raise ValueError("Only a pending episode outline can receive a human decision.")
            story = connection.execute(
                """SELECT story_plan_id, approved_sha256 FROM series_story_plans
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (outline["series_id"],),
            ).fetchone()
            character = connection.execute(
                """SELECT character_card_id, approved_sha256 FROM series_character_cards
                   WHERE series_id = ? AND status = 'approved'
                   ORDER BY version DESC LIMIT 1""",
                (outline["series_id"],),
            ).fetchone()
            if (
                story is None
                or character is None
                or outline["story_plan_id"] != story["story_plan_id"]
                or outline["story_sha256"] != story["approved_sha256"]
                or outline["character_card_id"] != character["character_card_id"]
                or outline["character_sha256"] != character["approved_sha256"]
            ):
                raise ValueError("This episode outline is stale because its approved story or character changed.")
            status = "approved" if normalized_decision == "accepted" else "rejected"
            if status == "approved":
                connection.execute(
                    """UPDATE series_episode_outlines SET status = 'superseded', updated_at = ?
                       WHERE series_id = ? AND episode_number = ? AND status = 'approved'""",
                    (now, outline["series_id"], outline["episode_number"]),
                )
            connection.execute(
                """UPDATE series_episode_outlines SET status = ?, review_decision = ?,
                       reviewed_outline = ?, reviewed_sha256 = ?, approved_sha256 = ?,
                       reviewer = ?, review_notes = ?, reviewed_at = ?, updated_at = ?
                   WHERE outline_id = ? AND status = 'pending_review'""",
                (
                    status,
                    normalized_decision,
                    reviewed_text if status == "approved" else "",
                    reviewed_sha,
                    reviewed_sha if status == "approved" else "",
                    str(reviewer or "operator").strip(),
                    str(notes or "").strip(),
                    now,
                    now,
                    plan_id,
                ),
            )
            row = connection.execute(
                "SELECT * FROM series_episode_outlines WHERE outline_id = ?", (plan_id,)
            ).fetchone()
        payload = self._episode_outline_payload(row)
        if payload is None:
            raise RuntimeError("The serial episode outline decision could not be read after saving.")
        return payload

    def list_auto_continuation_candidates(
        self, character: str | None = None
    ) -> list[dict[str, Any]]:
        query = """SELECT s.series_id, s.character_name, s.lifecycle_status, s.story_state_json,
                          e.episode_id AS latest_episode_id,
                          e.episode_number AS latest_episode_number,
                          e.final_video_sha256 AS latest_video_sha256
                   FROM series s JOIN episodes e ON e.series_id = s.series_id AND e.is_current = 1
                   WHERE s.lifecycle_status = 'active'
                     AND e.episode_number = (
                         SELECT MAX(e2.episode_number) FROM episodes e2
                         WHERE e2.series_id = s.series_id AND e2.is_current = 1
                     )
                     AND e.status = 'ready'"""
        parameters: tuple[Any, ...] = ()
        normalized_character = str(character or "").strip()
        if normalized_character:
            query += " AND s.character_name = ?"
            parameters = (normalized_character,)
        query += " ORDER BY s.series_id"
        with self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            row
            for row in rows
            if _state_matches_episode(
                row["story_state_json"],
                str(row["latest_episode_id"]),
                int(row["latest_episode_number"]),
                str(row["latest_video_sha256"] or ""),
            )
        ]

    def list_auto_resume_candidates(
        self, character: str | None = None
    ) -> list[dict[str, Any]]:
        """Return current episodes that are blocked or whose run died, with enough state to retry."""
        return self._list_stranded_episodes(
            character, plan_persisted=True, lifecycles=("active", "completed")
        )

    def discard_unrecoverable_series(self, character: str | None = None) -> list[str]:
        """Discard active series that automatic work can never finish.

        Without a persisted plan and segments there is nothing to resume, so the series
        would stay active but unselectable forever. A stranded episode longer than the
        serial length rule would resume past five minutes or fail every run, so it goes too.
        """
        stranded = self._list_stranded_episodes(
            character, plan_persisted=False, lifecycles=("active",)
        )
        discarded: list[str] = []
        for row in stranded:
            series_id = str(row["series_id"])
            self.set_series_lifecycle_status(
                series_id,
                "discarded",
                note=(
                    f"Episode {row['resumable_episode_number']} stopped before its plan "
                    "was saved and cannot be resumed"
                ),
            )
            discarded.append(series_id)
        for row in self._list_stranded_episodes(
            character, plan_persisted=True, lifecycles=("active",)
        ):
            if row["episode_status"] != "blocked":
                continue
            try:
                validate_episode_seconds(int(row["target_duration_seconds"]))
            except ValueError as error:
                series_id = str(row["series_id"])
                self.set_series_lifecycle_status(
                    series_id,
                    "discarded",
                    note=f"Episode {row['resumable_episode_number']} breaks the serial length rule: {error}",
                )
                discarded.append(series_id)
        return discarded

    def _list_stranded_episodes(
        self,
        character: str | None,
        *,
        plan_persisted: bool,
        lifecycles: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Return each series' latest current episode that is blocked or whose run died.

        An episode still 'rendering' or 'planned' counts as interrupted only after it has
        been silent for INTERRUPTED_EPISODE_SILENCE, so a live run is never raced.
        """
        silent_before = (
            datetime.now(timezone.utc) - INTERRUPTED_EPISODE_SILENCE
        ).isoformat()
        lifecycle_placeholders = ", ".join("?" for _ in lifecycles)
        plan_negation = "" if plan_persisted else "NOT"
        query = f"""SELECT s.series_id, s.character_name, s.lifecycle_status,
                          e.episode_id AS resumable_episode_id,
                          e.episode_number AS resumable_episode_number,
                          e.status AS episode_status,
                          e.prompt AS episode_prompt,
                          e.episode_topic,
                          e.target_duration_seconds,
                          e.updated_at
                   FROM series s JOIN episodes e ON e.series_id = s.series_id AND e.is_current = 1
                   WHERE s.lifecycle_status IN ({lifecycle_placeholders})
                     AND e.episode_number = (
                         SELECT MAX(e2.episode_number) FROM episodes e2
                         WHERE e2.series_id = s.series_id AND e2.is_current = 1
                     )
                     AND (
                         e.status = 'blocked'
                         OR (
                             e.status IN ('rendering', 'planned')
                             AND GREATEST(
                                 e.updated_at,
                                 COALESCE(
                                     (SELECT MAX(seg2.updated_at) FROM segments seg2
                                      WHERE seg2.episode_id = e.episode_id),
                                     e.updated_at
                                 )
                             ) < ?
                         )
                     )
                     AND {plan_negation} (
                         e.plan_sha256 IS NOT NULL
                         AND EXISTS (
                             SELECT 1 FROM episode_plans p
                             WHERE p.episode_id = e.episode_id AND p.plan_sha256 = e.plan_sha256
                         )
                         AND EXISTS (SELECT 1 FROM segments seg WHERE seg.episode_id = e.episode_id)
                     )"""
        parameters: tuple[Any, ...] = (*lifecycles, silent_before)
        normalized_character = str(character or "").strip()
        if normalized_character:
            query += " AND s.character_name = ?"
            parameters = (*parameters, normalized_character)
        query += " ORDER BY e.updated_at DESC, e.created_at DESC, e.episode_id"
        with self._connection() as connection:
            return connection.execute(query, parameters).fetchall()

    def prepare_auto_next_context(
        self,
        character: str,
        identity_reference_paths: Sequence[str | Path] = (),
        *,
        random_source: Any | None = None,
        series_selection_weights: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resume failed work first, otherwise select story-first onboarding or a ready series."""
        normalized_character = str(character or "").strip()
        if not normalized_character:
            raise ValueError("Automatic serial generation requires a fixed character.")
        source = random_source or random.SystemRandom()
        self.discard_unrecoverable_series(normalized_character)
        retry_candidates = self.list_auto_resume_candidates(normalized_character)
        if retry_candidates:
            selected = retry_candidates[0]
            context = self.prepare_series_context(
                str(selected["series_id"]),
                normalized_character,
                episode_number=int(selected["resumable_episode_number"]),
                require_story_first_for_new=True,
            )
            context["automation_mode"] = "resume"
            context["automation_source_series_id"] = str(selected["series_id"])
            context["automation_source_episode_id"] = str(selected["resumable_episode_id"])
            context["resume_episode_id"] = str(selected["resumable_episode_id"])
            context["episode_prompt"] = str(selected["episode_prompt"] or "")
            context["episode_topic"] = str(selected["episode_topic"] or "")
            context["target_duration_seconds"] = int(selected["target_duration_seconds"])
            return context

        candidates = self.list_auto_continuation_candidates(normalized_character)
        eligible_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            candidate_series_id = str(candidate["series_id"])
            onboarding = self.get_series_onboarding(candidate_series_id)
            if onboarding["story"] is not None:
                if not onboarding["is_complete"]:
                    continue
            eligible_candidates.append(candidate)
        candidates = eligible_candidates
        mode = self.choose_auto_next_mode(
            source.random(),
            has_continuation_candidates=bool(candidates),
            series_selection_weights=series_selection_weights,
        )
        if mode == "continue":
            selected = source.choice(candidates)
            context = self.prepare_series_context(
                str(selected["series_id"]),
                normalized_character,
                identity_reference_paths,
                episode_number=int(selected["latest_episode_number"]) + 1,
                require_story_first_for_new=True,
                require_episode_outline=False,
            )
            context["automation_mode"] = "continue"
            context["automation_source_series_id"] = str(selected["series_id"])
            context["automation_source_episode_id"] = str(selected["latest_episode_id"])
            return context

        slug = re.sub(r"[^a-z0-9]+", "-", normalized_character.lower()).strip("-") or "series"
        return {
            "series_id": f"auto-{slug}-{uuid.uuid4().hex[:12]}",
            "character": normalized_character,
            "episode_number": 1,
            "story_context": "",
            "reference_manifest": [],
            "automation_mode": "new",
            "automation_source_series_id": "",
            "automation_source_episode_id": "",
        }

    def get_latest_episode_ending_frame(
        self, series_id: str, before_episode_number: int
    ) -> str:
        """Return the active approved ending frame path for the latest episode before ``before_episode_number``."""
        if int(before_episode_number) <= 1:
            return ""
        with self._connection(write=False) as connection:
            row = connection.execute(
                """SELECT r.path
                   FROM reference_assets r
                   JOIN episodes e ON e.episode_id = r.episode_id
                   WHERE r.series_id = ?
                     AND r.role = 'episode_end'
                     AND r.status = 'active'
                     AND e.is_current = 1
                     AND e.episode_number < ?
                   ORDER BY e.episode_number DESC, r.created_at DESC
                   LIMIT 1""",
                (str(series_id).strip(), int(before_episode_number)),
            ).fetchone()
        return str((row or {}).get("path") or "").strip()

    def set_series_lifecycle_status(
        self, series_id: str, status: str, *, note: str = ""
    ) -> None:
        """Close an active series once; replaying the same terminal outcome is safe."""
        normalized_status = str(status or "").strip().lower()
        if normalized_status not in {"completed", "discarded"}:
            raise ValueError("A serial lifecycle outcome must be completed or discarded.")
        now = _now()
        with self._connection(write=True) as connection:
            current = connection.execute(
                "SELECT lifecycle_status FROM series WHERE series_id = ? FOR UPDATE",
                (str(series_id).strip(),),
            ).fetchone()
            if current is None:
                raise ValueError("Only an active existing series can be completed or discarded.")
            current_status = str(current["lifecycle_status"] or "").strip().lower()
            if current_status == normalized_status:
                return
            if current_status != "active":
                raise ValueError("Only an active existing series can be completed or discarded.")
            result = connection.execute(
                """UPDATE series SET lifecycle_status = ?, lifecycle_note = ?,
                       lifecycle_updated_at = ?, updated_at = ?
                   WHERE series_id = ? AND lifecycle_status = 'active'""",
                (normalized_status, str(note or "").strip(), now, now, str(series_id).strip()),
            )
            if result.rowcount != 1:
                raise ValueError("Only an active existing series can be completed or discarded.")

    def _committed_ledger_rows(
        self, connection: _MySQLSession, series_id: str, before_episode: int
    ) -> list[dict[str, Any]]:
        """Ledger rows of the series' current episodes the creator accepted, in order."""
        return connection.execute(
            """SELECT l.* FROM series_episode_ledger l
               JOIN episodes e ON e.episode_id = l.episode_id
               WHERE l.series_id = ? AND e.is_current = 1 AND l.episode_number < ?
               ORDER BY l.episode_number""",
            (series_id, int(before_episode)),
        ).fetchall()

    def _ledger_before(
        self, connection: _MySQLSession, series_id: str, before_episode: int
    ) -> tuple[Thread, ...]:
        ledger: tuple[Thread, ...] = ()
        for row in self._committed_ledger_rows(connection, series_id, before_episode):
            ledger = apply_delta(
                ledger,
                _delta_from_json(json.loads(row["delta_json"])),
                episode_number=int(row["episode_number"]),
            )
        return ledger

    def _companions(
        self, connection: _MySQLSession, series_id: str
    ) -> list[dict[str, Any]]:
        rows = connection.execute(
            """SELECT * FROM series_companions
               WHERE series_id = ? AND status = 'active' ORDER BY created_at, companion_id""",
            (series_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _episode_delta(
        self, connection: _MySQLSession, series_id: str, outline_text: str
    ) -> EpisodeDelta:
        card = connection.execute(
            """SELECT character_name FROM series_character_cards
               WHERE series_id = ? AND status = 'approved' ORDER BY version DESC LIMIT 1""",
            (series_id,),
        ).fetchone()
        return parse_episode_delta(
            outline_text, protagonist=str(card["character_name"]) if card else ""
        )

    def validate_episode_outline(
        self, series_id: str, episode_number: int, outline_text: str
    ) -> EpisodeDelta:
        """Check an outline's ledger section against what the series has already shown."""
        number = int(episode_number)
        story = self.get_latest_approved_series_story(series_id)
        route_step, _ = episode_route(str((story or {}).get("approved_treatment") or ""), number)
        with self._connection() as connection:
            if number > 1 and not any(
                int(row["episode_number"]) == number - 1
                for row in self._committed_ledger_rows(connection, series_id, number)
            ):
                raise PriorEpisodeNotAccepted(
                    f"第 {number - 1} 集還沒有在最終審核被接受，線索帳本尚未記錄；請先完成上一集的最終審核。"
                )
            ledger = self._ledger_before(connection, series_id, number)
            roster = [row["name"] for row in self._companions(connection, series_id)]
            delta = self._episode_delta(connection, series_id, outline_text)
        validate_episode_delta(delta, ledger, episode_number=number, roster_names=roster)
        validate_cast_matches_story(delta, episode_story_text(outline_text), roster_names=roster)
        validate_route_cast(delta, route_step, roster_names=roster)
        return delta

    def get_series_planning_context(
        self, series_id: str, episode_number: int
    ) -> dict[str, str]:
        """Readable ledger, recap and cast for the writer of the given episode."""
        with self._connection() as connection:
            ledger = self._ledger_before(connection, series_id, int(episode_number))
            rows = self._committed_ledger_rows(connection, series_id, int(episode_number))
            companions = self._companions(connection, series_id)
        return {
            "ledger_text": render_ledger(ledger, next_episode_number=int(episode_number)),
            "recap_text": render_recap(rows),
            "roster_text": "\n".join(
                f"- {row['name']}：{row['appearance']}" for row in companions
            ),
        }

    def register_series_companion(
        self,
        series_id: str,
        name: str,
        appearance: str,
        reference_path: str | Path,
    ) -> dict[str, Any]:
        """Lock one recurring character's approved identity image for the whole series."""
        normalized_series_id = str(series_id or "").strip()
        normalized_name = str(name or "").strip()
        look = str(appearance or "").strip()
        if not normalized_series_id or not normalized_name or not look:
            raise ValueError("A recurring character needs a series, a name and an appearance.")
        (image_path,) = self._identity_paths([reference_path])
        now = _now()
        with self._connection(write=True) as connection:
            onboarding = self._series_onboarding(connection, normalized_series_id)
            if not onboarding["is_complete"]:
                raise ValueError("Recurring characters need an approved story and character card first.")
            if normalized_name == str(onboarding["character"]["character_name"]):
                raise ValueError("A recurring character cannot share the protagonist's name.")
            existing = self._companions(connection, normalized_series_id)
            if any(row["name"] == normalized_name for row in existing):
                raise ValueError(f"The recurring character {normalized_name} is already registered.")
            identity_count = len(onboarding["character"]["reference_assets"])
            if len(existing) >= self.MAX_COMPANIONS or (
                identity_count + len(existing) + 1 > self.REFERENCE_BUNDLE_LIMIT - 1
            ):
                raise ValueError(
                    "The first clip can carry only "
                    f"{self.REFERENCE_BUNDLE_LIMIT} reference images including the prior ending frame; "
                    "no room for another recurring character."
                )
            companion_id = uuid.uuid4().hex
            connection.execute(
                """INSERT INTO series_companions(
                       companion_id, series_id, name, appearance, reference_path,
                       reference_sha256, status, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?)""",
                (
                    companion_id,
                    normalized_series_id,
                    normalized_name,
                    look,
                    image_path,
                    _sha256(Path(image_path)),
                    now,
                ),
            )
        return {"companion_id": companion_id, "name": normalized_name}

    def get_episode_cast_text(self, series_id: str, outline_text: str) -> str:
        """The recurring characters an approved outline puts on screen, one "- name：look" line each.

        Only these have a reference image in the first clip's bundle, so only these may be
        drawn, and the clip writers must be told about no one else.
        """
        normalized_series_id = str(series_id or "").strip()
        with self._connection() as connection:
            on_screen = self._episode_delta(connection, normalized_series_id, outline_text).present
            looks = {row["name"]: row["appearance"] for row in self._companions(connection, normalized_series_id)}
        return "\n".join(f"- {name}：{looks[name]}" for name in on_screen if name in looks)

    def get_series_companions(self, series_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            return self._companions(connection, str(series_id or "").strip())

    def _companions_on_screen(
        self, connection: _MySQLSession, series_id: str, names: Sequence[str]
    ) -> list[dict[str, str]]:
        by_name = {row["name"]: row for row in self._companions(connection, series_id)}
        selected: list[dict[str, str]] = []
        for name in names:
            row = by_name.get(name)
            if row is None:
                raise ValueError(f"The recurring character {name} is not registered for this series.")
            path = self._validate_asset(row["reference_path"], row["reference_sha256"])
            selected.append(
                {"name": name, "path": str(path), "sha256": str(row["reference_sha256"])}
            )
        return sorted(selected, key=lambda item: item["path"])

    def get_human_approved_story_state(self, series_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT story_state_json FROM series WHERE series_id = ?",
                (str(series_id).strip(),),
            ).fetchone()
        return _story_state_payload(row["story_state_json"] if row else None)

    def _validate_asset(self, path: str, expected_sha: str) -> Path:
        resolved = _existing_file(path)
        actual_sha = _sha256(resolved)
        if actual_sha != expected_sha:
            raise ValueError(f"Serial asset changed after registration or review: {resolved}")
        return resolved

    def _previous_episode_references(
        self,
        connection: _MySQLSession,
        previous: dict[str, Any] | None,
        approved_story_state: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, list[dict[str, str]], str]:
        if previous is None:
            return None, [], ""
        tail = connection.execute(
            """SELECT * FROM reference_assets
               WHERE episode_id = ? AND role = 'episode_end' AND status = 'active'
               ORDER BY created_at DESC LIMIT 1""",
            (previous["episode_id"],),
        ).fetchone()
        if tail is None:
            raise ValueError("The prior episode has no current approved ending frame.")
        self._validate_asset(tail["path"], tail["sha256"])
        terminal = connection.execute(
            """SELECT s.approved_render_id, r.output_path, r.output_sha256
               FROM segments s JOIN render_attempts r ON r.render_id = s.approved_render_id
               WHERE s.episode_id = ? ORDER BY s.ordinal DESC LIMIT 1""",
            (previous["episode_id"],),
        ).fetchone()
        if (
            terminal is None
            or terminal["approved_render_id"] != tail["source_render_id"]
            or not terminal["output_path"]
        ):
            raise ValueError("The prior episode ending frame no longer belongs to its approved final video.")
        self._validate_asset(terminal["output_path"], terminal["output_sha256"])
        return (
            dict(tail),
            [
                {
                    "path": tail["path"],
                    "type": "image",
                    "role": "continuation",
                    "retention": "Use only for story state and character continuity; create a new shot composition and camera framing.",
                    "notes": "Current approved ending frame from the previous episode.",
                }
            ],
            self._story_context(approved_story_state),
        )

    def _resolve_series_identity_files(
        self,
        connection: _MySQLSession,
        *,
        series: dict[str, Any] | None,
        series_id: str,
        character: str,
        supplied_identity_paths: list[str],
        onboarding: dict[str, Any],
        require_story_first_for_new: bool,
    ) -> list[dict[str, str]]:
        approved_assets = (
            onboarding["character"]["reference_assets"]
            if onboarding["is_complete"]
            else None
        )
        if series is None:
            if not supplied_identity_paths:
                raise ValueError("A new series requires at least one fixed character identity image.")
            identity_files = self._identity_files(supplied_identity_paths)
        else:
            if series["character_name"] != character and not (
                require_story_first_for_new and onboarding["is_complete"]
            ):
                raise ValueError("The requested character differs from this series' fixed character.")
            identity_files = self._active_identity_files(connection, series_id)
            if not identity_files:
                if require_story_first_for_new and onboarding["is_complete"]:
                    identity_files = self._identity_files(supplied_identity_paths)
                else:
                    raise ValueError("This series has no active fixed character references.")
        if supplied_identity_paths and supplied_identity_paths != [
            item["path"] for item in identity_files
        ]:
            raise ValueError("Character reference paths or bytes changed; serial generation is blocked.")
        if approved_assets is not None and identity_files != approved_assets:
            raise ValueError("Character reference images changed after approval; review the character card again.")
        for item in identity_files:
            if series is not None:
                self._validate_asset(item["path"], item["sha256"])
        return identity_files

    @staticmethod
    def _resolve_episode_target(
        connection: _MySQLSession,
        series_id: str,
        requested_episode_number: int | None,
    ) -> tuple[int, dict[str, Any] | None]:
        rows = connection.execute(
            """SELECT * FROM episodes
               WHERE series_id = ? AND is_current = 1
               ORDER BY episode_number DESC, version DESC""",
            (series_id,),
        ).fetchall()
        current_by_number = {int(row["episode_number"]): row for row in rows}
        if requested_episode_number is None:
            if rows and rows[0]["status"] != "ready":
                raise ValueError(
                    f"Episode {rows[0]['episode_number']} is not ready; pass --serial-resume-episode-number to resume it."
                )
            target_number = int(rows[0]["episode_number"]) + 1 if rows else 1
        else:
            target_number = int(requested_episode_number)
            if target_number < 1:
                raise ValueError("serial episode number must be positive")
        previous = None
        if target_number > 1:
            previous = current_by_number.get(target_number - 1)
            if previous is None or previous["status"] != "ready":
                raise ValueError(
                    f"Episode {target_number - 1} must be ready before episode {target_number} can start."
                )
        return target_number, previous

    @staticmethod
    def _resolve_approved_story_state(
        series: dict[str, Any] | None,
        previous: dict[str, Any] | None,
    ) -> dict[str, Any]:
        stored_state = _story_state_payload(
            series["story_state_json"] if series is not None else None
        )
        approved_state = stored_state if previous is not None else {}
        if previous is not None and not _state_matches_episode(
            approved_state,
            str(previous["episode_id"]),
            int(previous["episode_number"]),
            str(previous["final_video_sha256"] or ""),
        ):
            raise ValueError(
                "The previous episode has no matching human-approved continuity state. "
                "Review that episode before continuing the series."
            )
        return approved_state

    @staticmethod
    def _load_approved_onboarding_lineage(
        connection: _MySQLSession,
        *,
        onboarding: dict[str, Any],
        series_id: str,
        episode_number: int,
        require_episode_outline: bool,
    ) -> dict[str, Any] | None:
        if not onboarding["is_complete"]:
            return None
        story = onboarding["story"]
        character_card = onboarding["character"]
        outline_row = connection.execute(
            """SELECT * FROM series_episode_outlines
               WHERE series_id = ? AND episode_number = ? AND status = 'approved'
                 AND story_plan_id = ? AND story_sha256 = ?
                 AND character_card_id = ? AND character_sha256 = ?
               ORDER BY version DESC LIMIT 1""",
            (
                series_id,
                episode_number,
                story["story_plan_id"],
                story["approved_sha256"],
                character_card["character_card_id"],
                character_card["approved_sha256"],
            ),
        ).fetchone()
        if require_episode_outline and outline_row is None:
            raise ValueError(
                f"Episode {episode_number} needs an approved story, scene and shot outline before video generation."
            )
        if outline_row is None:
            return None
        return {
            "story_plan_id": str(story["story_plan_id"]),
            "story_sha256": str(story["approved_sha256"]),
            "character_card_id": str(character_card["character_card_id"]),
            "character_sha256": str(character_card["approved_sha256"]),
            "outline_id": str(outline_row["outline_id"]),
            "outline_sha256": str(outline_row["approved_sha256"]),
            "reference_assets": list(character_card["reference_assets"]),
            "episode_topic": str(outline_row["episode_topic"]),
            "episode_outline": str(outline_row["reviewed_outline"]),
        }

    def _resolve_identity_selection(
        self,
        character: str,
        identity_reference_paths: Sequence[str | Path],
        onboarding: dict[str, Any],
    ) -> tuple[str, list[str]]:
        normalized_character = str(character or "").strip()
        selected_paths = identity_reference_paths
        if onboarding["is_complete"]:
            approved_character = onboarding["character"]
            approved_name = str(approved_character["character_name"] or "").strip()
            if not normalized_character:
                normalized_character = approved_name
            if normalized_character != approved_name:
                raise ValueError("The requested character differs from the approved character card.")
            approved_identity_paths = self._identity_paths(
                [item["path"] for item in approved_character["reference_assets"]]
            )
            if identity_reference_paths:
                supplied_identity_paths = self._identity_paths(identity_reference_paths)
                if supplied_identity_paths != approved_identity_paths:
                    raise ValueError("Character references differ from the approved character card.")
            selected_paths = approved_identity_paths
        if not normalized_character:
            raise ValueError("serial mode requires an explicit fixed character")
        return normalized_character, self._identity_paths(selected_paths)

    def prepare_series_context(
        self,
        series_id: str,
        character: str,
        identity_reference_paths: Sequence[str | Path] = (),
        episode_number: int | None = None,
        *,
        require_story_first_for_new: bool = False,
        require_episode_outline: bool = False,
    ) -> dict[str, Any]:
        """Resolve read-only episode context and current reference assets."""
        normalized_series_id = str(series_id or "").strip()
        if not normalized_series_id:
            raise ValueError("serial mode requires a non-empty series ID")
        with self._connection() as connection:
            onboarding = self._series_onboarding(connection, normalized_series_id)
            production_row = connection.execute(
                "SELECT series_id FROM series WHERE series_id = ?",
                (normalized_series_id,),
            ).fetchone()
        production_series_exists = production_row is not None
        if require_story_first_for_new:
            if onboarding["story"] is not None and not onboarding["is_complete"]:
                raise ValueError(
                    "The approved series story needs an approved character card and reference image before video generation."
                )
            if not production_series_exists and not onboarding["is_complete"]:
                raise ValueError(
                    "A new serial series must approve its complete story, character card, and reference image before video generation."
                )
        normalized_character, supplied_identity_paths = self._resolve_identity_selection(
            character,
            identity_reference_paths,
            onboarding,
        )
        with self._connection() as connection:
            series = connection.execute(
                "SELECT * FROM series WHERE series_id = ?", (normalized_series_id,)
            ).fetchone()
            identity_files = self._resolve_series_identity_files(
                connection,
                series=series,
                series_id=normalized_series_id,
                character=normalized_character,
                supplied_identity_paths=supplied_identity_paths,
                onboarding=onboarding,
                require_story_first_for_new=require_story_first_for_new,
            )
            target_number, previous = self._resolve_episode_target(
                connection,
                normalized_series_id,
                episode_number,
            )
            approved_story_state = self._resolve_approved_story_state(series, previous)
            onboarding_lineage = self._load_approved_onboarding_lineage(
                connection,
                onboarding=onboarding,
                series_id=normalized_series_id,
                episode_number=target_number,
                require_episode_outline=require_episode_outline,
            )
            previous_tail, reference_manifest, story_context = self._previous_episode_references(
                connection,
                previous,
                approved_story_state,
            )
            for item in identity_files:
                reference_manifest.append(
                    {
                        "path": item["path"],
                        "type": "image",
                        "role": "identity",
                        "retention": "Preserve the fixed character identity while choosing a new pose, action, and shot composition.",
                        "notes": "Fixed character identity reference for this series.",
                    }
                )
            companion_references: list[dict[str, str]] = []
            if onboarding_lineage is not None:
                first_beat_cast = self._episode_delta(
                    connection, normalized_series_id, onboarding_lineage["episode_outline"]
                ).present
                companion_references = self._companions_on_screen(
                    connection, normalized_series_id, first_beat_cast
                )
            for item in companion_references:
                reference_manifest.append(
                    {
                        "path": item["path"],
                        "type": "image",
                        "role": "identity",
                        "retention": "Preserve this recurring character's identity while choosing a new pose, action, and shot composition.",
                        "notes": f"Fixed identity reference of the recurring character {item['name']}.",
                    }
                )
            if len(reference_manifest) > self.REFERENCE_BUNDLE_LIMIT:
                raise ValueError(
                    f"The first clip has {len(reference_manifest)} reference images; "
                    f"the Ref2VA workflow takes at most {self.REFERENCE_BUNDLE_LIMIT}."
                )

            return {
                "series_id": normalized_series_id,
                "character": normalized_character,
                "episode_number": target_number,
                "previous_episode_id": str(previous["episode_id"]) if previous else "",
                "story_context": story_context,
                "story_state": approved_story_state,
                "identity_references": identity_files,
                "companion_references": companion_references,
                "previous_tail": previous_tail,
                "reference_manifest": reference_manifest,
                "onboarding_story": onboarding["story"],
                "onboarding_character": onboarding["character"],
                "onboarding_lineage": onboarding_lineage,
            }

    @staticmethod
    def _story_context(approved_state: dict[str, Any]) -> str:
        state_text = str(approved_state.get("state_text") or "").strip()
        if not state_text:
            return ""
        return (
            f"Latest human-approved state after episode {approved_state.get('episode_number')}:\n"
            f"{state_text}"
        )

    def _normalize_episode_onboarding_lineage(
        self,
        context: dict[str, Any],
    ) -> dict[str, Any] | None:
        onboarding_lineage = context.get("onboarding_lineage")
        if onboarding_lineage is None:
            return None
        if not isinstance(onboarding_lineage, dict):
            raise ValueError("Serial onboarding lineage must be a mapping.")
        required_fields = (
            "story_plan_id",
            "story_sha256",
            "character_card_id",
            "character_sha256",
            "outline_id",
            "outline_sha256",
            "reference_assets",
        )
        if any(not str(onboarding_lineage.get(key) or "").strip() for key in required_fields[:-1]):
            raise ValueError("Serial onboarding lineage is incomplete.")
        raw_assets = onboarding_lineage.get("reference_assets")
        if not isinstance(raw_assets, list) or not raw_assets:
            raise ValueError("Serial onboarding lineage is incomplete.")
        approved_paths = self._identity_paths([item["path"] for item in raw_assets])
        approved_digests = {
            str(_existing_file(item["path"])): str(item.get("sha256") or "").strip()
            for item in raw_assets
        }
        if len(approved_digests) != len(raw_assets) or any(not value for value in approved_digests.values()):
            raise ValueError("Serial onboarding lineage is incomplete.")
        approved_assets = [
            {"path": path, "sha256": approved_digests[path]}
            for path in approved_paths
        ]
        identity_references = context["identity_references"]
        prepared_paths = self._identity_paths([item["path"] for item in identity_references])
        if approved_paths != prepared_paths:
            raise ValueError("Episode identity references differ from the approved character card.")
        current_identity = self._identity_files(prepared_paths)
        prepared_assets = sorted(
            (
                {"path": str(_existing_file(item["path"])), "sha256": str(item.get("sha256") or "").strip()}
                for item in identity_references
            ),
            key=lambda item: item["path"],
        )
        if current_identity != prepared_assets:
            raise ValueError("Character reference images changed after the series context was prepared.")
        if current_identity != approved_assets:
            raise ValueError("Character reference images changed after approval; review the character card again.")
        normalized_lineage = dict(onboarding_lineage)
        normalized_lineage["reference_assets"] = approved_assets
        return normalized_lineage

    def _validate_approved_episode_lineage(
        self,
        connection: _MySQLSession,
        *,
        series_id: str,
        episode_number: int,
        lineage: dict[str, Any] | None,
    ) -> None:
        if lineage is None:
            return
        story = connection.execute(
            """SELECT story_plan_id, approved_sha256 FROM series_story_plans
               WHERE series_id = ? AND status = 'approved'
               ORDER BY version DESC LIMIT 1""",
            (series_id,),
        ).fetchone()
        character_card = connection.execute(
            """SELECT character_card_id, approved_sha256, reference_assets_json
               FROM series_character_cards WHERE series_id = ? AND status = 'approved'
               ORDER BY version DESC LIMIT 1""",
            (series_id,),
        ).fetchone()
        outline = connection.execute(
            """SELECT outline_id, story_plan_id, story_sha256, character_card_id,
                      character_sha256, approved_sha256
               FROM series_episode_outlines
               WHERE series_id = ? AND episode_number = ? AND status = 'approved'
               ORDER BY version DESC LIMIT 1""",
            (series_id, episode_number),
        ).fetchone()
        if any(record is None for record in (story, character_card, outline)):
            raise ValueError("Approved serial story, character or episode outline changed before generation.")
        current_lineage = {
            "story_plan_id": story["story_plan_id"],
            "story_sha256": story["approved_sha256"],
            "character_card_id": character_card["character_card_id"],
            "character_sha256": character_card["approved_sha256"],
            "outline_id": outline["outline_id"],
            "outline_sha256": outline["approved_sha256"],
            "outline_story_plan_id": outline["story_plan_id"],
            "outline_character_card_id": outline["character_card_id"],
        }
        expected_lineage = {
            key: lineage[key]
            for key in (
                "story_plan_id",
                "story_sha256",
                "character_card_id",
                "character_sha256",
                "outline_id",
                "outline_sha256",
            )
        }
        expected_lineage["outline_story_plan_id"] = lineage["story_plan_id"]
        expected_lineage["outline_character_card_id"] = lineage["character_card_id"]
        if current_lineage != expected_lineage:
            raise ValueError("Approved serial story, character or episode outline changed before generation.")
        stored_assets = json.loads(character_card["reference_assets_json"] or "[]")
        stored_asset_hashes = sorted(
            (str(item["path"]), str(item["sha256"])) for item in stored_assets
        )
        approved_asset_hashes = sorted(
            (str(item["path"]), str(item["sha256"]))
            for item in lineage["reference_assets"]
        )
        if stored_asset_hashes != approved_asset_hashes:
            raise ValueError("Approved character reference images changed before episode creation.")

    def _bind_episode_series_identity(
        self,
        connection: _MySQLSession,
        *,
        series: dict[str, Any] | None,
        series_id: str,
        character: str,
        identity: list[dict[str, str]],
        lineage: dict[str, Any] | None,
        now: str,
    ) -> None:
        if series is None:
            connection.execute(
                "INSERT INTO series(series_id, character_name, story_state_json, created_at, updated_at) VALUES (?, ?, '{}', ?, ?)",
                (series_id, character, now, now),
            )
            for item in identity:
                self._insert_reference(
                    connection,
                    series_id=series_id,
                    episode_id=None,
                    segment_number=0,
                    role="character_identity",
                    source_render_id=None,
                    path=item["path"],
                    sha256=item["sha256"],
                    now=now,
                )
            return
        if series["character_name"] != character and lineage is None:
            raise ValueError("The requested character differs from this series' fixed character.")
        active_identity = self._active_identity_files(connection, series_id)
        if active_identity == identity:
            return
        if lineage is None or active_identity:
            raise ValueError("Character reference assets changed while the episode was being prepared.")
        for item in identity:
            self._insert_reference(
                connection,
                series_id=series_id,
                episode_id=None,
                segment_number=0,
                role="character_identity",
                source_render_id=None,
                path=item["path"],
                sha256=item["sha256"],
                now=now,
            )
        connection.execute(
            "UPDATE series SET character_name = ?, updated_at = ? WHERE series_id = ?",
            (character, now, series_id),
        )

    def _validate_episode_continuity(
        self,
        connection: _MySQLSession,
        *,
        context: dict[str, Any],
        series: dict[str, Any] | None,
        approved_story_state_before: dict[str, Any] | None,
    ) -> str | None:
        previous_episode_id = str(context.get("previous_episode_id") or "") or None
        if previous_episode_id is None:
            return None
        previous = connection.execute(
            "SELECT * FROM episodes WHERE episode_id = ? AND is_current = 1",
            (previous_episode_id,),
        ).fetchone()
        if previous is None or previous["status"] != "ready":
            raise ValueError("The prior episode changed before the new episode could be started.")
        current_story_state = _story_state_payload(series["story_state_json"] if series else None)
        matches_current_state = current_story_state == approved_story_state_before
        matches_previous_episode = _state_matches_episode(
            current_story_state,
            previous_episode_id,
            int(previous["episode_number"]),
            str(previous["final_video_sha256"] or ""),
        )
        if not matches_current_state or not matches_previous_episode:
            raise ValueError(
                "Human-approved story state changed before the episode could be started; "
                "replan from the current state."
            )
        return previous_episode_id

    def start_episode(
        self,
        context: dict[str, Any],
        prompt: str,
        *,
        topic: str = "",
        target_duration_seconds: int = 30,
    ) -> dict[str, Any]:
        """Persist a new episode version and bind its fixed/reference assets."""
        series_id = str(context["series_id"])
        character = str(context["character"])
        episode_number = int(context["episode_number"])
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("A serial episode requires a story premise.")
        topic = str(topic or context.get("episode_topic") or prompt).strip()
        duration = int(target_duration_seconds or context.get("target_duration_seconds") or 30)
        if not topic:
            raise ValueError("A serial episode requires an explicit topic.")
        if duration < 1:
            raise ValueError("A serial episode target duration must be positive.")
        episode_id = uuid.uuid4().hex
        now = _now()
        normalized_lineage = self._normalize_episode_onboarding_lineage(context)
        outline_text = str(
            normalized_lineage.get("episode_outline") if normalized_lineage is not None else prompt
        )
        continuity_state_proposal = continuity_state_text(outline_text)
        approved_story_state_before = context.get("story_state")
        with self._connection(write=True) as connection:
            series = connection.execute(
                "SELECT * FROM series WHERE series_id = ?", (series_id,)
            ).fetchone()
            if series is not None and series["lifecycle_status"] != "active":
                raise ValueError("A completed or discarded series cannot start or rerender an episode.")
            self._validate_approved_episode_lineage(
                connection,
                series_id=series_id,
                episode_number=episode_number,
                lineage=normalized_lineage,
            )
            identity = list(context["identity_references"])
            self._bind_episode_series_identity(
                connection,
                series=series,
                series_id=series_id,
                character=character,
                identity=identity,
                lineage=normalized_lineage,
                now=now,
            )
            previous_episode_id = self._validate_episode_continuity(
                connection,
                context=context,
                series=series,
                approved_story_state_before=approved_story_state_before,
            )

            current_same_number = connection.execute(
                """SELECT * FROM episodes WHERE series_id = ? AND episode_number = ? AND is_current = 1""",
                (series_id, episode_number),
            ).fetchone()
            version_row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM episodes WHERE series_id = ? AND episode_number = ?",
                (series_id, episode_number),
            ).fetchone()
            version = int(version_row["version"]) + 1
            if current_same_number is not None:
                self._stale_episode_tree(connection, series_id, episode_number)

            ledger_commit: dict[str, Any] | None = None
            if normalized_lineage is not None:
                delta = self._episode_delta(connection, series_id, outline_text)
                validate_episode_delta(
                    delta,
                    self._ledger_before(connection, series_id, episode_number),
                    episode_number=episode_number,
                    roster_names=[row["name"] for row in self._companions(connection, series_id)],
                )
                ledger_commit = {
                    "topic": topic,
                    "summary": episode_summary(outline_text),
                    "next_goal": delta.next_goal,
                    "delta": _delta_to_json(delta),
                }

            connection.execute(
                """INSERT INTO episodes(
                       episode_id, series_id, episode_number, version, is_current, prompt,
                       episode_topic, target_duration_seconds, status, previous_episode_id,
                       story_context_json, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, 'planned', ?, ?, ?, ?)""",
                (
                    episode_id,
                    series_id,
                    episode_number,
                    version,
                    prompt,
                    topic,
                    duration,
                    previous_episode_id,
                    _json(
                        {
                            "story_context": context.get("story_context", ""),
                            "approved_story_state_before": approved_story_state_before or {},
                            "continuity_state_proposal": continuity_state_proposal,
                            "ledger_commit": ledger_commit,
                            "automation_mode": context.get("automation_mode", "manual"),
                            "automation_source_series_id": context.get("automation_source_series_id", ""),
                            "automation_source_episode_id": context.get("automation_source_episode_id", ""),
                        }
                    ),
                    now,
                    now,
                ),
            )
            if normalized_lineage is not None:
                connection.execute(
                    """INSERT INTO episode_onboarding_lineage(
                           episode_id, story_plan_id, story_sha256, character_card_id,
                           character_sha256, outline_id, outline_sha256,
                           reference_assets_json, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        episode_id,
                        normalized_lineage["story_plan_id"],
                        normalized_lineage["story_sha256"],
                        normalized_lineage["character_card_id"],
                        normalized_lineage["character_sha256"],
                        normalized_lineage["outline_id"],
                        normalized_lineage["outline_sha256"],
                        _json(normalized_lineage["reference_assets"]),
                        now,
                    ),
                )
            previous_tail = context.get("previous_tail")
            if previous_tail:
                # Recheck the frame bytes at the moment the episode binds them.
                self._validate_asset(previous_tail["path"], previous_tail["sha256"])
                self._insert_reference(
                    connection,
                    series_id=series_id,
                    episode_id=episode_id,
                    segment_number=0,
                    role="episode_opening",
                    source_render_id=previous_tail["source_render_id"],
                    path=previous_tail["path"],
                    sha256=previous_tail["sha256"],
                    now=now,
                )
            for companion in context.get("companion_references") or []:
                # Recheck the image bytes at the moment the episode binds them.
                self._validate_asset(companion["path"], companion["sha256"])
                self._insert_reference(
                    connection,
                    series_id=series_id,
                    episode_id=episode_id,
                    segment_number=0,
                    role="companion_identity",
                    source_render_id=None,
                    path=companion["path"],
                    sha256=companion["sha256"],
                    now=now,
                )
            connection.execute(
                "UPDATE series SET updated_at = ? WHERE series_id = ?", (now, series_id)
            )
        return {
            "episode_id": episode_id,
            "series_id": series_id,
            "episode_number": episode_number,
            "version": version,
            "episode_topic": topic,
            "target_duration_seconds": duration,
        }

    def _insert_reference(
        self,
        connection: _MySQLSession,
        *,
        series_id: str,
        episode_id: str | None,
        segment_number: int,
        role: str,
        source_render_id: str | None,
        path: str,
        sha256: str,
        now: str,
    ) -> str:
        asset_id = uuid.uuid4().hex
        connection.execute(
            """INSERT INTO reference_assets(
                   asset_id, series_id, episode_id, segment_number, role,
                   source_render_id, path, sha256, status, created_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
            (asset_id, series_id, episode_id, segment_number, role, source_render_id, path, sha256, now),
        )
        return asset_id

    def record_plan(self, episode_id: str, *, segment_count: int, plan_payload: dict[str, Any]) -> str:
        count = int(segment_count)
        if count < 1:
            raise ValueError("A serial episode must plan at least one video segment.")
        stored_plan_payload = _transform_json_paths(plan_payload, to_database=True)
        plan_sha = hashlib.sha256(_json(stored_plan_payload).encode("utf-8")).hexdigest()
        now = _now()
        with self._connection(write=True) as connection:
            episode = connection.execute(
                "SELECT * FROM episodes WHERE episode_id = ? AND is_current = 1", (episode_id,)
            ).fetchone()
            if episode is None:
                raise ValueError("Cannot plan an episode version that is no longer current.")
            existing_segments = connection.execute(
                "SELECT COUNT(*) AS row_count FROM segments WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            if existing_segments and int(existing_segments["row_count"]):
                raise ValueError("Episode plan is already persisted; start a new episode version to replan it.")
            goal_payload = stored_plan_payload.get("goal", {})
            duration = (
                float(goal_payload.get("duration_seconds") or episode["target_duration_seconds"])
                if isinstance(goal_payload, dict)
                else float(episode["target_duration_seconds"])
            )
            segment_duration = duration / count
            connection.execute(
                """UPDATE episodes SET plan_sha256 = ?, target_duration_seconds = ?,
                       status = 'planned', updated_at = ? WHERE episode_id = ?""",
                (plan_sha, round(duration), now, episode_id),
            )
            connection.execute(
                "INSERT INTO episode_plans(episode_id, plan_sha256, plan_json, created_at) VALUES (?, ?, ?, ?)",
                (episode_id, plan_sha, _json(stored_plan_payload), now),
            )
            connection.executemany(
                """INSERT INTO segments(
                       segment_id, episode_id, ordinal, target_duration_seconds, status,
                       created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (uuid.uuid4().hex, episode_id, ordinal, segment_duration, "planned", now, now)
                    for ordinal in range(1, count + 1)
                ],
            )
        return plan_sha

    def get_current_episode(self, series_id: str, episode_number: int) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT * FROM episodes WHERE series_id = ? AND episode_number = ? AND is_current = 1""",
                (str(series_id).strip(), int(episode_number)),
            ).fetchone()
            if row is None:
                raise ValueError("The requested current serial episode does not exist.")
            return dict(row)

    def get_plan_payload(self, episode_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            episode = connection.execute(
                "SELECT plan_sha256 FROM episodes WHERE episode_id = ? AND is_current = 1",
                (episode_id,),
            ).fetchone()
            if episode is None:
                raise ValueError("Cannot load a plan for a stale episode version.")
            row = connection.execute(
                "SELECT plan_sha256, plan_json FROM episode_plans WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
            if row is None:
                return None
            if row["plan_sha256"] != episode["plan_sha256"]:
                raise ValueError("The persisted serial plan no longer matches its episode checksum.")
            payload = json.loads(row["plan_json"])
            if not isinstance(payload, dict):
                raise ValueError("The persisted serial plan is not an object.")
            return payload

    def _assert_episode_ready_for_publication(
        self,
        connection: _MySQLSession,
        episode_id: str,
        topic: str,
        media: Path,
        media_sha: str,
    ) -> None:
        episode = connection.execute(
            """SELECT e.*, s.lifecycle_status FROM episodes e
               JOIN series s ON s.series_id = e.series_id
               WHERE e.episode_id = ? AND e.is_current = 1""",
            (episode_id,),
        ).fetchone()
        if episode is None:
            raise ValueError("Cannot publish a stale episode version.")
        if episode["status"] != "ready" or not episode["final_video_path"]:
            raise ValueError("Only a final-QA-passed ready episode can enter publication review.")
        if episode["lifecycle_status"] == "discarded":
            raise ValueError("A discarded series cannot start a publication attempt.")
        if episode["episode_topic"] != topic:
            raise ValueError("Publication topic differs from the topic bound to this episode.")
        if episode["final_video_path"] != str(media) or episode["final_video_sha256"] != media_sha:
            raise ValueError("Publication media differs from the current assembled episode video.")

    @staticmethod
    def _assert_publication_targets_unpublished(
        connection: _MySQLSession,
        episode_id: str,
        platforms: Sequence[str],
    ) -> None:
        successful_rows = connection.execute(
            """SELECT DISTINCT platform FROM episode_publications
               WHERE episode_id = ? AND status IN ('reported_success', 'unconfirmed')""",
            (episode_id,),
        ).fetchall()
        already_delivered = {str(row["platform"]) for row in successful_rows}
        duplicate_targets = [platform for platform in platforms if platform in already_delivered]
        if duplicate_targets:
            raise ValueError(
                "Platforms already delivered, or possibly delivered (unconfirmed), cannot be dispatched again: "
                + ", ".join(duplicate_targets)
            )

    def begin_publication_attempt(
        self,
        episode_id: str,
        *,
        platforms: Sequence[str],
        episode_topic: str,
        caption: str,
        hashtags: str,
        media_path: str | Path,
    ) -> dict[str, Any]:
        """Persist a pending Discord approval and one delivery row per target platform."""
        normalized_platforms = list(dict.fromkeys(str(value).strip() for value in platforms if str(value).strip()))
        if not normalized_platforms:
            raise ValueError("A serial publication attempt requires at least one platform.")
        topic = str(episode_topic or "").strip()
        if not topic:
            raise ValueError("A serial publication attempt requires an explicit episode topic.")
        media = _existing_file(media_path)
        if media.suffix.lower() != ".mp4":
            raise ValueError("Serial final publication requires the assembled MP4.")
        media_sha = _sha256(media)
        now = _now()
        with self._connection(write=True) as connection:
            self._assert_episode_ready_for_publication(
                connection,
                episode_id,
                topic,
                media,
                media_sha,
            )
            self._assert_publication_targets_unpublished(
                connection,
                episode_id,
                normalized_platforms,
            )
            attempt_row = connection.execute(
                "SELECT COALESCE(MAX(attempt_number), 0) AS attempt_number FROM episode_publications WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
            attempt_number = int(attempt_row["attempt_number"]) + 1
            connection.executemany(
                """INSERT INTO episode_publications(
                       publication_id, episode_id, attempt_number, platform, episode_topic,
                       caption, hashtags, media_path, media_sha256, status, started_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        uuid.uuid4().hex,
                        episode_id,
                        attempt_number,
                        platform,
                        topic,
                        str(caption or ""),
                        str(hashtags or ""),
                        str(media),
                        media_sha,
                        "review_pending",
                        now,
                    )
                    for platform in normalized_platforms
                ],
            )
        return {
            "episode_id": episode_id,
            "attempt_number": attempt_number,
            "platforms": normalized_platforms,
            "media_path": str(media),
            "media_sha256": media_sha,
        }

    def record_publication_review(
        self,
        episode_id: str,
        attempt_number: int,
        *,
        decision: str,
        review_session_id: str = "",
        caption: str | None = None,
        hashtags: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        normalized = str(decision or "").strip().lower()
        status_by_decision = {
            "accepted": "approved",
            "rejected": "review_rejected",
            "timeout": "review_timeout",
            "failed": "review_failed",
            "unavailable": "review_unavailable",
        }
        if normalized not in status_by_decision:
            raise ValueError(f"Unsupported publication review decision: {decision}")
        with self._connection(write=True) as connection:
            rows = connection.execute(
                "SELECT publication_id FROM episode_publications WHERE episode_id = ? AND attempt_number = ?",
                (episode_id, int(attempt_number)),
            ).fetchall()
            if not rows:
                raise ValueError("Serial publication attempt does not exist.")
            connection.execute(
                """UPDATE episode_publications SET status = ?, review_decision = ?,
                       review_session_id = ?, caption = COALESCE(?, caption),
                       hashtags = COALESCE(?, hashtags), receipt_json = ?
                   WHERE episode_id = ? AND attempt_number = ?""",
                (
                    status_by_decision[normalized],
                    normalized,
                    str(review_session_id or ""),
                    caption,
                    hashtags,
                    _json(details or {}),
                    episode_id,
                    int(attempt_number),
                ),
            )
            if normalized == "accepted":
                episode = connection.execute(
                    """SELECT e.*, s.story_state_json FROM episodes e
                       JOIN series s ON s.series_id = e.series_id
                       WHERE e.episode_id = ? AND e.is_current = 1""",
                    (episode_id,),
                ).fetchone()
                if episode is None or episode["status"] != "ready" or not episode["final_video_sha256"]:
                    raise ValueError("Only the current assembled episode can commit human-approved story state.")
                episode_context = _story_state_payload(episode["story_context_json"])
                state_text = str(episode_context.get("continuity_state_proposal") or "").strip()
                if not state_text:
                    state_text = str(episode["prompt"] or "").strip()
                if not state_text:
                    raise ValueError("The reviewed episode has no story state to carry forward.")
                now = _now()
                approved_state = {
                    "version": 1,
                    "episode_number": int(episode["episode_number"]),
                    "source_episode_id": str(episode_id),
                    "final_video_sha256": str(episode["final_video_sha256"]),
                    "approved_at": now,
                    "review_session_id": str(review_session_id or ""),
                    "reviewer": str((details or {}).get("reviewer") or ""),
                    "state_text": state_text,
                }
                connection.execute(
                    "UPDATE series SET story_state_json = ?, updated_at = ? WHERE series_id = ?",
                    (_json(approved_state), now, episode["series_id"]),
                )
                commit = episode_context.get("ledger_commit")
                if commit:
                    connection.execute(
                        "DELETE FROM series_episode_ledger WHERE episode_id = ?", (episode_id,)
                    )
                    connection.execute(
                        """INSERT INTO series_episode_ledger(
                               episode_id, series_id, episode_number, topic, summary,
                               next_goal, delta_json, created_at
                           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            episode_id,
                            episode["series_id"],
                            int(episode["episode_number"]),
                            commit["topic"],
                            commit["summary"],
                            commit["next_goal"],
                            _json(commit["delta"]),
                            now,
                        ),
                    )
                if is_final_episode(int(episode["episode_number"])):
                    connection.execute(
                        """UPDATE series SET lifecycle_status = 'completed', lifecycle_note = ?,
                               lifecycle_updated_at = ?, updated_at = ?
                           WHERE series_id = ? AND lifecycle_status = 'active'""",
                        (
                            f"Final episode {int(episode['episode_number'])} accepted; the series ends within five minutes.",
                            now,
                            now,
                            episode["series_id"],
                        ),
                    )

    def record_publication_dispatch(
        self,
        episode_id: str,
        attempt_number: int,
        *,
        results: dict[str, Any],
        receipts: dict[str, Any],
        errors: dict[str, Any],
        dispatch_status: str,
    ) -> None:
        now = _now()
        with self._connection(write=True) as connection:
            rows = connection.execute(
                "SELECT * FROM episode_publications WHERE episode_id = ? AND attempt_number = ?",
                (episode_id, int(attempt_number)),
            ).fetchall()
            if not rows:
                raise ValueError("Serial publication attempt does not exist.")
            updates: list[tuple[str, str, str, str]] = []
            for row in rows:
                if row["review_decision"] != "accepted":
                    raise ValueError("Social dispatch requires an accepted Discord publication review.")
                platform = str(row["platform"])
                succeeded = bool(results.get(platform, False))
                receipt = receipts.get(platform)
                error = errors.get(platform)
                if str(dispatch_status).lower() == "dry_run":
                    status = "dry_run"
                elif succeeded and isinstance(receipt, dict) and receipt:
                    status = "reported_success"
                elif succeeded:
                    status = "receipt_missing"
                    error = error or "provider reported success without a delivery receipt"
                elif isinstance(receipt, dict) and receipt.get("status") == "unconfirmed":
                    status = "unconfirmed"
                else:
                    status = "failed"
                updates.append(
                    (
                        str(row["publication_id"]),
                        status,
                        _json({"dispatch_status": dispatch_status, "receipt": receipt}),
                        str(error or ""),
                    )
                )
            status_cases = " ".join("WHEN ? THEN ?" for _ in updates)
            receipt_cases = " ".join("WHEN ? THEN ?" for _ in updates)
            error_cases = " ".join("WHEN ? THEN ?" for _ in updates)
            connection.execute(
                f"""UPDATE episode_publications
                    SET status = CASE publication_id {status_cases} ELSE status END,
                        receipt_json = CASE publication_id {receipt_cases} ELSE receipt_json END,
                        error = CASE publication_id {error_cases} ELSE error END,
                        finished_at = ?
                    WHERE episode_id = ? AND attempt_number = ?""",
                (
                    *(value for publication_id, status, _, _ in updates for value in (publication_id, status)),
                    *(value for publication_id, _, receipt_json, _ in updates for value in (publication_id, receipt_json)),
                    *(value for publication_id, _, _, error in updates for value in (publication_id, error)),
                    now,
                    episode_id,
                    int(attempt_number),
                ),
            )

    def get_episode_publications(self, episode_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            return connection.execute(
                "SELECT * FROM episode_publications WHERE episode_id = ? ORDER BY attempt_number, platform",
                (episode_id,),
            ).fetchall()

    def platforms_without_successful_receipt(
        self, episode_id: str, platforms: Sequence[str]
    ) -> list[str]:
        requested = list(dict.fromkeys(str(value).strip() for value in platforms if str(value).strip()))
        if not requested:
            return []
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT DISTINCT platform FROM episode_publications
                   WHERE episode_id = ? AND status IN ('reported_success', 'unconfirmed')""",
                (episode_id,),
            ).fetchall()
        delivered = {str(row["platform"]) for row in rows}
        return [platform for platform in requested if platform not in delivered]

    def assert_publication_media_current(
        self, episode_id: str, attempt_number: int
    ) -> dict[str, str]:
        """Require the approved publication attempt to still reference the ready episode bytes."""
        with self._connection() as connection:
            episode = connection.execute(
                """SELECT e.*, s.lifecycle_status FROM episodes e
                   JOIN series s ON s.series_id = e.series_id
                   WHERE e.episode_id = ? AND e.is_current = 1""",
                (episode_id,),
            ).fetchone()
            if episode is None or episode["status"] != "ready":
                raise ValueError("Only the current ready episode can be published.")
            if episode["lifecycle_status"] == "discarded":
                raise ValueError("A discarded series cannot be published.")
            rows = connection.execute(
                "SELECT * FROM episode_publications WHERE episode_id = ? AND attempt_number = ?",
                (episode_id, int(attempt_number)),
            ).fetchall()
            if not rows or any(
                row["status"] != "approved" or row["review_decision"] != "accepted"
                for row in rows
            ):
                raise ValueError("Social dispatch requires an approved publication attempt.")
            media = self._validate_asset(
                episode["final_video_path"], episode["final_video_sha256"]
            )
            digest = _sha256(media)
            if any(
                row["media_path"] != str(media) or row["media_sha256"] != digest
                for row in rows
            ):
                raise ValueError("The reviewed publication media no longer matches the ready episode SHA.")
            return {"path": str(media), "sha256": digest}

    @staticmethod
    def _has_current_accepted_render(segment: dict[str, Any]) -> bool:
        return bool(
            segment["status"] == "accepted"
            and segment["approved_render_id"]
            and segment["approved_render_id"] == segment["current_render_id"]
            and segment["render_status"] == "rendered"
            and segment["technical_status"] == "passed"
            and segment["human_decision"] == "accepted"
            and not segment["review_stale"]
            and segment["video_sha256"] == segment["output_sha256"]
            and segment["output_path"]
        )

    def _active_resume_tails(
        self,
        connection: _MySQLSession,
        episode_id: str,
        segments: Sequence[dict[str, Any]],
    ) -> dict[int, dict[str, Any]]:
        if not any(self._has_current_accepted_render(segment) for segment in segments):
            return {}
        tail_rows = connection.execute(
            """SELECT * FROM reference_assets
               WHERE episode_id = ? AND role IN ('segment_tail', 'episode_end')
                 AND status = 'active'
               ORDER BY segment_number, created_at DESC""",
            (episode_id,),
        ).fetchall()
        tails_by_segment: dict[int, dict[str, Any]] = {}
        for tail_row in tail_rows:
            tails_by_segment.setdefault(int(tail_row["segment_number"]), tail_row)
        return tails_by_segment

    def _restore_accepted_segment_outputs(
        self,
        segment: dict[str, Any],
        tails_by_segment: dict[int, dict[str, Any]],
        initial_node_outputs: dict[str, Any],
    ) -> None:
        generated_path = self._validate_asset(
            segment["generated_output_path"], segment["generated_output_sha256"]
        )
        path = self._validate_asset(segment["output_path"], segment["output_sha256"])
        ordinal = int(segment["ordinal"])
        review_payload = json.loads(segment["human_json"] or "{}")
        technical_payload = json.loads(segment["technical_json"] or "{}")
        initial_node_outputs[f"segment-video-{ordinal:02d}"] = {
            "video_path": str(generated_path),
            "final_video_path": str(generated_path),
            "saved_files": [str(generated_path)],
            "h3_mode": segment["h3_mode"],
            "workflow_name": segment["workflow_name"],
        }
        if ordinal == 1 and str(segment.get("h3_mode") or "").strip().lower() == "i2va":
            raw_conditioning = json.loads(segment.get("conditioning_json") or "{}")
            cond_items = raw_conditioning.get("conditioning") if isinstance(raw_conditioning, dict) else []
            first_cond = cond_items[0] if isinstance(cond_items, list) and cond_items and isinstance(cond_items[0], dict) else {}
            if first_cond.get("path") and first_cond.get("sha256"):
                opening_path = self._validate_asset(first_cond["path"], first_cond["sha256"])
                initial_node_outputs["opening-image-asset-check"] = {"ready": True}
                initial_node_outputs["opening-frame-prompt-variants"] = {"prompt_sets": []}
                initial_node_outputs["opening-keyframe"] = {"saved_files": [str(opening_path)]}
                initial_node_outputs["opening-frame-review"] = {
                    "human_decision": "accepted",
                    "selected_assets": [str(opening_path)],
                    "media_paths": [str(opening_path)],
                    "frame_path": str(opening_path),
                }
        if path != generated_path:
            initial_node_outputs[f"segment-trim-{ordinal:02d}"] = {
                "video_path": str(path),
                "final_video_path": str(path),
                "saved_files": [str(path)],
            }
        initial_node_outputs[f"segment-qa-{ordinal:02d}"] = technical_payload
        initial_node_outputs[f"segment-review-{ordinal:02d}"] = {
            **(review_payload if isinstance(review_payload, dict) else {}),
            "human_decision": "accepted",
            "video_path": str(path),
            "media_paths": [str(path)],
            "selected_assets": [str(path)],
        }
        tail = tails_by_segment.get(ordinal)
        if tail is None:
            return
        tail_path = self._validate_asset(tail["path"], tail["sha256"])
        if tail["source_render_id"] != segment["approved_render_id"]:
            raise ValueError("An accepted segment's saved tail belongs to another render version.")
        initial_node_outputs[f"segment-tail-{ordinal:02d}"] = {
            "frame_path": str(tail_path),
            "saved_files": [str(tail_path)],
        }

    def resume_episode(self, episode_id: str) -> dict[str, Any]:
        """Reopen a blocked or interrupted episode using only its contiguous, current accepted render prefix."""
        now = _now()
        initial_node_outputs: dict[str, Any] = {}
        with self._connection(write=True) as connection:
            episode = connection.execute(
                "SELECT * FROM episodes WHERE episode_id = ? AND is_current = 1",
                (episode_id,),
            ).fetchone()
            if episode is None or episode["status"] not in RESUMABLE_EPISODE_STATUSES:
                raise ValueError(
                    "Only the current blocked or interrupted serial episode can be resumed."
                )
            plan = connection.execute(
                "SELECT plan_sha256 FROM episode_plans WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
            if plan is None or plan["plan_sha256"] != episode["plan_sha256"]:
                raise ValueError("The blocked episode has no verified persisted execution plan.")
            segments = connection.execute(
                """SELECT s.*, r.generated_output_path, r.generated_output_sha256,
                          r.output_path, r.output_sha256, r.status AS render_status,
                          r.h3_mode, r.workflow_name, r.conditioning_json, rv.technical_status,
                          rv.technical_json, rv.human_decision, rv.human_json,
                          rv.video_sha256, rv.stale AS review_stale
                   FROM segments s
                   LEFT JOIN render_attempts r ON r.render_id = s.current_render_id
                   LEFT JOIN reviews rv ON rv.render_id = s.current_render_id
                   WHERE s.episode_id = ? ORDER BY s.ordinal""",
                (episode_id,),
            ).fetchall()
            if not segments:
                raise ValueError("The blocked episode has no persisted segments to resume.")
            story = json.loads(episode["story_json"] or "[]")
            story_is_complete = isinstance(story, list) and len(story) == len(segments)
            tails_by_segment = self._active_resume_tails(connection, episode_id, segments)

            revision = self._refused_story(connection, episode, segments, story) if story_is_complete else None
            # A refused film is rewritten from its first clip, so none of its accepted clips are reused.
            film_refused = revision is not None and revision["film"]

            accepted_prefix = 0
            gap_found = False
            for segment in segments:
                accepted = not film_refused and self._has_current_accepted_render(segment)
                if accepted and gap_found:
                    raise ValueError("Accepted segments cannot appear after an unapproved segment gap.")
                if not accepted:
                    gap_found = True
                    continue
                self._restore_accepted_segment_outputs(
                    segment,
                    tails_by_segment,
                    initial_node_outputs,
                )
                accepted_prefix += 1

            if accepted_prefix and not story_is_complete:
                raise ValueError("Accepted segments require their complete persisted story plan.")
            if story_is_complete and revision is None:
                initial_node_outputs["script-plan"] = {
                    "segments": story,
                    "segment_count": len(story),
                }
            connection.execute(
                "UPDATE episodes SET status = 'planned', error = '', updated_at = ? WHERE episode_id = ?",
                (now, episode_id),
            )
        return {
            "episode_id": episode_id,
            "completed_segment_count": accepted_prefix,
            "next_segment_number": accepted_prefix + 1,
            "initial_node_outputs": initial_node_outputs,
            "revision": revision,
        }

    @staticmethod
    def _refused_story(
        connection: _MySQLSession,
        episode: dict[str, Any],
        segments: Sequence[dict[str, Any]],
        story: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """The story the creator turned down, from which clip on, and why; None when nobody refused it.

        A timeout or a delivery failure is not a verdict, so it never costs the story.
        """
        for segment in segments:
            if segment["human_decision"] in {"rejected", "regeneration_requested"} and not segment["review_stale"]:
                return {
                    "segment_number": int(segment["ordinal"]),
                    "notes": _review_notes(segment["human_json"]),
                    "story": story,
                    "film": False,
                }
        if not episode["final_video_sha256"]:
            return None
        verdict = connection.execute(
            """SELECT review_decision, receipt_json FROM episode_publications
               WHERE episode_id = ? AND media_sha256 = ? ORDER BY attempt_number DESC LIMIT 1""",
            (episode["episode_id"], episode["final_video_sha256"]),
        ).fetchone()
        if verdict is None or verdict["review_decision"] != "rejected":
            return None
        return {
            "segment_number": 1,
            "notes": _review_notes(verdict["receipt_json"]),
            "story": story,
            "film": True,
        }

    def record_story(self, episode_id: str, segments: Sequence[dict[str, Any]]) -> None:
        now = _now()
        story = [dict(item) for item in segments]
        with self._connection(write=True) as connection:
            rows = connection.execute(
                "SELECT * FROM segments WHERE episode_id = ? ORDER BY ordinal",
                (episode_id,),
            ).fetchall()
            if len(rows) != len(story):
                raise ValueError("Story plan segment count differs from the persisted episode plan.")
            # A clip filmed from a beat that has since been rewritten no longer belongs to the episode.
            rewritten = next(
                (
                    row
                    for row, item in zip(rows, story, strict=True)
                    if row["current_render_id"] and json.loads(row["story_json"] or "{}") != item
                ),
                None,
            )
            if rewritten is not None:
                episode = connection.execute(
                    "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
                ).fetchone()
                self._invalidate_after_segment(connection, episode, rewritten)
            if story:
                story_cases = " ".join("WHEN ? THEN ?" for _ in story)
                story_parameters: list[Any] = []
                for row, item in zip(rows, story, strict=True):
                    story_parameters.extend((int(row["ordinal"]), _json(item)))
                story_parameters.extend((now, episode_id))
                connection.execute(
                    f"""UPDATE segments SET story_json = CASE ordinal {story_cases}
                           ELSE story_json END, updated_at = ? WHERE episode_id = ?""",
                    story_parameters,
                )
            connection.execute(
                "UPDATE episodes SET story_json = ?, updated_at = ? WHERE episode_id = ?",
                (_json(story), now, episode_id),
            )

    def _episode_and_segment(
        self, connection: _MySQLSession, episode_id: str, segment_number: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        episode = connection.execute(
            "SELECT * FROM episodes WHERE episode_id = ? AND is_current = 1", (episode_id,)
        ).fetchone()
        segment = connection.execute(
            "SELECT * FROM segments WHERE episode_id = ? AND ordinal = ?",
            (episode_id, int(segment_number)),
        ).fetchone()
        if episode is None or segment is None:
            raise ValueError("Serial episode or segment is not current and persisted.")
        return episode, segment

    def _expected_episode_references(
        self, connection: _MySQLSession, episode: dict[str, Any]
    ) -> list[dict[str, Any]]:
        rows = connection.execute(
            """SELECT * FROM reference_assets
               WHERE series_id = ? AND status = 'active' AND (
                   (episode_id IS NULL AND role = 'character_identity') OR
                   (episode_id = ? AND role IN ('episode_opening', 'companion_identity'))
               )""",
            (episode["series_id"], episode["episode_id"]),
        ).fetchall()
        # Same order as the manifest that feeds Ref2VA: prior ending frame, protagonist
        # images, then recurring characters, each group sorted by path.
        rank = {"episode_opening": 0, "character_identity": 1, "companion_identity": 2}
        return sorted(rows, key=lambda row: (rank[row["role"]], row["path"]))

    def _verify_reference_bundle(
        self,
        connection: _MySQLSession,
        episode: dict[str, Any],
        conditioning_paths: Sequence[str | Path],
    ) -> list[dict[str, str]]:
        expected = self._expected_episode_references(connection, episode)
        if not expected:
            raise ValueError("Ref2VA has no registered series identity references.")
        if len(expected) > self.REFERENCE_BUNDLE_LIMIT:
            raise ValueError("Ref2VA reference bundle exceeds the configured four-image workflow limit.")
        bound: list[dict[str, str]] = []
        for item in expected:
            path = self._validate_asset(item["path"], item["sha256"])
            bound.append({"path": str(path), "sha256": item["sha256"], "role": item["role"]})
        supplied = [_existing_file(path) for path in conditioning_paths]
        if [str(path) for path in supplied] != [item["path"] for item in bound]:
            raise ValueError("Ref2VA inputs do not match the current episode's approved reference bundle.")
        return bound

    def _verify_prior_tail(
        self,
        connection: _MySQLSession,
        episode: dict[str, Any],
        segment_number: int,
        conditioning_paths: Sequence[str | Path],
    ) -> tuple[dict[str, str], str]:
        if segment_number <= 1:
            raise ValueError("Serial I2VA continuation is only valid after the first segment.")
        previous = connection.execute(
            "SELECT * FROM segments WHERE episode_id = ? AND ordinal = ?",
            (episode["episode_id"], segment_number - 1),
        ).fetchone()
        if previous is None or not previous["approved_render_id"]:
            raise ValueError("The immediately preceding segment has no accepted render version.")
        review = connection.execute(
            """SELECT * FROM reviews WHERE render_id = ? AND stale = 0
               AND technical_status = 'passed' AND human_decision = 'accepted'""",
            (previous["approved_render_id"],),
        ).fetchone()
        render = connection.execute(
            "SELECT * FROM render_attempts WHERE render_id = ? AND status = 'rendered'",
            (previous["approved_render_id"],),
        ).fetchone()
        tail = connection.execute(
            """SELECT * FROM reference_assets WHERE episode_id = ? AND segment_number = ?
               AND role = 'segment_tail' AND status = 'active'
               ORDER BY created_at DESC LIMIT 1""",
            (episode["episode_id"], segment_number - 1),
        ).fetchone()
        if review is None or render is None or tail is None:
            raise ValueError("The prior segment lacks current QA, acceptance, or an extracted tail frame.")
        self._validate_asset(render["output_path"], render["output_sha256"])
        if (
            previous["status"] != "accepted"
            or previous["current_render_id"] != previous["approved_render_id"]
        ):
            raise ValueError("The prior segment is no longer the current accepted render.")
        if review["video_sha256"] != render["output_sha256"]:
            raise ValueError("The prior segment review is bound to a different video version.")
        frame = self._validate_asset(tail["path"], tail["sha256"])
        if tail["source_render_id"] != render["render_id"]:
            raise ValueError("The prior segment tail was extracted from an obsolete render version.")
        supplied = [_existing_file(path) for path in conditioning_paths]
        if [str(path) for path in supplied] != [str(frame)]:
            raise ValueError("I2VA must use only the immediately preceding accepted segment's actual tail frame.")
        return {"path": str(frame), "sha256": tail["sha256"], "role": "segment_tail"}, str(render["render_id"])

    def _stale_series_episode_trees(
        self, connection: _MySQLSession, series_id: str
    ) -> None:
        first_current = connection.execute(
            """SELECT MIN(episode_number) AS first_episode FROM episodes
               WHERE series_id = ? AND is_current = 1""",
            (series_id,),
        ).fetchone()
        if first_current is not None and first_current["first_episode"] is not None:
            self._stale_episode_tree(connection, series_id, int(first_current["first_episode"]))

    def _stale_episode_tree(
        self, connection: _MySQLSession, series_id: str, from_episode_number: int
    ) -> None:
        episode_rows = connection.execute(
            """SELECT episode_id FROM episodes WHERE series_id = ? AND episode_number >= ? AND is_current = 1""",
            (series_id, int(from_episode_number)),
        ).fetchall()
        episode_ids = [row["episode_id"] for row in episode_rows]
        if not episode_ids:
            return
        placeholders = ", ".join("?" for _ in episode_ids)
        episode_parameters = tuple(episode_ids)
        now = _now()
        connection.execute(
            f"""UPDATE reviews SET stale = 1, updated_at = ?
                WHERE segment_id IN (
                    SELECT segment_id FROM segments WHERE episode_id IN ({placeholders})
                )""",
            (now, *episode_parameters),
        )
        connection.execute(
            f"""UPDATE segments SET status = 'stale', approved_render_id = NULL,
                   tail_asset_id = NULL, updated_at = ?
               WHERE episode_id IN ({placeholders})""",
            (now, *episode_parameters),
        )
        connection.execute(
            f"UPDATE reference_assets SET status = 'stale' WHERE episode_id IN ({placeholders})",
            episode_parameters,
        )
        connection.execute(
            f"""UPDATE episodes SET is_current = 0, status = 'stale', final_video_path = '',
                   final_video_sha256 = '', updated_at = ?
               WHERE episode_id IN ({placeholders})""",
            (now, *episode_parameters),
        )
        connection.execute(
            f"""UPDATE render_attempts SET status = 'superseded'
               WHERE render_id IN (
                   SELECT current_render_id FROM segments WHERE episode_id IN ({placeholders})
               ) AND status IN ('running', 'rendered')""",
            episode_parameters,
        )

    def _invalidate_after_segment(
        self,
        connection: _MySQLSession,
        episode: dict[str, Any],
        segment: dict[str, Any],
    ) -> None:
        now = _now()
        episode_id = str(episode["episode_id"])
        ordinal = int(segment["ordinal"])
        connection.execute(
            """UPDATE reviews SET stale = 1, updated_at = ?
               WHERE segment_id IN (
                   SELECT segment_id FROM segments WHERE episode_id = ? AND ordinal >= ?
               )""",
            (now, episode_id, ordinal),
        )
        connection.execute(
            """UPDATE reference_assets SET status = 'stale'
               WHERE episode_id = ? AND segment_number >= ?""",
            (episode_id, ordinal),
        )
        connection.execute(
            """UPDATE render_attempts SET status = 'superseded'
               WHERE render_id IN (
                   SELECT current_render_id FROM segments WHERE episode_id = ? AND ordinal >= ?
               ) AND status IN ('running', 'rendered')""",
            (episode_id, ordinal),
        )
        connection.execute(
            """UPDATE segments SET status = 'stale', approved_render_id = NULL, tail_asset_id = NULL, updated_at = ?
               WHERE episode_id = ? AND ordinal > ?""",
            (now, episode_id, ordinal),
        )
        connection.execute(
            "UPDATE segments SET status = 'rendering', approved_render_id = NULL, tail_asset_id = NULL, updated_at = ? WHERE segment_id = ?",
            (now, segment["segment_id"]),
        )
        connection.execute(
            "UPDATE episodes SET status = 'rendering', final_video_path = '', final_video_sha256 = '', error = '', updated_at = ? WHERE episode_id = ?",
            (now, episode_id),
        )
        self._stale_episode_tree(connection, episode["series_id"], int(episode["episode_number"]) + 1)

    def begin_render(
        self,
        episode_id: str,
        segment_number: int,
        *,
        workflow_name: str,
        h3_mode: str,
        conditioning_paths: Sequence[str | Path],
        render_inputs: dict[str, Any] | None = None,
    ) -> str:
        mode = str(h3_mode or "").strip().lower()
        with self._connection(write=True) as connection:
            episode, segment = self._episode_and_segment(connection, episode_id, segment_number)
            if mode == "ref2va" and int(segment_number) == 1:
                conditioning = self._verify_reference_bundle(connection, episode, conditioning_paths)
                source_render_id = ""
            elif mode == "i2va" and int(segment_number) == 1:
                supplied = [_existing_file(path) for path in conditioning_paths]
                if len(supplied) != 1:
                    raise ValueError("Serial I2VA opening segment requires exactly one approved opening keyframe.")
                opening_file = supplied[0]
                conditioning = [
                    {
                        "path": str(opening_file),
                        "sha256": _sha256(opening_file),
                        "role": "episode_opening_keyframe",
                    }
                ]
                source_render_id = ""
            elif mode == "i2va" and int(segment_number) > 1:
                tail, source_render_id = self._verify_prior_tail(
                    connection, episode, int(segment_number), conditioning_paths
                )
                conditioning = [tail]
            else:
                raise ValueError(
                    "Serial H3 requires Ref2VA or opening-keyframe I2VA for the first segment and I2VA for every continuation."
                )

            self._invalidate_after_segment(connection, episode, segment)
            attempt_count = connection.execute(
                "SELECT COUNT(*) AS row_count FROM render_attempts WHERE segment_id = ?",
                (segment["segment_id"],),
            ).fetchone()
            attempt_number = int(attempt_count["row_count"] if attempt_count else 0) + 1
            attempt_id = uuid.uuid4().hex
            input_record = {
                "workflow_name": str(workflow_name),
                "h3_mode": mode,
                "conditioning": conditioning,
                "source_render_id": source_render_id,
                "render_inputs": dict(render_inputs or {}),
            }
            stored_input_record = _transform_json_paths(input_record, to_database=True)
            input_sha = hashlib.sha256(_json(stored_input_record).encode("utf-8")).hexdigest()
            connection.execute(
                """INSERT INTO render_attempts(
                       render_id, segment_id, attempt_number, status, workflow_name,
                       h3_mode, conditioning_json, input_sha256, started_at
                   ) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?)""",
                (
                    attempt_id,
                    segment["segment_id"],
                    attempt_number,
                    str(workflow_name),
                    mode,
                    _json(stored_input_record),
                    input_sha,
                    _now(),
                ),
            )
            connection.execute(
                "UPDATE segments SET current_render_id = ?, updated_at = ? WHERE segment_id = ?",
                (attempt_id, _now(), segment["segment_id"]),
            )
        return attempt_id

    def complete_render(self, render_id: str, video_path: str | Path) -> dict[str, str]:
        path = _existing_file(video_path)
        if path.suffix.lower() != ".mp4":
            raise ValueError("Every serial segment render must be a generated MP4 video.")
        from agentic.tools.comfyui.h3 import probe_video

        probe_video(path)
        digest = _sha256(path)
        now = _now()
        with self._connection(write=True) as connection:
            attempt = connection.execute(
                "SELECT * FROM render_attempts WHERE render_id = ?", (render_id,)
            ).fetchone()
            if attempt is None or attempt["status"] != "running":
                raise ValueError("Render attempt is not active.")
            segment = connection.execute(
                "SELECT * FROM segments WHERE segment_id = ?", (attempt["segment_id"],)
            ).fetchone()
            if segment is None or segment["current_render_id"] != render_id:
                raise ValueError("Render attempt was superseded before its video was recorded.")
            connection.execute(
                """UPDATE render_attempts SET status = 'rendered', output_path = ?, output_sha256 = ?,
                       finished_at = ?, generated_output_path = ?, generated_output_sha256 = ?
                   WHERE render_id = ?""",
                (str(path), digest, now, str(path), digest, render_id),
            )
            connection.execute(
                "UPDATE segments SET status = 'rendered', updated_at = ? WHERE segment_id = ?",
                (now, segment["segment_id"]),
            )
        return {"path": str(path), "sha256": digest}

    def bind_delivered_video(
        self, episode_id: str, segment_number: int, video_path: str | Path
    ) -> dict[str, str]:
        """Bind a duration-normalized MP4 while retaining the original H3 render."""
        path = _existing_file(video_path)
        if path.suffix.lower() != ".mp4":
            raise ValueError("A delivered serial segment must be an MP4 video.")
        from agentic.tools.comfyui.h3 import probe_video

        probe_video(path)
        digest = _sha256(path)
        now = _now()
        with self._connection(write=True) as connection:
            _, segment, render = self._current_render(connection, episode_id, segment_number)
            if render["status"] != "rendered" or not render["generated_output_path"]:
                raise ValueError("A delivered segment must descend from the current completed H3 render.")
            self._validate_asset(render["generated_output_path"], render["generated_output_sha256"])
            connection.execute(
                "UPDATE render_attempts SET output_path = ?, output_sha256 = ? WHERE render_id = ?",
                (str(path), digest, render["render_id"]),
            )
            connection.execute(
                "UPDATE segments SET updated_at = ? WHERE segment_id = ?",
                (now, segment["segment_id"]),
            )
        return {"path": str(path), "sha256": digest}

    def fail_render(self, render_id: str, error: str) -> None:
        now = _now()
        with self._connection(write=True) as connection:
            attempt = connection.execute(
                "SELECT * FROM render_attempts WHERE render_id = ?", (render_id,)
            ).fetchone()
            if attempt is None or attempt["status"] != "running":
                return
            connection.execute(
                "UPDATE render_attempts SET status = 'failed', error = ?, finished_at = ? WHERE render_id = ?",
                (str(error), now, render_id),
            )
            connection.execute(
                "UPDATE segments SET status = 'failed', updated_at = ? WHERE segment_id = ? AND current_render_id = ?",
                (now, attempt["segment_id"], render_id),
            )
            connection.execute(
                "UPDATE episodes SET status = 'failed', error = ?, updated_at = ? WHERE episode_id = (SELECT episode_id FROM segments WHERE segment_id = ?)",
                (str(error), now, attempt["segment_id"]),
            )

    def _current_render(
        self, connection: _MySQLSession, episode_id: str, segment_number: int
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        episode, segment = self._episode_and_segment(connection, episode_id, segment_number)
        if not segment["current_render_id"]:
            raise ValueError("Segment has no current render attempt.")
        render = connection.execute(
            "SELECT * FROM render_attempts WHERE render_id = ?", (segment["current_render_id"],)
        ).fetchone()
        if render is None:
            raise ValueError("Segment current render attempt is missing.")
        return episode, segment, render

    def record_technical_qa(
        self,
        episode_id: str,
        segment_number: int,
        video_path: str | Path,
        passed: bool,
        report: dict[str, Any],
    ) -> None:
        path = _existing_file(video_path)
        digest = _sha256(path)
        now = _now()
        with self._connection(write=True) as connection:
            episode, segment, render = self._current_render(connection, episode_id, segment_number)
            if render["status"] != "rendered" or render["output_path"] != str(path) or render["output_sha256"] != digest:
                raise ValueError("Technical QA does not match the segment's current rendered video SHA.")
            review_id = uuid.uuid4().hex
            connection.execute(
                """INSERT INTO reviews(
                       review_id, segment_id, render_id, video_sha256, technical_status,
                       technical_json, human_decision, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                   ON DUPLICATE KEY UPDATE
                       video_sha256 = VALUES(video_sha256),
                       technical_status = VALUES(technical_status),
                       technical_json = VALUES(technical_json),
                       human_decision = 'pending', human_json = '{}', stale = 0,
                       updated_at = VALUES(updated_at)""",
                (
                    review_id,
                    segment["segment_id"],
                    render["render_id"],
                    digest,
                    "passed" if passed else "failed",
                    _json(report),
                    now,
                    now,
                ),
            )
            connection.execute(
                "UPDATE segments SET status = ?, updated_at = ? WHERE segment_id = ?",
                ("review_pending" if passed else "qa_failed", now, segment["segment_id"]),
            )
            if not passed:
                connection.execute(
                    "UPDATE episodes SET status = 'qa_failed', error = 'segment technical QA failed', updated_at = ? WHERE episode_id = ?",
                    (now, episode["episode_id"]),
                )

    def record_review(
        self,
        episode_id: str,
        segment_number: int,
        decision: str,
        reviewed_path: str | Path | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        normalized = str(decision or "").strip().lower()
        if normalized not in {"accepted", "rejected", "timeout", "unavailable", "regeneration_requested", "failed"}:
            raise ValueError(f"Unsupported serial review decision: {decision}")
        now = _now()
        with self._connection(write=True) as connection:
            episode, segment, render = self._current_render(connection, episode_id, segment_number)
            review = connection.execute(
                "SELECT * FROM reviews WHERE render_id = ? AND stale = 0", (render["render_id"],)
            ).fetchone()
            if review is None or review["technical_status"] != "passed":
                raise ValueError("Human review cannot accept or reject a video before technical QA passes.")
            actual_video = _existing_file(render["output_path"])
            if review["video_sha256"] != render["output_sha256"]:
                raise ValueError("Human review is bound to a different video SHA.")
            if normalized == "accepted" and reviewed_path is None:
                raise ValueError("An accepted review must identify the reviewed MP4 path.")
            if reviewed_path is not None:
                candidate = _existing_file(reviewed_path)
                if candidate != actual_video:
                    raise ValueError("Human review identified a different video version.")
            actual_video = self._validate_asset(str(actual_video), render["output_sha256"])
            connection.execute(
                "UPDATE reviews SET human_decision = ?, human_json = ?, updated_at = ? WHERE review_id = ?",
                (normalized, _json(details or {}), now, review["review_id"]),
            )
            if normalized == "accepted":
                connection.execute(
                    "UPDATE segments SET status = 'accepted', approved_render_id = ?, updated_at = ? WHERE segment_id = ?",
                    (render["render_id"], now, segment["segment_id"]),
                )
            else:
                connection.execute(
                    "UPDATE segments SET status = ?, approved_render_id = NULL, updated_at = ? WHERE segment_id = ?",
                    ("rejected" if normalized == "rejected" else "blocked", now, segment["segment_id"]),
                )
                connection.execute(
                    "UPDATE episodes SET status = 'blocked', error = ?, updated_at = ? WHERE episode_id = ?",
                    (f"segment human review {normalized}", now, episode["episode_id"]),
                )
        return {
            "decision": normalized,
            "video_path": str(actual_video),
            "video_sha256": str(render["output_sha256"]),
        }

    def assert_can_continue(
        self, episode_id: str, segment_number: int, video_path: str | Path
    ) -> dict[str, str]:
        path = _existing_file(video_path)
        digest = _sha256(path)
        with self._connection() as connection:
            _, segment, render = self._current_render(connection, episode_id, segment_number)
            review = connection.execute(
                """SELECT * FROM reviews WHERE render_id = ? AND stale = 0
                   AND technical_status = 'passed' AND human_decision = 'accepted'""",
                (render["render_id"],),
            ).fetchone()
            if (
                segment["status"] != "accepted"
                or segment["approved_render_id"] != render["render_id"]
                or render["status"] != "rendered"
                or render["output_path"] != str(path)
                or render["output_sha256"] != digest
                or review is None
                or review["video_sha256"] != digest
            ):
                raise ValueError("Only the current QA-passed, human-accepted video SHA can continue.")
            return {"render_id": render["render_id"], "path": str(path), "sha256": digest}

    def record_tail(
        self,
        episode_id: str,
        segment_number: int,
        source_video_path: str | Path,
        tail_path: str | Path,
        *,
        episode_end: bool = False,
    ) -> dict[str, str]:
        approved = self.assert_can_continue(episode_id, segment_number, source_video_path)
        frame = _existing_file(tail_path)
        if frame.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("A serial continuation tail must be an extracted image frame.")
        digest = _sha256(frame)
        role = "episode_end" if episode_end else "segment_tail"
        now = _now()
        with self._connection(write=True) as connection:
            episode, segment, render = self._current_render(connection, episode_id, segment_number)
            if render["render_id"] != approved["render_id"] or render["output_sha256"] != approved["sha256"]:
                raise ValueError("The approved segment changed before its tail frame was registered.")
            connection.execute(
                """UPDATE reference_assets SET status = 'stale'
                   WHERE episode_id = ? AND segment_number = ? AND role IN ('segment_tail', 'episode_end')""",
                (episode_id, int(segment_number)),
            )
            asset_id = self._insert_reference(
                connection,
                series_id=episode["series_id"],
                episode_id=episode_id,
                segment_number=int(segment_number),
                role=role,
                source_render_id=render["render_id"],
                path=str(frame),
                sha256=digest,
                now=now,
            )
            connection.execute(
                "UPDATE segments SET tail_asset_id = ?, updated_at = ? WHERE segment_id = ?",
                (asset_id, now, segment["segment_id"]),
            )
        return {"asset_id": asset_id, "path": str(frame), "sha256": digest, "source_render_id": approved["render_id"]}

    def complete_episode(
        self, episode_id: str, run_status: str, final_video_path: str | Path | None
    ) -> dict[str, Any]:
        if str(run_status).lower() != "success":
            self.fail_episode(episode_id, f"workflow finished with status {run_status}")
            raise ValueError("Serial episode is not ready because its workflow did not succeed.")
        if final_video_path is None:
            self.fail_episode(episode_id, "workflow did not expose its assembled MP4")
            raise ValueError("Serial episode has no assembled video artifact.")
        final_path = _existing_file(final_video_path)
        if final_path.suffix.lower() != ".mp4":
            self.fail_episode(episode_id, "assembled output was not an MP4 video")
            raise ValueError("Serial episode delivery must be a video MP4.")
        from agentic.tools.comfyui.h3 import probe_video

        probe_video(final_path)
        digest = _sha256(final_path)
        now = _now()
        with self._connection(write=True) as connection:
            episode = connection.execute(
                "SELECT * FROM episodes WHERE episode_id = ? AND is_current = 1", (episode_id,)
            ).fetchone()
            if episode is None:
                raise ValueError("Cannot finalize a stale episode version.")
            segments = connection.execute(
                """SELECT s.*, r.output_path, r.output_sha256,
                          rv.render_id AS reviewed_render_id, rv.stale AS review_stale,
                          rv.video_sha256 AS reviewed_video_sha256,
                          rv.technical_status AS review_technical_status,
                          rv.human_decision AS review_human_decision
                   FROM segments s LEFT JOIN render_attempts r ON r.render_id = s.approved_render_id
                   LEFT JOIN reviews rv ON rv.render_id = s.approved_render_id
                   WHERE s.episode_id = ? ORDER BY s.ordinal""",
                (episode_id,),
            ).fetchall()
            if not segments or any(
                row["status"] != "accepted"
                or not row["approved_render_id"]
                or row["approved_render_id"] != row["current_render_id"]
                or not row["output_path"]
                or Path(row["output_path"]).suffix.lower() != ".mp4"
                for row in segments
            ):
                raise ValueError("Episode assembly requires every current segment to be an accepted MP4.")
            for row in segments:
                self._validate_asset(row["output_path"], row["output_sha256"])
                if (
                    row["reviewed_render_id"] is None
                    or row["review_stale"]
                    or row["reviewed_video_sha256"] != row["output_sha256"]
                    or row["review_technical_status"] != "passed"
                    or row["review_human_decision"] != "accepted"
                ):
                    raise ValueError("Episode assembly found a missing or stale segment review.")
            terminal = segments[-1]
            tail = connection.execute(
                """SELECT 1 FROM reference_assets WHERE episode_id = ? AND segment_number = ?
                   AND role = 'episode_end' AND source_render_id = ? AND status = 'active'""",
                (episode_id, terminal["ordinal"], terminal["approved_render_id"]),
            ).fetchone()
            if tail is None:
                raise ValueError("Episode assembly requires the accepted final segment's current extracted tail frame.")
            connection.execute(
                """UPDATE episodes SET status = 'ready', final_video_path = ?, final_video_sha256 = ?,
                       error = '', updated_at = ? WHERE episode_id = ?""",
                (str(final_path), digest, now, episode_id),
            )
        return {"episode_id": episode_id, "status": "ready", "final_video_path": str(final_path), "final_video_sha256": digest}

    def fail_episode(self, episode_id: str, error: str) -> None:
        with self._connection(write=True) as connection:
            connection.execute(
                "UPDATE episodes SET status = 'blocked', error = ?, updated_at = ? WHERE episode_id = ? AND is_current = 1",
                (str(error), _now(), episode_id),
            )

    def get_segment(self, episode_id: str, segment_number: int) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM segments WHERE episode_id = ? AND ordinal = ?",
                (episode_id, int(segment_number)),
            ).fetchone()
            if row is None:
                raise ValueError("Serial segment does not exist.")
            return dict(row)

    def get_episode(self, episode_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            if row is None:
                raise ValueError("Serial episode does not exist.")
            return dict(row)


def _review_notes(details_json: Any) -> str:
    details = json.loads(details_json or "{}")
    return str(details.get("review_notes") or "").strip() if isinstance(details, dict) else ""


def store_from_constraints(constraints: dict[str, Any]) -> SerialVideoStore | None:
    if not bool(constraints.get("serial_mode")):
        return None
    database_name = str(constraints.get("serial_database_name") or "").strip()
    if not database_name:
        raise ValueError("Serial mode is missing its persistent MySQL database name.")
    return SerialVideoStore(database_name)
