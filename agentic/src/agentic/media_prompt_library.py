"""The template library media prompt draws from: the MySQL tables AIMediaPrompt fills when a person accepts a template.

AIMediaPrompt owns the tables (`prompt_templates`, `prompt_template_pictures`); this module only reads them. They are read on
every run, so a template accepted there can be drawn by the next run.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pymysql
from pymysql.cursors import DictCursor

DATABASE_ENV = "media_prompt_mysql_database"
DEFAULT_DATABASE = "aimediaprompt"
_ANY_SLOT = re.compile(r"<([a-z][a-z0-9_]*)>")


@dataclass(frozen=True, slots=True)
class PublishedPicture:
    """A picture a person approved for a template, with the words that filled the slots for it."""

    template_id: str
    file: str
    fills: tuple[str, ...]
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MediaTemplate:
    """One template cut at its slots: parts are the fixed texts, order says which slot stands between two of them."""

    template_id: str
    source: str
    is_film: bool  # written as a film over time, not as one picture
    parts: tuple[str, ...]
    slots: tuple[str, ...]  # what goes into each slot, in plain words
    order: tuple[int, ...]
    examples: tuple[tuple[str, ...], ...] = ()
    motion: str = ""
    pictures: tuple[PublishedPicture, ...] = ()

    def text(self, fills: list[str] | tuple[str, ...]) -> str:
        """The template in its own words with every slot filled."""
        pieces = [self.parts[0]]
        for slot, part in zip(self.order, self.parts[1:], strict=True):
            pieces += [fills[slot], part]
        return " ".join("".join(pieces).split())

    @property
    def fixed_text(self) -> str:
        return " ".join(self.parts)


@contextmanager
def _cursor() -> Iterator[DictCursor]:
    login = {key: os.getenv(f"mysql_{key}", "").strip() for key in ("host", "user", "password")}
    if not all(login.values()):
        raise RuntimeError("The template library needs mysql_host, mysql_user and mysql_password in media_overload.env")
    database = os.getenv(DATABASE_ENV) or DEFAULT_DATABASE
    try:
        connection = pymysql.connect(
            **login, port=int(os.getenv("mysql_port") or 3306), database=database, charset="utf8mb4", cursorclass=DictCursor,
            connect_timeout=5, read_timeout=30,
        )
        try:
            with connection.cursor() as cursor:
                yield cursor
        finally:
            connection.close()
    except pymysql.MySQLError as exc:
        raise RuntimeError(f"The template library in {DATABASE_ENV}={database} could not be read: {exc}") from exc


def _template(row: dict[str, Any], pictures: list[dict[str, Any]]) -> MediaTemplate:
    slots = json.loads(row["slots"])
    names = [slot["name"] for slot in slots]
    bits = re.split(f"<({'|'.join(map(re.escape, names))})>", row["template"])

    def in_order(fills: str | dict[str, str]) -> tuple[str, ...]:
        values = json.loads(fills) if isinstance(fills, str) else fills
        return tuple(values[name] for name in names)

    return MediaTemplate(
        template_id=row["template_id"],
        source=row["source"],
        is_film=bool(row["is_film"]),
        parts=tuple(bits[::2]),
        slots=tuple(slot["hint"] for slot in slots),
        order=tuple(names.index(name) for name in bits[1::2]),
        examples=tuple(map(in_order, json.loads(row["examples"]))),
        motion=_ANY_SLOT.sub(lambda slot: slot[1].replace("_", " "), row["motion_template"] or ""),
        pictures=tuple(
            PublishedPicture(row["template_id"], picture["file"], in_order(picture["fills"]), picture["width"], picture["height"])
            for picture in pictures
        ),
    )


def load_templates() -> list[MediaTemplate]:
    """Every template that can be drawn right now."""
    with _cursor() as cursor:
        cursor.execute(
            "SELECT template_id, source, is_film, template, slots, examples, motion_template FROM prompt_templates ORDER BY template_id"
        )
        rows = cursor.fetchall()
        cursor.execute("SELECT template_id, file, fills, width, height FROM prompt_template_pictures ORDER BY template_id, file")
        pictures: dict[str, list[dict[str, Any]]] = {}
        for picture in cursor.fetchall():
            pictures.setdefault(picture["template_id"], []).append(picture)
    if not rows:
        raise RuntimeError(f"The template library in {DATABASE_ENV} holds no template: accept one in AIMediaPrompt first")
    return [_template(row, pictures.get(row["template_id"], [])) for row in rows]


def load_picture(picture: PublishedPicture) -> bytes:
    with _cursor() as cursor:
        cursor.execute(
            "SELECT image FROM prompt_template_pictures WHERE template_id = %s AND file = %s", (picture.template_id, picture.file)
        )
        row = cursor.fetchone()
    if row is None:
        raise RuntimeError(f"The picture {picture.file} of {picture.template_id} is no longer in the template library")
    return row["image"]
