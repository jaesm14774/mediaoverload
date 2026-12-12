"""The English prompt as the last image of a carousel, so the caption can open in Chinese."""

from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CARD_SIZE = (1080, 1350)  # Facebook's 4:5 portrait feed size
_MARGIN = 72
_TITLE = "PROMPT TEMPLATE"


def render_prompt_card(prompt: str, out_path: str | Path, *, font_size: int = 34) -> Path:
    """Draw the whole prompt on one card; refuse a prompt that would not fit legibly."""
    prompt = " ".join(str(prompt or "").split())
    if not prompt:
        raise ValueError("prompt is empty")
    image = Image.new("RGB", CARD_SIZE, (18, 18, 24))
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=font_size + 10)
    body_font = ImageFont.load_default(size=font_size)
    draw.text((_MARGIN, _MARGIN), _TITLE, font=title_font, fill=(255, 196, 0))

    average = draw.textlength("abcdefghijklmnopqrstuvwxyz", font=body_font) / 26
    width_chars = max(20, int((CARD_SIZE[0] - 2 * _MARGIN) / average))
    lines = textwrap.wrap(prompt, width=width_chars)
    line_height = int(font_size * 1.35)
    top = _MARGIN + int((font_size + 10) * 2)
    if top + line_height * len(lines) > CARD_SIZE[1] - _MARGIN:
        raise ValueError("prompt is too long for one card; shorten it or split the template")
    for index, line in enumerate(lines):
        draw.text((_MARGIN, top + index * line_height), line, font=body_font, fill=(235, 235, 240))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, format="PNG")
    return out
