"""Refine an AI draft into Johnson's own post: several drafts, a self-critique, his note, a final check.

The first AI draft reads like everyone else's. The steps here make the model write
several angles, critique them against a fixed checklist and rewrite in the style file's
voice, and the post is only accepted once it carries a personal note from Johnson and
passes the deterministic final check.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentic.runtime.yaml_config import safe_yaml_load

CRITIQUE_CHECKLIST = (
    "第一行是不是一句中文結論或反差，而不是背景介紹？",
    "有沒有一個讀者自己就能驗證或馬上用的具體細節（數字、步驟、例子）？",
    "有沒有只有作者本人才寫得出來的觀點或經驗，而不是任何 AI 都會寫的通用句？",
    "有沒有空話、套話或誇大的形容詞可以刪掉？",
    "讀者看完知道下一步要做什麼嗎？",
)


class VoiceCheckError(ValueError):
    """A post that is not ready to go out in Johnson's name."""


@dataclass(frozen=True)
class VoiceStyle:
    voice: str
    banned_phrases: tuple[str, ...]
    hook_max_chars: int
    min_note_chars: int


def load_voice_style(path: str | Path) -> VoiceStyle:
    data = safe_yaml_load(Path(path).read_text(encoding="utf-8")) or {}
    voice = str(data.get("voice", "")).strip()
    if not voice:
        raise VoiceCheckError(f"{path}: voice must describe how the posts should sound")
    return VoiceStyle(
        voice=voice,
        banned_phrases=tuple(str(item) for item in data.get("banned_phrases") or ()),
        hook_max_chars=int(data.get("hook_max_chars", 40)),
        min_note_chars=int(data.get("min_note_chars", 12)),
    )


def draft_messages(topic: str, facts: str, style: VoiceStyle, *, drafts: int = 3) -> list[dict[str, str]]:
    """Ask for several different angles, never a single first draft."""
    if drafts < 2:
        raise VoiceCheckError("ask for at least two drafts so there is something to choose from")
    return [
        {"role": "system", "content": f"你替一位創作者寫臉書貼文。語氣：{style.voice}"},
        {
            "role": "user",
            "content": (
                f"主題：{topic}\n事實（只能用這些，不要自己補數字）：\n{facts}\n\n"
                f"寫 {drafts} 個角度明顯不同的版本，每版第一行是不超過 {style.hook_max_chars} 字的中文鉤子。"
            ),
        },
    ]


def critique_messages(drafts: list[str], style: VoiceStyle) -> list[dict[str, str]]:
    """Have the model grade every draft on the checklist, pick one and rewrite it."""
    numbered = "\n\n".join(f"版本 {index}:\n{text}" for index, text in enumerate(drafts, 1))
    checklist = "\n".join(f"- {item}" for item in CRITIQUE_CHECKLIST)
    banned = "、".join(style.banned_phrases) or "（無）"
    return [
        {"role": "system", "content": f"你是嚴格的編輯。語氣標準：{style.voice}"},
        {
            "role": "user",
            "content": (
                f"{numbered}\n\n逐版用這份清單打分並說明理由：\n{checklist}\n"
                f"不能出現的用語：{banned}\n"
                "最後挑一版，依評語重寫成定稿，並留一行「【我的看法】」給作者自己填。"
            ),
        },
    ]


def final_check(text: str, personal_note: str, style: VoiceStyle) -> list[str]:
    """Problems that keep a post from going out; an empty list means it can go."""
    problems: list[str] = []
    first_line = text.strip().split("\n", 1)[0].strip()
    if not first_line:
        problems.append("貼文是空的")
    elif len(first_line) > style.hook_max_chars:
        problems.append(f"第一行 {len(first_line)} 字，超過 {style.hook_max_chars} 字")
    note = personal_note.strip()
    if len(note) < style.min_note_chars:
        problems.append(f"缺少作者自己的看法（至少 {style.min_note_chars} 字）")
    elif note not in text:
        problems.append("作者的看法沒有放進貼文")
    if "【我的看法】" in text and not note:
        problems.append("「【我的看法】」還沒填")
    for phrase in style.banned_phrases:
        if phrase and phrase in text:
            problems.append(f"出現不能用的套話：{phrase}")
    return problems


def require_ready(text: str, personal_note: str, style: VoiceStyle) -> None:
    problems = final_check(text, personal_note, style)
    if problems:
        raise VoiceCheckError("；".join(problems))
