"""文本规范化模块：繁简转换、数字转汉字、清除非演唱标注与 LRC 时间标签。"""

from __future__ import annotations

import re
from opencc import OpenCC
import cn2an

_CC = OpenCC("t2s")

# 匹配 LRC 时间标签，例如 [00:12.34] 或 [01:23:45]
_LRC_TIME_RE = re.compile(r"\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\]")
# 匹配 LRC 元数据标签，例如 [ti:xxx] [ar:xxx]
_LRC_META_RE = re.compile(r"\[[a-zA-Z]{1,4}:[^\]]*\]")
# 匹配非演唱标注，如 男：、女：、合：、合唱：、Rap： 等
_SPEAKER_TAG_RE = re.compile(
    r"(?:^|\n)\s*(?:男|女|合|合唱|独唱|伴唱|旁白|Rap|RAP)\s*[:：]\s*",
    flags=re.IGNORECASE,
)
# 匹配括号内的伴奏/和声提示，如 (合)、（伴奏）
_PAREN_NOTE_RE = re.compile(r"[（(][^）)]{0,12}[)）]")
# 保留中文、英文字母、数字和空格
_KEEP_CHARS_RE = re.compile(r"[^\u4e00-\u9fffa-zA-Z0-9\s]")
# 连续数字
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _replace_number(match: re.Match[str]) -> str:
    num_str = match.group(0)
    try:
        return cn2an.an2cn(num_str, "low")
    except Exception:
        return num_str


def normalize_lyrics(text: str) -> str:
    """将原始歌词文本规范化为适合音素对齐的纯文本行。"""
    text = _LRC_META_RE.sub("", text)
    text = _LRC_TIME_RE.sub("", text)
    text = _SPEAKER_TAG_RE.sub("\n", text)
    text = _PAREN_NOTE_RE.sub("", text)
    text = _CC.convert(text)
    text = _NUM_RE.sub(_replace_number, text)

    lines: list[str] = []
    for raw_line in text.splitlines():
        cleaned = _KEEP_CHARS_RE.sub(" ", raw_line)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)
