"""音素词表构建与中英混排音素转换（中文拼音声韵母 + 英文 ARPAbet）。"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from pypinyin import Style, pinyin

# 声母表（21 个声母 + 零声母）
INITIALS = [
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
    "y", "w",
]

# 韵母表（常见普通话韵母）
FINALS = [
    "a", "o", "e", "i", "u", "v",
    "ai", "ei", "ui", "ao", "ou", "iu", "ie", "ve", "er",
    "an", "en", "in", "un", "vn",
    "ang", "eng", "ing", "ong",
    "ia", "iao", "ian", "iang", "iong",
    "ua", "uo", "uai", "uan", "uang", "ueng",
    "van",
]

# 英文 ARPAbet 音素（不含重音数字，控制总词表在 ~100 Token 以内）
ARPABET = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]

SPECIAL_TOKENS = ["<blank>", "<sil>", "<unk>"]

_EN_WORD_RE = re.compile(r"^[a-zA-Z]+$")
_ZH_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]$")
_TOKENIZER_SPLIT_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z]+")


def build_vocab() -> dict[str, int]:
    """构建约 100 个 Token 以内的 CTC 音素词表。"""
    tokens = list(SPECIAL_TOKENS)
    for item in INITIALS + FINALS + ARPABET:
        if item not in tokens:
            tokens.append(item)
    return {tok: idx for idx, tok in enumerate(tokens)}


def save_vocab(path: str | Path) -> dict[str, int]:
    vocab = build_vocab()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    return vocab


_CACHED_G2P = None


def _get_g2p():
    """延迟加载 g2p_en 并缓存单例，避免循环中重复加载词典。"""
    global _CACHED_G2P
    if _CACHED_G2P is not None:
        return _CACHED_G2P
    os.environ.setdefault("NLTK_ALLOW_PROXIED_URLOPEN", "1")
    try:
        from g2p_en import G2p
        _CACHED_G2P = G2p()
        return _CACHED_G2P
    except Exception:
        return None


def text_to_phonemes(text: str, g2p_model=None) -> list[str]:
    """将规范化后的歌词文本转为音素序列（中文声韵母 + 英文 ARPAbet）。"""
    if g2p_model is None:
        g2p_model = _get_g2p()

    phonemes: list[str] = []
    for unit in _TOKENIZER_SPLIT_RE.findall(text):
        if _ZH_CHAR_RE.match(unit):
            ini = pinyin(unit, style=Style.INITIALS, strict=False)[0][0]
            fin = pinyin(unit, style=Style.FINALS, strict=False)[0][0]
            fin = fin.replace("ü", "v")
            if ini:
                phonemes.append(ini)
            if fin:
                phonemes.append(fin)
        elif _EN_WORD_RE.match(unit):
            if g2p_model is not None:
                try:
                    raw_arp = g2p_model(unit)
                    for ph in raw_arp:
                        clean_ph = re.sub(r"\d+", "", ph).strip()
                        if clean_ph and clean_ph in ARPABET:
                            phonemes.append(clean_ph)
                    continue
                except Exception:
                    pass
            # 回退：若离线无 cmudict，暂以 <unk> 占位
            phonemes.append("<unk>")
    return phonemes
