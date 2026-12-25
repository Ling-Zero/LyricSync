"""将 AMLL 逐字 .ttml 歌词批量转换为音乐播放器通用的 .lrc 格式（保留原 .ttml）。"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

TTML_NS = "http://www.w3.org/ns/ttml"
TTM_NS = "http://www.w3.org/ns/ttml#metadata"
AMLL_NS = "http://www.example.com/ns/amll"


def parse_time_to_sec(time_str: str) -> float:
    """支持 0.115 / 01:23.456 / 01:02:03.456 格式。"""
    s = time_str.strip()
    parts = s.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return 0.0


def format_lrc_time(sec: float) -> str:
    sec = max(0.0, sec)
    minutes = int(sec // 60)
    rem = sec - minutes * 60
    return f"[{minutes:02d}:{rem:05.2f}]"


def extract_p_text(p_elem: ET.Element) -> tuple[str, str]:
    """提取 <p> 中的主唱歌词文本与中文翻译。"""
    main_parts: list[str] = []
    trans_parts: list[str] = []

    if p_elem.text:
        main_parts.append(p_elem.text)

    for child in p_elem:
        role = child.attrib.get(f"{{{TTM_NS}}}role", "")
        if role == "x-translation":
            txt = "".join(child.itertext()).strip()
            if txt:
                trans_parts.append(txt)
        elif role == "x-roman":
            pass
        elif role == "x-bg":
            # 和声部分：提取其中非翻译/音译文本
            bg_txt = "".join(
                t for sub in child.iter()
                if sub.attrib.get(f"{{{TTM_NS}}}role", "") not in ("x-translation", "x-roman")
                for t in ([sub.text] if sub.text else []) + ([sub.tail] if sub.tail else [])
            )
            bg_txt = re.sub(r"\s+", " ", bg_txt).strip()
            if bg_txt:
                main_parts.append(f" {bg_txt}")
        else:
            if child.text:
                main_parts.append(child.text)
            for sub in child:
                if sub.text:
                    main_parts.append(sub.text)
                if sub.tail:
                    main_parts.append(sub.tail)

        if child.tail:
            main_parts.append(child.tail)

    main_text = re.sub(r"\s+", " ", "".join(main_parts)).strip()
    trans_text = " ".join(trans_parts).strip()
    return main_text, trans_text


def convert_ttml_to_lrc(ttml_path: Path, include_translation: bool = True) -> Path:
    tree = ET.parse(ttml_path)
    root = tree.getroot()

    title = ""
    artists: list[str] = []
    album = ""
    for meta in root.iter(f"{{{AMLL_NS}}}meta"):
        k = meta.attrib.get("key", "")
        v = meta.attrib.get("value", "")
        if k == "musicName" and not title:
            title = v
        elif k == "artists" and v:
            artists.append(v)
        elif k == "album" and not album:
            album = v

    lrc_lines: list[str] = []
    if title:
        lrc_lines.append(f"[ti:{title}]")
    if artists:
        lrc_lines.append(f"[ar:{', '.join(artists)}]")
    if album:
        lrc_lines.append(f"[al:{album}]")

    timed_entries: list[tuple[float, str]] = []
    for p in root.iter():
        if not (p.tag == "p" or p.tag.endswith("}p")):
            continue
        begin = p.attrib.get("begin")
        if begin is None:
            continue
        t_sec = parse_time_to_sec(begin)
        main_text, trans_text = extract_p_text(p)
        if not main_text:
            continue
        ts = format_lrc_time(t_sec)
        timed_entries.append((t_sec, f"{ts}{main_text}"))
        if include_translation and trans_text:
            timed_entries.append((t_sec, f"{ts}{trans_text}"))

    timed_entries.sort(key=lambda x: x[0])
    lrc_lines.extend(line for _, line in timed_entries)

    out_path = ttml_path.with_suffix(".lrc")
    out_path.write_text("\n".join(lrc_lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="将 .ttml 歌词批量转为 .lrc")
    parser.add_argument("input_dir", type=Path, help="包含 .ttml 文件的目录")
    parser.add_argument("--no-translation", action="store_true", help="不包含翻译行")
    args = parser.parse_args()

    ttml_files = sorted(args.input_dir.glob("*.ttml"))
    if not ttml_files:
        print(f"未找到 .ttml 文件: {args.input_dir}")
        return

    for tp in ttml_files:
        out_p = convert_ttml_to_lrc(tp, include_translation=not args.no_translation)
        print(f"[OK] {tp.name} -> {out_p.name}")


if __name__ == "__main__":
    main()
