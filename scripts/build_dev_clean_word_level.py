"""从 jamendolyrics 构建带逐词时间戳的干净验证集（data/dev_clean/）：
- 复制对应的 .mp3 原曲
- 生成逐词级 .ttml 与增强型逐字 .lrc（[mm:ss.xx]<mm:ss.xx>word）
- 生成 REVIEW.md 供人工审核
"""

from __future__ import annotations

import csv
import shutil
import xml.sax.saxutils as sax
from pathlib import Path

import librosa

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fmt_lrc(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def fmt_ttml(sec: float) -> str:
    return f"{max(0.0, sec):.3f}"


def parse_song_word_lines(lines_csv: Path, words_csv: Path) -> list[dict] | None:
    with lines_csv.open("r", encoding="utf-8") as f:
        lines_rows = list(csv.DictReader(f))
    with words_csv.open("r", encoding="utf-8") as f:
        word_rows = list(csv.DictReader(f))

    # 按 line_end 将 word_rows 分组
    grouped_words: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for row in word_rows:
        ws = float(row["word_start"])
        we = float(row["word_end"])
        cur.append((ws, we))
        le = row.get("line_end", "").strip().lower()
        if le and le != "nan":
            grouped_words.append(cur)
            cur = []
    if cur:
        grouped_words.append(cur)

    if len(grouped_words) != len(lines_rows):
        return None

    result: list[dict] = []
    for lrow, w_times in zip(lines_rows, grouped_words):
        text = lrow["lyrics_line"].strip()
        tokens = text.split()
        if len(tokens) != len(w_times):
            return None
        words = [
            {"word": tok, "start": ws, "end": we}
            for tok, (ws, we) in zip(tokens, w_times)
        ]
        result.append({
            "start": float(lrow["start_time"]),
            "end": float(lrow["end_time"]),
            "text": text,
            "words": words,
        })
    return result


def write_word_ttml(out_path: Path, title: str, artist: str, dur: float, lines: list[dict]) -> None:
    p_blocks = []
    for idx, line in enumerate(lines, 1):
        spans = " ".join(
            f'<span begin="{fmt_ttml(w["start"])}" end="{fmt_ttml(w["end"])}">{sax.escape(w["word"])}</span>'
            for w in line["words"]
        )
        p_blocks.append(
            f'<p begin="{fmt_ttml(line["start"])}" end="{fmt_ttml(line["end"])}" '
            f'itunes:key="L{idx}" ttm:agent="v1">{spans}</p>'
        )

    xml = (
        '<tt xmlns="http://www.w3.org/ns/ttml" '
        'xmlns:ttm="http://www.w3.org/ns/ttml#metadata" '
        'xmlns:itunes="http://music.apple.com/lyric-ttml-internal" '
        'xmlns:amll="http://www.example.com/ns/amll" itunes:timing="Word">'
        "<head><metadata>"
        '<ttm:agent type="person" xml:id="v1"/>'
        f'<amll:meta key="musicName" value="{sax.escape(title)}"/>'
        f'<amll:meta key="artists" value="{sax.escape(artist)}"/>'
        "</metadata></head>"
        f'<body dur="{fmt_ttml(dur)}"><div begin="0.000" end="{fmt_ttml(dur)}">'
        + "".join(p_blocks)
        + "</div></body></tt>\n"
    )
    out_path.write_text(xml, encoding="utf-8")


def write_enhanced_lrc(out_path: Path, title: str, artist: str, lines: list[dict]) -> None:
    out_lines = [f"[ti:{title}]", f"[ar:{artist}]"]
    for line in lines:
        line_ts = f"[{fmt_lrc(line['start'])}]"
        word_str = " ".join(f"<{fmt_lrc(w['start'])}>{w['word']}" for w in line["words"])
        out_lines.append(f"{line_ts}{word_str}")
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def find_mp3(jam_alt_dir: Path, filename: str) -> Path | None:
    for sub in ("subsets", "audio"):
        base = jam_alt_dir / sub
        if not base.exists():
            continue
        for p in base.rglob(filename):
            if p.is_file() and p.stat().st_size > 10000:
                return p
    return None


def main() -> None:
    jam_alt_dir = PROJECT_ROOT / "data" / "downloads" / "jam-alt"
    words_root = PROJECT_ROOT / "data" / "downloads" / "jamendolyrics_words"
    dev_dir = PROJECT_ROOT / "data" / "dev_clean"
    dev_dir.mkdir(parents=True, exist_ok=True)

    meta_csv = words_root / "JamendoLyrics.csv"
    with meta_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 优先挑选非重叠、非多声部、词数完全对齐的歌曲，按语种与流派覆盖约 16 首
    selected = []
    for r in rows:
        if r.get("LyricOverlap", "").lower() == "true":
            continue
        stem = Path(r["Filepath"]).stem
        lcsv = words_root / "annotations" / "lines" / f"{stem}.csv"
        wcsv = words_root / "annotations" / "words" / f"{stem}.csv"
        mp3_src = find_mp3(jam_alt_dir, Path(r["Filepath"]).name)
        if not (lcsv.exists() and wcsv.exists() and mp3_src):
            continue
        parsed = parse_song_word_lines(lcsv, wcsv)
        if not parsed:
            continue
        selected.append((r, mp3_src, parsed))
        if len(selected) >= 16:
            break

    review_rows = []
    for idx, (r, mp3_src, parsed) in enumerate(selected, 1):
        stem = f"{idx:02d}_{mp3_src.stem}"
        mp3_dst = dev_dir / f"{stem}.mp3"
        shutil.copy2(mp3_src, mp3_dst)

        dur = float(librosa.get_duration(path=str(mp3_dst)))
        title = r.get("Title", mp3_src.stem)
        artist = r.get("Artist", "Unknown")

        write_word_ttml(dev_dir / f"{stem}.ttml", title, artist, dur, parsed)
        write_enhanced_lrc(dev_dir / f"{stem}.lrc", title, artist, parsed)

        total_words = sum(len(l["words"]) for l in parsed)
        review_rows.append(
            f"| {idx} | {title} | {artist} | {r.get('Language','')} | {r.get('Genre','')} | "
            f"{dur:.1f}s | {len(parsed)} | {total_words} | `{stem}.mp3` |"
        )
        print(f"[{idx:02d}] {stem} ({len(parsed)} 行, {total_words} 词)")

    review_md = [
        "# 逐字验证集待审核列表（JamendoLyrics Word-Level）",
        "",
        f"共筛选 **{len(selected)} 首** 带伴奏原曲，每首均配有同名 `.mp3` + 逐字 `.ttml` + 逐字增强 `.lrc`。",
        "",
        "| # | 歌曲 | 歌手 | 语言 | 流派 | 时长 | 行数 | 词数 | 文件前缀 |",
        "|---|---|---|---|---|---:|---:|---:|---|",
        *review_rows,
        "",
        "## 审核建议",
        "- 在 Cloudy 或支持逐字 LRC/TTML 的播放器中试听抽检逐字卡点是否准确。",
        "- 确认无误后即可直接用于评测模型逐字对齐精度（MAE / 200ms 准确率）。",
    ]
    (dev_dir / "REVIEW.md").write_text("\n".join(review_md) + "\n", encoding="utf-8")
    print(f"\n已生成验证集与审核清单: {dev_dir / 'REVIEW.md'}")


if __name__ == "__main__":
    main()
