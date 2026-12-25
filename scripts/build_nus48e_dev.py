"""将独立的 NUS-48E 英文歌唱数据集整理为无泄露逐字验证集（data/dev_clean/ + data/manifests/dev_unseen.jsonl）。"""

from __future__ import annotations

import json
import shutil
import sys
import xml.sax.saxutils as sax
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.normalizer import normalize_lyrics
from src.text.phoneme import save_vocab, text_to_phonemes, _get_g2p


def fmt_lrc(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def fmt_ttml(sec: float) -> str:
    return f"{max(0.0, sec):.3f}"


def group_words_into_lines(words: list[dict], max_words: int = 8, pause_sec: float = 0.65) -> list[dict]:
    if not words:
        return []
    lines: list[dict] = []
    cur: list[dict] = []
    for w in words:
        if cur and (len(cur) >= max_words or (w["start"] - cur[-1]["end"]) >= pause_sec):
            lines.append({
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "text": " ".join(x["word"] for x in cur),
                "words": cur,
            })
            cur = []
        cur.append(w)
    if cur:
        lines.append({
            "start": cur[0]["start"],
            "end": cur[-1]["end"],
            "text": " ".join(x["word"] for x in cur),
            "words": cur,
        })
    return lines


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


def main() -> None:
    nus_root = PROJECT_ROOT / "data" / "downloads" / "nus48e"
    dev_dir = PROJECT_ROOT / "data" / "dev_unseen"
    dev_dir.mkdir(parents=True, exist_ok=True)

    vocab = save_vocab(PROJECT_ROOT / "data" / "manifests" / "vocab.json")
    g2p = _get_g2p()

    json_files = sorted((nus_root / "whisper_align").rglob("sing/*.json"))
    manifest_rows = []
    review_rows = []

    for idx, jf in enumerate(json_files, 1):
        data = json.loads(jf.read_text(encoding="utf-8"))
        singer = data["singer"]
        song_id = data["song"]
        wav_src = nus_root / "corpus" / singer / "sing" / f"{song_id}.wav"
        if not wav_src.exists():
            continue

        words = [
            {"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
            for w in data.get("mms_words", [])
            if w.get("word")
        ]
        if not words:
            continue

        stem = f"{idx:02d}_NUS48E_{singer}_{song_id}"
        wav_dst = dev_dir / f"{stem}.wav"
        shutil.copy2(wav_src, wav_dst)

        dur = float(data["duration"])
        lines = group_words_into_lines(words)
        title = f"NUS48E-{song_id}"
        write_word_ttml(dev_dir / f"{stem}.ttml", title, singer, dur, lines)
        write_enhanced_lrc(dev_dir / f"{stem}.lrc", title, singer, lines)

        norm_lines = []
        full_phs = []
        for seg in lines:
            nt = normalize_lyrics(seg["text"]).replace("\n", " ").strip()
            if not nt:
                continue
            phs = text_to_phonemes(nt, g2p_model=g2p)
            full_phs.extend(phs)
            norm_lines.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": nt,
                "phonemes": phs,
                "token_ids": [vocab.get(p, vocab["<unk>"]) for p in phs],
                "words": seg["words"],
            })

        manifest_rows.append({
            "id": stem,
            "dataset": "nus48e",
            "language": "en",
            "is_clean_vocal": True,
            "audio_path": str(wav_dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "duration_sec": round(dur, 3),
            "normalized_text": " ".join(l["text"] for l in norm_lines),
            "phonemes": full_phs,
            "token_ids": [vocab.get(p, vocab["<unk>"]) for p in full_phs],
            "lines": norm_lines,
        })
        review_rows.append(
            f"| {idx} | {title} | {singer} | {dur:.1f}s | {len(lines)} | {len(words)} | `{stem}.wav` |"
        )
        print(f"[{idx:02d}] {stem} ({dur:.1f}s, {len(lines)} 行, {len(words)} 词)")

    out_manifest = PROJECT_ROOT / "data" / "manifests" / "dev_unseen.jsonl"
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    review_md = [
        "# 独立无泄露逐字验证集（NUS-48E）",
        "",
        f"共 **{len(manifest_rows)} 首** 与 `jam-alt` 训练集完全不重合的英文歌唱曲目，每首配有 `.wav` + 逐字 `.ttml` + 逐字增强 `.lrc`。",
        "",
        "| # | 曲目 | 歌手 | 时长 | 行数 | 词数 | 文件前缀 |",
        "|---|---|---|---:|---:|---:|---|",
        *review_rows,
    ]
    (dev_dir / "REVIEW.md").write_text("\n".join(review_md) + "\n", encoding="utf-8")
    print(f"\n完成！验证清单: {out_manifest} ({len(manifest_rows)} 首)")


if __name__ == "__main__":
    main()
