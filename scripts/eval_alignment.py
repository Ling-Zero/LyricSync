"""在独立逐字验证集（dev_unseen.jsonl）上评测纯 CPU 流式对齐精度与性能：
输出 Start MAE、End MAE、200ms/500ms 误差内准确率、系统均值偏移与平均 RTF。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer_streaming import stream_align_audio, tokenize_lyrics_with_spans
from src.audio.features import StreamingMelFrontend


def main() -> None:
    parser = argparse.ArgumentParser(description="评测流式 ONNX 模型在逐字验证集上的精度与 RTF")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "dev_unseen.jsonl")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "checkpoints" / "student_streaming_int8.onnx")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--offset-ms", type=float, default=0.0)
    parser.add_argument("--max-songs", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    vocab = json.loads((PROJECT_ROOT / "data" / "manifests" / "vocab.json").read_text(encoding="utf-8"))

    songs = []
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                songs.append(json.loads(line))
    if args.max_songs:
        songs = songs[: args.max_songs]

    start_errs_ms: list[float] = []
    end_errs_ms: list[float] = []
    signed_start_diffs_ms: list[float] = []
    total_audio_sec = 0.0
    total_cpu_sec = 0.0

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(args.model), sess_opts=sess_opts, providers=["CPUExecutionProvider"])
    sr = int(cfg["audio"]["sample_rate"])
    frontend = StreamingMelFrontend(
        sample_rate=sr,
        n_mels=int(cfg["audio"]["n_mels"]),
        win_length_ms=float(cfg["audio"]["win_length_ms"]),
        hop_length_ms=float(cfg["audio"]["hop_length_ms"]),
    )

    for song in songs:
        audio_path = PROJECT_ROOT / song["audio_path"]
        for seg in song.get("lines", []):
            gt_words = seg.get("words", [])
            if not gt_words:
                continue
            seg_text = " ".join(w["word"] for w in gt_words)
            lines_meta, flat_ids = tokenize_lyrics_with_spans(seg_text, vocab)
            if not lines_meta or len(lines_meta[0]["words"]) != len(gt_words):
                continue

            seg_start = float(seg["start"])
            seg_dur = float(seg["end"]) - seg_start
            if seg_dur < 0.8:
                continue

            ph_times, a_dur, cpu_sec = stream_align_audio(
                audio_path=audio_path,
                token_ids=flat_ids,
                onnx_path=args.model,
                cfg=cfg,
                offset_ms=args.offset_ms,
                audio_offset_sec=seg_start,
                audio_duration_sec=seg_dur,
                sess=sess,
                frontend=frontend,
            )
            total_audio_sec += a_dur
            total_cpu_sec += cpu_sec

            for w_meta, gt_w in zip(lines_meta[0]["words"], gt_words):
                pred_s = seg_start + ph_times[w_meta["ph_start"]][0]
                pred_e = seg_start + ph_times[w_meta["ph_end"] - 1][1]
                gt_s = float(gt_w["start"])
                gt_e = float(gt_w["end"])
                start_errs_ms.append(abs(pred_s - gt_s) * 1000.0)
                end_errs_ms.append(abs(pred_e - gt_e) * 1000.0)
                signed_start_diffs_ms.append((pred_s - gt_s) * 1000.0)

    if not start_errs_ms:
        print("未能匹配到有效的逐词评测样本。")
        return

    s_arr = np.array(start_errs_ms)
    e_arr = np.array(end_errs_ms)
    signed_arr = np.array(signed_start_diffs_ms)
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)

    print("=== 纯 CPU 流式逐字对齐评测结果 ===")
    print(f"评测歌曲数: {len(songs)} 首 | 有效评测词数: {len(s_arr)} 词")
    print(f"起音平均绝对误差 (Start MAE): {s_arr.mean():.1f} ms (中位数: {np.median(s_arr):.1f} ms)")
    print(f"尾音平均绝对误差 (End MAE)  : {e_arr.mean():.1f} ms (中位数: {np.median(e_arr):.1f} ms)")
    print(f"200ms 误差内准确率 (Start)  : {(s_arr <= 200.0).mean() * 100:.2f}%")
    print(f"500ms 误差内准确率 (Start)  : {(s_arr <= 500.0).mean() * 100:.2f}%")
    print(f"系统均值延迟 (Pred - GT)    : {signed_arr.mean():+.1f} ms")
    print(f"平均实时率 (CPU RTF)        : {total_cpu_sec / max(total_audio_sec, 1e-6):.4f}")
    print(f"进程内存占用                : {rss_mb:.1f} MB")


if __name__ == "__main__":
    main()
