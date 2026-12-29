"""纯 CPU 流式逐字歌词对齐推理脚本：
输入带伴奏音频 + 纯文本歌词，输出增强型逐字 .lrc 与 .ttml（无需人声分离）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.sax.saxutils as sax
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import psutil
import soundfile as sf
import torch
import torchaudio.functional as AF
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aligner.online_ctc import OnlineCTCAligner
from src.audio.features import StreamingMelFrontend
from src.text.normalizer import normalize_lyrics
from src.text.phoneme import _get_g2p, text_to_phonemes

_WORD_UNIT_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+")


def fmt_lrc(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def tokenize_lyrics_with_spans(
    raw_lyrics: str, vocab: dict[str, int]
) -> tuple[list[dict], list[int]]:
    """
    将原始歌词按行与词（中文按字、英文按词）切分，并记录每个词对应的音素起止索引。
    返回 (lines_meta, flat_token_ids)
    """
    norm_text = normalize_lyrics(raw_lyrics)
    g2p = _get_g2p()
    flat_ids: list[int] = []
    lines_meta: list[dict] = []

    for line in norm_text.splitlines():
        units = _WORD_UNIT_RE.findall(line)
        if not units:
            continue
        word_entries = []
        for u in units:
            phs = text_to_phonemes(u, g2p_model=g2p)
            if not phs:
                phs = ["<unk>"]
            start_idx = len(flat_ids)
            for p in phs:
                flat_ids.append(vocab.get(p, vocab["<unk>"]))
            end_idx = len(flat_ids)  # exclusive
            word_entries.append({
                "word": u,
                "ph_start": start_idx,
                "ph_end": end_idx,
            })
        lines_meta.append({"text": " ".join(units), "words": word_entries})

    return lines_meta, flat_ids


def _load_audio_fast(
    audio_path: Path,
    target_sr: int,
    offset_sec: float = 0.0,
    duration_sec: float | None = None,
) -> np.ndarray:
    """优先使用 soundfile 切片读取音频，不支持格式时回退到 librosa。"""
    try:
        info = sf.info(str(audio_path))
        orig_sr = int(info.samplerate)
        start_frame = max(0, int(round(offset_sec * orig_sr)))
        frames = -1 if duration_sec is None else max(1, int(round(duration_sec * orig_sr)))
        wav, _ = sf.read(str(audio_path), start=start_frame, frames=frames, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if orig_sr != target_sr and len(wav) > 0:
            wav = AF.resample(torch.from_numpy(wav), orig_sr, target_sr).numpy()
        return wav
    except Exception:
        wav, _ = librosa.load(
            str(audio_path),
            sr=target_sr,
            mono=True,
            offset=offset_sec,
            duration=duration_sec,
        )
        return wav


def _smooth_tails_with_mel_energy(
    times: list[tuple[float, float]],
    full_mel: np.ndarray,
    frame_sec: float = 0.02,
    audio_dur: float = 0.0,
    max_tail_ext_sec: float = 1.2,
) -> list[tuple[float, float]]:
    """
    利用人声频段 Mel 能量包络进行在线尾音平滑延展，改善 CTC 尖峰发射导致的尾音偏短问题。
    """
    if not times or full_mel.shape[1] < 4:
        return times

    # full_mel: (1, T_mel, 80), 每 2 帧对应 1 个 20ms 输出帧；取中间人声核心频段 (bin 12~58)
    mel_2d = full_mel[0]
    n_out = mel_2d.shape[0] // 2
    if n_out <= 0:
        return times
    vocal_mel = mel_2d[: n_out * 2, 12:58].reshape(n_out, 2, -1).mean(axis=(1, 2))
    # 转为线性相对能量
    energy = np.exp(np.clip(vocal_mel, -12.0, 12.0))
    noise_floor = float(np.percentile(energy, 15))
    peak_global = float(np.percentile(energy, 95))
    base_thresh = noise_floor + 0.12 * max(0.0, peak_global - noise_floor)

    out = list(times)
    n_tok = len(out)
    for i in range(n_tok):
        s, e = out[i]
        next_s = out[i + 1][0] if i + 1 < n_tok else audio_dur
        max_end = min(audio_dur, e + max_tail_ext_sec, max(e, next_s - 0.02))
        if max_end <= e + frame_sec:
            continue

        f_start = max(0, min(n_out - 1, int(s / frame_sec)))
        f_end = max(f_start, min(n_out - 1, int(e / frame_sec)))
        f_limit = min(n_out - 1, int(max_end / frame_sec))
        local_peak = float(np.max(energy[f_start : f_end + 1]))
        thresh = max(base_thresh, local_peak * 0.22)

        ext_f = f_end
        while ext_f < f_limit and energy[ext_f + 1] >= thresh:
            ext_f += 1
        new_e = min(max_end, (ext_f + 1) * frame_sec)
        if new_e > e:
            out[i] = (s, round(new_e, 3))
    return out


def stream_align_audio(
    audio_path: Path,
    token_ids: list[int],
    onnx_path: Path,
    cfg: dict,
    offset_ms: float = 0.0,
    intra_threads: int = 2,
    audio_offset_sec: float = 0.0,
    audio_duration_sec: float | None = None,
    sess: ort.InferenceSession | None = None,
    frontend: StreamingMelFrontend | None = None,
) -> tuple[list[tuple[float, float]], float, float]:
    """
    纯 CPU 流式 Chunk 推理 + 在线 CTC 强制对齐。
    返回: (token_times[(start_sec, end_sec)], audio_dur_sec, cpu_infer_sec)
    """
    sr = int(cfg["audio"]["sample_rate"])
    wav = _load_audio_fast(audio_path, sr, offset_sec=audio_offset_sec, duration_sec=audio_duration_sec)
    audio_dur = len(wav) / sr

    if frontend is None:
        frontend = StreamingMelFrontend(
            sample_rate=sr,
            n_mels=int(cfg["audio"]["n_mels"]),
            win_length_ms=float(cfg["audio"]["win_length_ms"]),
            hop_length_ms=float(cfg["audio"]["hop_length_ms"]),
        )
    with torch.no_grad():
        full_mel = frontend(torch.from_numpy(wav).float().unsqueeze(0)).numpy()

    if sess is None:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_threads
        sess = ort.InferenceSession(str(onnx_path), sess_opts=sess_opts, providers=["CPUExecutionProvider"])

    num_layers = int(cfg["model"]["num_layers"])
    hidden_dim = int(cfg["model"]["hidden_dim"])
    num_heads = int(cfg["model"]["num_heads"])
    head_dim = hidden_dim // num_heads
    kernel_size = int(cfg["model"]["kernel_size"])
    chunk_mel_frames = max(4, int(round(float(cfg["streaming"]["chunk_size_ms"]) / float(cfg["audio"]["hop_length_ms"]))))

    conv_c = np.zeros((num_layers, 1, hidden_dim, kernel_size - 1), dtype=np.float32)
    k_c = np.zeros((num_layers, 1, num_heads, 1, head_dim), dtype=np.float32)
    v_c = np.zeros((num_layers, 1, num_heads, 1, head_dim), dtype=np.float32)

    aligner = OnlineCTCAligner(token_ids=token_ids, blank_id=0, frame_sec=0.02)
    committed = []

    t0 = time.perf_counter()
    total_frames = full_mel.shape[1]
    for start_f in range(0, total_frames, chunk_mel_frames):
        mel_chunk = full_mel[:, start_f : start_f + chunk_mel_frames, :]
        if mel_chunk.shape[1] < 2:
            continue
        logits, conv_c, k_c, v_c = sess.run(
            None,
            {
                "log_mel_chunk": mel_chunk.astype(np.float32),
                "conv_caches": conv_c,
                "k_caches": k_c,
                "v_caches": v_c,
            },
        )
        logits_2d = logits[0]
        logits_2d = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
        log_probs = logits_2d - np.log(np.sum(np.exp(logits_2d), axis=-1, keepdims=True))

        # 静音/低人声能量门限：在低于人声频段均值较多的帧上轻微抑制非 blank 抢跑
        n_sub = log_probs.shape[0]
        if mel_chunk.shape[1] >= n_sub * 2:
            sub_vocal_mel = mel_chunk[0, : n_sub * 2, 12:58].reshape(n_sub, 2, -1).mean(axis=(1, 2))
            quiet_mask = sub_vocal_mel < -0.6
            if np.any(quiet_mask):
                log_probs[quiet_mask, 1:] -= 2.5

        committed.extend(aligner.step(log_probs, emit_incremental=False))

    committed.extend(aligner.finalize())
    elapsed = time.perf_counter() - t0

    offset_sec = offset_ms / 1000.0
    times = [(0.0, 0.0)] * len(token_ids)
    for c in committed:
        s = max(0.0, min(audio_dur, c.start_sec + offset_sec))
        e = max(s + 0.02, min(audio_dur, c.end_sec + offset_sec))
        times[c.index] = (s, e)

    times = _smooth_tails_with_mel_energy(times, full_mel, frame_sec=0.02, audio_dur=audio_dur)
    return times, audio_dur, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="LyricSync 纯 CPU 流式逐字歌词对齐推理")
    parser.add_argument("audio", type=Path, help="输入音频文件 (.mp3/.wav/.flac)")
    parser.add_argument("lyrics", type=Path, help="输入纯文本歌词 (.txt/.lrc)")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "checkpoints" / "student_streaming_int8.onnx")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--offset-ms", type=float, default=0.0, help="系统固定偏移补偿（毫秒）")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-lrc", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    vocab = json.loads((PROJECT_ROOT / "data" / "manifests" / "vocab.json").read_text(encoding="utf-8"))

    raw_lyrics = args.lyrics.read_text(encoding="utf-8", errors="ignore")
    lines_meta, flat_ids = tokenize_lyrics_with_spans(raw_lyrics, vocab)
    if not flat_ids:
        raise RuntimeError("歌词规范化后为空，无法对齐。")

    ph_times, audio_dur, elapsed = stream_align_audio(
        audio_path=args.audio,
        token_ids=flat_ids,
        onnx_path=args.model,
        cfg=cfg,
        offset_ms=args.offset_ms,
        intra_threads=args.threads,
    )

    lrc_lines = [f"[ti:{args.audio.stem}]"]
    for line in lines_meta:
        word_strs = []
        line_start = None
        for w in line["words"]:
            ws = ph_times[w["ph_start"]][0]
            if line_start is None:
                line_start = ws
            word_strs.append(f"<{fmt_lrc(ws)}>{w['word']}")
        if line_start is not None:
            lrc_lines.append(f"[{fmt_lrc(line_start)}]{' '.join(word_strs)}")

    out_lrc = args.out_lrc or args.audio.with_suffix(".aligned.lrc")
    out_lrc.write_text("\n".join(lrc_lines) + "\n", encoding="utf-8")

    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    print(
        f"对齐完成 -> {out_lrc}\n"
        f"音频时长: {audio_dur:.2f}s | CPU 耗时: {elapsed * 1000:.1f}ms | "
        f"RTF: {elapsed / max(audio_dur, 1e-6):.4f} | 峰值/当前内存: {rss_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()
