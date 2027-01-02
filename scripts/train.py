"""完整抗伴奏流式知识蒸馏训练脚本：
- 支持多 manifest（jam-alt / m4singer / train_cleaned / dev_clean）
- 支持干净干声自动叠加随机伴奏/噪声做 SNR 0~15dB 数据增强
- 支持 CTC Loss + 教师帧级 KL 散度蒸馏联合训练
- 支持断点续训、TensorBoard 日志、验证集早停、自动导出流式 ONNX + INT8 量化
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.features import StreamingMelFrontend
from src.models.streaming_conformer import StreamingLyricsAlignerModel


class StreamingChunkWrapper(nn.Module):
    def __init__(self, model: StreamingLyricsAlignerModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        log_mel_chunk: torch.Tensor,
        conv_caches: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        sub_mel_cache: torch.Tensor,
        sub_hid_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.forward_chunk(
            log_mel_chunk, conv_caches, k_caches, v_caches, sub_mel_cache, sub_hid_cache
        )


def load_manifest_segments(paths: list[Path], max_samples: int | None = None) -> list[dict]:
    items: list[dict] = []
    for mp in paths:
        if not mp.exists():
            print(f"[警告] 找不到清单文件: {mp}")
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "lines" in row and row["lines"]:
                    for seg in row["lines"]:
                        dur = float(seg["end"]) - float(seg["start"])
                        if 1.0 <= dur <= 15.0 and len(seg.get("token_ids", [])) >= 2:
                            items.append({
                                "audio_path": row["audio_path"],
                                "start": float(seg["start"]),
                                "end": float(seg["end"]),
                                "token_ids": seg["token_ids"],
                                "is_clean_vocal": row.get("is_clean_vocal", False),
                                "teacher_logits_path": seg.get("teacher_logits_path") or row.get("teacher_logits_path"),
                                "phn_start_time": None,
                                "phn_end_time": None,
                            })
                elif len(row.get("token_ids", [])) >= 2:
                    if "duration_sec" in row:
                        dur = float(row["duration_sec"])
                    elif "end" in row and "start" in row:
                        dur = float(row["end"]) - float(row["start"])
                    else:
                        dur = 0.0
                    if 1.0 <= dur <= 20.0:
                        items.append({
                            "audio_path": row["audio_path"],
                            "start": float(row.get("start", 0.0)),
                            "end": float(row.get("end", dur)),
                            "token_ids": row["token_ids"],
                            "is_clean_vocal": row.get("is_clean_vocal", False),
                            "teacher_logits_path": row.get("teacher_logits_path"),
                            "phn_start_time": row.get("phn_start_time"),
                            "phn_end_time": row.get("phn_end_time"),
                        })
                if max_samples and len(items) >= max_samples:
                    return items[:max_samples]
    return items


def _load_wav_fast(path: Path, target_sr: int, offset: float, duration: float) -> np.ndarray:
    """优先使用 soundfile 切片读取音频，不支持格式时回退到 librosa。"""
    try:
        info = sf.info(str(path))
        orig_sr = int(info.samplerate)
        start_f = max(0, int(round(offset * orig_sr)))
        frames = max(1, int(round(duration * orig_sr)))
        wav, _ = sf.read(str(path), start=start_f, frames=frames, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if orig_sr != target_sr and len(wav) > 0:
            wav = AF.resample(torch.from_numpy(wav), orig_sr, target_sr).numpy()
        return wav.astype(np.float32)
    except Exception:
        wav, _ = librosa.load(str(path), sr=target_sr, mono=True, offset=offset, duration=duration)
        return wav.astype(np.float32)


class LyricsAlignDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        sample_rate: int = 16000,
        snr_min: float = -2.0,
        snr_max: float = 12.0,
        augment: bool = True,
        accompaniment_dir: Path | None = None,
    ) -> None:
        self.items = items
        self.sr = sample_rate
        self.snr_min = snr_min
        self.snr_max = snr_max
        self.augment = augment
        self.bg_wav_cache: list[np.ndarray] = []

        if self.augment and items:
            rng = random.Random(42)
            # 优先使用 Demucs 分离出的纯无人声伴奏轨 (no_vocals.wav)，避免混入其他歌手人声
            no_vocal_files: list[Path] = []
            if accompaniment_dir and accompaniment_dir.exists():
                no_vocal_files = sorted(accompaniment_dir.rglob("no_vocals.wav"))

            if no_vocal_files:
                for nv_path in no_vocal_files:
                    try:
                        info = sf.info(str(nv_path))
                        dur = float(info.duration)
                        # 每首伴奏随机抽取最多 4 个 8 秒片段，构建纯伴奏池
                        n_slices = min(4, max(1, int(dur // 20)))
                        for _ in range(n_slices):
                            offset = rng.uniform(0.0, max(0.0, dur - 8.0))
                            w = _load_wav_fast(nv_path, self.sr, offset=offset, duration=min(8.0, dur))
                            if len(w) >= self.sr * 2 and float(np.sqrt(np.mean(w ** 2))) > 1e-4:
                                self.bg_wav_cache.append(w)
                    except Exception:
                        continue
            if not self.bg_wav_cache:
                bg_pool = [it for it in items if not it.get("is_clean_vocal", False)] or items
                sample_pool = rng.sample(bg_pool, min(64, len(bg_pool)))
                for bg_item in sample_pool:
                    try:
                        w = _load_wav_fast(
                            PROJECT_ROOT / bg_item["audio_path"],
                            self.sr,
                            offset=bg_item["start"],
                            duration=min(6.0, max(1.0, bg_item["end"] - bg_item["start"])),
                        )
                        if len(w) >= self.sr:
                            self.bg_wav_cache.append(w)
                    except Exception:
                        continue

    def __len__(self) -> int:
        return len(self.items)

    def _sample_bg_wav(self, target_len: int) -> np.ndarray | None:
        if not self.bg_wav_cache:
            return None
        bg_wav = random.choice(self.bg_wav_cache)
        if len(bg_wav) < target_len:
            reps = int(np.ceil(target_len / len(bg_wav)))
            return np.tile(bg_wav, reps)[:target_len]
        start = random.randint(0, len(bg_wav) - target_len)
        return bg_wav[start : start + target_len]

    def _mix_background(self, wav: np.ndarray) -> np.ndarray:
        """若为纯干声训练样本，随机从数据集中抽取一段音频混合作为抗伴奏/噪声增强。"""
        if not self.augment or len(self.items) < 2:
            return wav
        bg_wav = self._sample_bg_wav(len(wav))
        if bg_wav is None:
            return wav

        sig_rms = np.sqrt(np.mean(wav ** 2)) + 1e-8
        bg_rms = np.sqrt(np.mean(bg_wav ** 2)) + 1e-8
        snr_db = random.uniform(self.snr_min, self.snr_max)
        target_bg_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        mixed = wav + bg_wav * (target_bg_rms / bg_rms)
        peak = np.max(np.abs(mixed)) + 1e-8
        if peak > 0.99:
            mixed = mixed * (0.99 / peak)
        return mixed.astype(np.float32)

    def _pad_accompaniment_edge(
        self,
        wav: np.ndarray,
        p_starts: list[float],
        p_ends: list[float],
    ) -> tuple[np.ndarray, list[float], list[float]]:
        """随机在干声首部或尾部拼入 2~5 秒纯伴奏负样本，使模型学会前奏不抢跑、尾奏不拖长。"""
        pad_sec = random.uniform(2.0, 5.0)
        pad_len = int(round(pad_sec * self.sr))
        pad_wav = self._sample_bg_wav(pad_len)
        if pad_wav is None:
            return wav, p_starts, p_ends

        sig_rms = np.sqrt(np.mean(wav ** 2)) + 1e-8
        pad_rms = np.sqrt(np.mean(pad_wav ** 2)) + 1e-8
        scale = (sig_rms * random.uniform(0.15, 0.45)) / pad_rms
        pad_wav = np.clip(pad_wav * scale, -0.95, 0.95).astype(np.float32)

        if random.random() < 0.5:
            # 拼到开头（前奏），人工音素边界整体后移 pad_sec
            new_wav = np.concatenate([pad_wav, wav])
            new_s = [round(t + pad_sec, 4) for t in p_starts]
            new_e = [round(t + pad_sec, 4) for t in p_ends]
            return new_wav, new_s, new_e
        # 拼到末尾（尾奏），音素边界不变，尾奏帧自动监督为 <blank>
        return np.concatenate([wav, pad_wav]), p_starts, p_ends

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        wav = _load_wav_fast(
            PROJECT_ROOT / item["audio_path"],
            self.sr,
            offset=item["start"],
            duration=item["end"] - item["start"],
        )
        p_starts = item.get("phn_start_time")
        p_ends = item.get("phn_end_time")

        if item.get("is_clean_vocal", False) and self.augment:
            if random.random() < 0.80:
                wav = self._mix_background(wav)
            if p_starts is not None and p_ends is not None and random.random() < 0.25:
                wav, p_starts, p_ends = self._pad_accompaniment_edge(wav, p_starts, p_ends)

        teacher_logits = None
        tlp = item.get("teacher_logits_path")
        if tlp and (PROJECT_ROOT / tlp).exists():
            teacher_logits = torch.from_numpy(np.load(PROJECT_ROOT / tlp)).float()

        return {
            "wav": torch.from_numpy(wav).float(),
            "token_ids": torch.tensor(item["token_ids"], dtype=torch.long),
            "teacher_logits": teacher_logits,
            "phn_start_time": p_starts,
            "phn_end_time": p_ends,
        }


def build_frame_targets(
    num_frames: int,
    token_ids: torch.Tensor,
    starts: list[float],
    ends: list[float],
    frame_sec: float = 0.02,
) -> torch.Tensor:
    """将人工音素起止时间转换为 20ms/帧 的精确帧级标签（静音帧标为 0=<blank>）。"""
    targets = torch.zeros(num_frames, dtype=torch.long)
    for tid, s_t, e_t in zip(token_ids.tolist(), starts, ends):
        f_s = max(0, int(round(s_t / frame_sec)))
        f_e = min(num_frames, max(f_s + 1, int(round(e_t / frame_sec))))
        targets[f_s:f_e] = tid
    return targets


def collate_fn(batch: list[dict]) -> dict:
    max_wav = max(b["wav"].size(0) for b in batch)
    wavs = torch.zeros(len(batch), max_wav)
    wav_lens = torch.zeros(len(batch), dtype=torch.long)
    targets = []
    target_lens = torch.zeros(len(batch), dtype=torch.long)
    teacher_list: list[torch.Tensor | None] = []
    frame_meta = []

    for i, b in enumerate(batch):
        w = b["wav"]
        wavs[i, : w.size(0)] = w
        wav_lens[i] = w.size(0)
        targets.append(b["token_ids"])
        target_lens[i] = b["token_ids"].size(0)
        teacher_list.append(b["teacher_logits"])
        frame_meta.append((b["token_ids"], b["phn_start_time"], b["phn_end_time"]))

    return {
        "wavs": wavs,
        "wav_lens": wav_lens,
        "targets": torch.cat(targets, dim=0),
        "target_lens": target_lens,
        "teacher_list": teacher_list,
        "frame_meta": frame_meta,
    }


def export_onnx_and_quantize(
    model: StreamingLyricsAlignerModel,
    cfg: dict,
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = out_dir / "student_streaming.onnx"
    onnx_int8 = out_dir / "student_streaming_int8.onnx"

    cpu_model = StreamingLyricsAlignerModel(
        n_mels=int(cfg["audio"]["n_mels"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        num_heads=int(cfg["model"]["num_heads"]),
        kernel_size=int(cfg["model"]["kernel_size"]),
        vocab_size=model.ctc_head.out_features,
        dropout=0.0,
        chunk_frames=int(cfg["model"].get("chunk_frames", 1)),
    )
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()

    wrapper = StreamingChunkWrapper(cpu_model).eval()
    num_layers = int(cfg["model"]["num_layers"])
    hidden_dim = int(cfg["model"]["hidden_dim"])
    num_heads = int(cfg["model"]["num_heads"])
    head_dim = hidden_dim // num_heads
    kernel_size = int(cfg["model"]["kernel_size"])

    n_mels = int(cfg["audio"]["n_mels"])
    dummy_mel = torch.randn(1, 16, n_mels)
    dummy_conv = torch.zeros(num_layers, 1, hidden_dim, kernel_size - 1)
    dummy_k = torch.zeros(num_layers, 1, num_heads, 1, head_dim)
    dummy_v = torch.zeros(num_layers, 1, num_heads, 1, head_dim)
    dummy_sub_mel = torch.zeros(1, n_mels, 2)
    dummy_sub_hid = torch.zeros(1, hidden_dim, 2)

    torch.onnx.export(
        wrapper,
        (dummy_mel, dummy_conv, dummy_k, dummy_v, dummy_sub_mel, dummy_sub_hid),
        str(onnx_fp32),
        input_names=["log_mel_chunk", "conv_caches", "k_caches", "v_caches", "sub_mel_cache", "sub_hid_cache"],
        output_names=["logits", "new_conv_caches", "new_k_caches", "new_v_caches", "new_sub_mel_cache", "new_sub_hid_cache"],
        dynamic_axes={
            "log_mel_chunk": {1: "t_mel"},
            "k_caches": {3: "t_cache"},
            "v_caches": {3: "t_cache"},
            "logits": {1: "t_sub"},
            "new_k_caches": {3: "t_new_cache"},
            "new_v_caches": {3: "t_new_cache"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        model_input=str(onnx_fp32),
        model_output=str(onnx_int8),
        weight_type=QuantType.QInt8,
    )
    return onnx_fp32, onnx_int8


def main() -> None:
    parser = argparse.ArgumentParser(description="LyricSync 完整训练与流式 ONNX 导出")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[PROJECT_ROOT / "data" / "manifests" / "jam_alt.jsonl"],
    )
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-weights", type=Path, default=None, help="仅加载模型权重用于新轮微调（重置优化器与学习率）")
    parser.add_argument("--lr", type=float, default=None, help="覆盖配置文件中的学习率")
    parser.add_argument("--accompaniment-dir", type=Path, default=PROJECT_ROOT / "data" / "vocals" / "htdemucs")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    vocab = json.loads((PROJECT_ROOT / "data" / "manifests" / "vocab.json").read_text(encoding="utf-8"))

    epochs = args.epochs or int(cfg["training"]["max_epochs"])
    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    sr = int(cfg["audio"]["sample_rate"])

    all_items = load_manifest_segments(args.manifests, max_samples=args.max_samples)
    if not all_items:
        raise RuntimeError("没有加载到任何训练片段，请先运行数据集整理脚本。")

    if args.val_manifest and args.val_manifest.exists():
        train_items = all_items
        val_items = load_manifest_segments([args.val_manifest])
    else:
        random.seed(42)
        random.shuffle(all_items)
        split = max(1, int(len(all_items) * 0.9))
        train_items = all_items[:split]
        val_items = all_items[split:] or all_items[: min(16, len(all_items))]

    print(f"训练集片段: {len(train_items)} | 验证集片段: {len(val_items)}")

    train_ds = LyricsAlignDataset(
        train_items,
        sample_rate=sr,
        snr_min=float(cfg["training"].get("snr_min_db", -2.0)),
        snr_max=float(cfg["training"].get("snr_max_db", 12.0)),
        augment=True,
        accompaniment_dir=args.accompaniment_dir,
    )
    print(f"伴奏/背景缓存片段数: {len(train_ds.bg_wav_cache)}")
    val_ds = LyricsAlignDataset(val_items, sample_rate=sr, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frontend = StreamingMelFrontend(
        sample_rate=sr,
        n_mels=int(cfg["audio"]["n_mels"]),
        win_length_ms=float(cfg["audio"]["win_length_ms"]),
        hop_length_ms=float(cfg["audio"]["hop_length_ms"]),
    ).to(device)

    model = StreamingLyricsAlignerModel(
        n_mels=int(cfg["audio"]["n_mels"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        num_heads=int(cfg["model"]["num_heads"]),
        kernel_size=int(cfg["model"]["kernel_size"]),
        vocab_size=len(vocab),
        dropout=float(cfg["model"]["dropout"]),
        chunk_frames=int(cfg["model"].get("chunk_frames", 1)),
    ).to(device)

    lr = float(args.lr) if args.lr is not None else float(cfg["training"]["learning_rate"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    warmup_steps = min(1000, max(100, len(train_loader)))
    global_step = 0
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    start_epoch = 0
    best_val_loss = float("inf")
    ckpt_dir = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.resume.exists():
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        print(f"从断点恢复训练: epoch={start_epoch}, best_val_loss={best_val_loss:.4f}")
    elif args.init_weights and args.init_weights.exists():
        state = torch.load(args.init_weights, map_location=device)
        model.load_state_dict(state["model"])
        print(f"已加载预训练权重进行微调: {args.init_weights} (lr={lr})")

    writer = SummaryWriter(log_dir=str(args.log_dir))
    hop_samples = int(round(sr * float(cfg["audio"]["hop_length_ms"]) / 1000.0))
    ds_factor = int(cfg["audio"]["downsample_factor"])
    ctc_w = float(cfg["training"]["ctc_loss_weight"])
    kl_w = float(cfg["training"]["kl_distill_weight"])

    for epoch in range(start_epoch, epochs):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            if global_step < warmup_steps:
                scale = float(global_step + 1) / float(warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * scale
            global_step += 1
            wavs = batch["wavs"].to(device)
            wav_lens = batch["wav_lens"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lens"].to(device)

            with torch.no_grad():
                mel = frontend(wavs)  # (B, T_mel, 80)
                # SpecAugment: 轻度频域与时域遮挡，增强强伴奏遮挡鲁棒性
                if mel.size(1) > 30:
                    f_w = random.randint(1, 10)
                    f_0 = random.randint(0, mel.size(2) - f_w)
                    mel[:, :, f_0 : f_0 + f_w] = 0.0
                    t_w = random.randint(1, min(15, mel.size(1) // 6))
                    t_0 = random.randint(0, mel.size(1) - t_w)
                    mel[:, t_0 : t_0 + t_w, :] = 0.0

            logits = model(mel)  # (B, T_sub, V)
            log_probs = F.log_softmax(logits, dim=-1)

            in_lens = torch.clamp((wav_lens // hop_samples + 1) // ds_factor, min=1, max=logits.size(1))
            # 过滤掉输入帧数短于目标音素数的样本
            valid = in_lens >= target_lens
            if not valid.all():
                # 兜底：保证至少不崩溃
                in_lens = torch.maximum(in_lens, target_lens)
                in_lens = torch.clamp(in_lens, max=logits.size(1))

            loss_ctc = ctc_loss_fn(log_probs.transpose(0, 1), targets, in_lens, target_lens)
            loss = ctc_w * loss_ctc

            # 若样本自带精确人工音素边界（如 ace-opencpop），施加帧级交叉熵强监督
            frame_ce_losses = []
            for idx_b, (t_ids, p_starts, p_ends) in enumerate(batch["frame_meta"]):
                if p_starts is not None and p_ends is not None:
                    n_f = int(in_lens[idx_b].item())
                    f_tgt = build_frame_targets(n_f, t_ids, p_starts, p_ends).to(device)
                    frame_ce_losses.append(F.cross_entropy(logits[idx_b, :n_f, :], f_tgt))
            if frame_ce_losses:
                loss = loss + 0.3 * torch.stack(frame_ce_losses).mean()

            if batch["teacher_list"]:
                kl_losses = []
                for idx_b, t_logits in enumerate(batch["teacher_list"]):
                    if t_logits is None:
                        continue
                    t_logits = t_logits.to(device).unsqueeze(0).transpose(1, 2)  # (1, V, T_t)
                    s_lp = log_probs[idx_b : idx_b + 1, : in_lens[idx_b], :]  # (1, T_s, V)
                    t_interp = F.interpolate(t_logits, size=s_lp.size(1), mode="linear", align_corners=False)
                    t_probs = F.softmax(t_interp.transpose(1, 2), dim=-1)
                    kl_per_frame = F.kl_div(s_lp, t_probs, reduction="none").sum(dim=-1).mean()
                    kl_losses.append(kl_per_frame)
                if kl_losses:
                    loss = loss + kl_w * torch.stack(kl_losses).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        scheduler.step()
        avg_train = float(np.mean(train_losses)) if train_losses else 0.0

        # 验证
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                wavs = batch["wavs"].to(device)
                wav_lens = batch["wav_lens"].to(device)
                targets = batch["targets"].to(device)
                target_lens = batch["target_lens"].to(device)
                mel = frontend(wavs)
                logits = model(mel)
                log_probs = F.log_softmax(logits, dim=-1)
                in_lens = torch.clamp((wav_lens // hop_samples + 1) // ds_factor, min=1, max=logits.size(1))
                in_lens = torch.clamp(torch.maximum(in_lens, target_lens), max=logits.size(1))
                v_loss = ctc_loss_fn(log_probs.transpose(0, 1), targets, in_lens, target_lens)
                val_losses.append(float(v_loss.item()))

        avg_val = float(np.mean(val_losses)) if val_losses else avg_train
        writer.add_scalar("loss/train", avg_train, epoch + 1)
        writer.add_scalar("loss/val", avg_val, epoch + 1)
        print(f"Epoch {epoch + 1}/{epochs} | train_loss={avg_train:.4f} | val_loss={avg_val:.4f}")

        ckpt_payload = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": min(best_val_loss, avg_val),
        }
        torch.save(ckpt_payload, ckpt_dir / "last.pt")
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(ckpt_payload, ckpt_dir / "best.pt")

    writer.close()
    # 使用最优权重导出流式 ONNX + INT8
    best_state = torch.load(ckpt_dir / "best.pt", map_location="cpu")
    model.cpu().load_state_dict(best_state["model"])
    fp32_p, int8_p = export_onnx_and_quantize(model, cfg, ckpt_dir)
    print(
        f"训练全部完成！最优 val_loss={best_val_loss:.4f} | "
        f"ONNX FP32={fp32_p.stat().st_size / 1048576:.2f} MB | "
        f"INT8={int8_p.stat().st_size / 1048576:.2f} MB"
    )


if __name__ == "__main__":
    main()
