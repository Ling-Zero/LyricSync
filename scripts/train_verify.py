"""基于 jam-alt 验证集的端到端流水线验证脚本：
1. GPU 上运行轻量流式 Conformer 训练验证（CTC Loss）
2. 导出有状态流式 ONNX 模型并执行 INT8 量化
3. 在纯 CPU 上运行流式 Chunk 推理 + 在线 CTC 强制对齐，统计模型体积、RTF 与输出时间戳
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aligner.online_ctc import OnlineCTCAligner
from src.audio.features import StreamingMelFrontend
from src.models.streaming_conformer import StreamingLyricsAlignerModel


class StreamingChunkWrapper(nn.Module):
    """用于 ONNX 导出的有状态流式推理包装器。"""

    def __init__(self, model: StreamingLyricsAlignerModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        log_mel_chunk: torch.Tensor,
        conv_caches: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.forward_chunk(log_mel_chunk, conv_caches, k_caches, v_caches)


def load_jam_alt_segments(manifest_path: Path, max_songs: int = 8) -> list[dict]:
    segments: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_songs:
                break
            song = json.loads(line)
            audio_path = PROJECT_ROOT / song["audio_path"]
            for seg in song.get("lines", []):
                dur = float(seg["end"]) - float(seg["start"])
                if 1.0 <= dur <= 12.0 and len(seg.get("token_ids", [])) >= 3:
                    segments.append({
                        "audio_path": audio_path,
                        "start": float(seg["start"]),
                        "end": float(seg["end"]),
                        "text": seg["text"],
                        "token_ids": seg["token_ids"],
                    })
    return segments


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    vocab = json.loads((PROJECT_ROOT / "data" / "manifests" / "vocab.json").read_text(encoding="utf-8"))
    manifest_path = PROJECT_ROOT / "data" / "manifests" / "jam_alt.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/4] 训练设备: {device}")

    sr = int(cfg["audio"]["sample_rate"])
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
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"流式学生模型参数量: {num_params / 1e6:.2f} M")

    segments = load_jam_alt_segments(manifest_path, max_songs=6)
    print(f"加载 jam-alt 验证切片数: {len(segments)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    model.train()
    losses: list[float] = []
    # 取前 24 个片段跑 2 轮快速训练连通性验证
    sample_segs = segments[:24]
    for epoch in range(2):
        for seg in sample_segs:
            wav, _ = librosa.load(
                str(seg["audio_path"]),
                sr=sr,
                mono=True,
                offset=seg["start"],
                duration=seg["end"] - seg["start"],
            )
            if len(wav) < sr // 2:
                continue
            wav_t = torch.from_numpy(wav).float().unsqueeze(0).to(device)
            with torch.no_grad():
                mel = frontend(wav_t)  # (1, T_mel, 80)

            logits = model(mel)  # (1, T_sub, V)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # (T_sub, 1, V)
            in_len = torch.tensor([log_probs.size(0)], dtype=torch.long, device=device)
            tgt = torch.tensor(seg["token_ids"], dtype=torch.long, device=device)
            tgt_len = torch.tensor([len(seg["token_ids"])], dtype=torch.long, device=device)

            if in_len.item() < tgt_len.item():
                continue
            loss = ctc_loss_fn(log_probs, tgt, in_len, tgt_len)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))

    print(f"[2/4] GPU 训练验证完成: 步数={len(losses)}, 初始 Loss={losses[0]:.3f} -> 末步 Loss={losses[-1]:.3f}")

    # 3. 导出流式 ONNX + INT8 量化
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = ckpt_dir / "student_streaming.onnx"
    onnx_int8 = ckpt_dir / "student_streaming_int8.onnx"

    model.eval().cpu()
    wrapper = StreamingChunkWrapper(model).eval()

    num_layers = int(cfg["model"]["num_layers"])
    hidden_dim = int(cfg["model"]["hidden_dim"])
    num_heads = int(cfg["model"]["num_heads"])
    head_dim = hidden_dim // num_heads
    kernel_size = int(cfg["model"]["kernel_size"])
    chunk_mel_frames = 24  # 240ms (10ms/frame -> 下采样后 12 帧 = 240ms)

    dummy_mel = torch.randn(1, chunk_mel_frames, int(cfg["audio"]["n_mels"]))
    dummy_conv = torch.zeros(num_layers, 1, hidden_dim, kernel_size - 1)
    dummy_k = torch.zeros(num_layers, 1, num_heads, 1, head_dim)
    dummy_v = torch.zeros(num_layers, 1, num_heads, 1, head_dim)

    torch.onnx.export(
        wrapper,
        (dummy_mel, dummy_conv, dummy_k, dummy_v),
        str(onnx_fp32),
        input_names=["log_mel_chunk", "conv_caches", "k_caches", "v_caches"],
        output_names=["logits", "new_conv_caches", "new_k_caches", "new_v_caches"],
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
    fp32_mb = onnx_fp32.stat().st_size / (1024 * 1024)
    int8_mb = onnx_int8.stat().st_size / (1024 * 1024)
    print(f"[3/4] ONNX 导出与 INT8 量化完成: FP32={fp32_mb:.2f} MB, INT8={int8_mb:.2f} MB")

    # 4. 纯 CPU 流式推理 + 在线 CTC 强制对齐验证
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_int8), sess_opts=sess_opts, providers=["CPUExecutionProvider"])

    test_seg = segments[0]
    wav, _ = librosa.load(
        str(test_seg["audio_path"]),
        sr=sr,
        mono=True,
        offset=test_seg["start"],
        duration=test_seg["end"] - test_seg["start"],
    )
    audio_dur = len(wav) / sr
    frontend_cpu = frontend.cpu()
    with torch.no_grad():
        full_mel = frontend_cpu(torch.from_numpy(wav).float().unsqueeze(0)).numpy()  # (1, T, 80)

    conv_c = np.zeros((num_layers, 1, hidden_dim, kernel_size - 1), dtype=np.float32)
    k_c = np.zeros((num_layers, 1, num_heads, 1, head_dim), dtype=np.float32)
    v_c = np.zeros((num_layers, 1, num_heads, 1, head_dim), dtype=np.float32)

    aligner = OnlineCTCAligner(token_ids=test_seg["token_ids"], blank_id=0, frame_sec=0.02)
    committed = []

    t0 = time.perf_counter()
    total_frames = full_mel.shape[1]
    for start_f in range(0, total_frames, chunk_mel_frames):
        mel_chunk = full_mel[:, start_f : start_f + chunk_mel_frames, :]
        if mel_chunk.shape[1] < 4:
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
        # log_softmax
        logits_2d = logits[0]
        logits_2d = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
        log_probs = logits_2d - np.log(np.sum(np.exp(logits_2d), axis=-1, keepdims=True))
        committed.extend(aligner.step(log_probs))

    committed.extend(aligner.finalize())
    elapsed = time.perf_counter() - t0
    rtf = elapsed / max(audio_dur, 1e-6)

    print(
        f"[4/4] 纯 CPU 流式推理+在线对齐验证完成: "
        f"音频时长={audio_dur:.2f}s, CPU耗时={elapsed * 1000:.1f}ms, RTF={rtf:.4f}, "
        f"对齐Token数={len(committed)}/{len(test_seg['token_ids'])}"
    )
    print(f"示例文本: {test_seg['text']}")
    print(f"前 5 个音素时间戳: {[(c.token_id, c.start_sec, c.end_sec) for c in committed[:5]]}")


if __name__ == "__main__":
    main()
