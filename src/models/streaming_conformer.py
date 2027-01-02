"""轻量级因果流式 Conformer 学生模型（支持训练批处理与有状态流式 ONNX 导出）。"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalDepthwiseSeparableConv1d(nn.Module):
    """因果深度可分离卷积：仅依赖当前与历史帧，支持流式缓存。"""

    def __init__(self, channels: int, kernel_size: int = 15) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size - 1
        self.dw_conv = nn.Conv1d(
            channels, channels, kernel_size, groups=channels, bias=False
        )
        self.pw_conv = nn.Conv1d(channels, channels, 1, bias=True)
        self.norm = nn.LayerNorm(channels)

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, C)
        x_t = x.transpose(1, 2)  # (B, C, T)
        if cache is None:
            x_padded = F.pad(x_t, (self.pad, 0))
        else:
            x_padded = torch.cat([cache, x_t], dim=-1)
        new_cache = x_padded[:, :, -self.pad :]
        out = self.pw_conv(F.silu(self.dw_conv(x_padded)))
        out = self.norm(out.transpose(1, 2))
        return out, new_cache


class CausalMultiHeadAttention(nn.Module):
    """带因果/Chunk 掩码、RoPE 旋转位置编码与 KV Cache 的多头自注意力。"""

    def __init__(self, dim: int, num_heads: int = 4, max_cache_len: int = 1500, chunk_frames: int = 1) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.max_cache_len = max_cache_len
        self.chunk_frames = max(1, int(chunk_frames))
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D), pos: (T,)
        freqs = torch.outer(pos.to(dtype=self.inv_freq.dtype), self.inv_freq)
        cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
        sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, c = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # (B, T, H, D)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        past_k_len = kv_cache[0].size(2) if kv_cache is not None else 0
        pos = torch.arange(past_k_len, past_k_len + t, device=x.device)
        q = self._apply_rope(q, pos)
        k = self._apply_rope(k, pos)

        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)[:, :, -self.max_cache_len :, :]
            v = torch.cat([prev_v, v], dim=2)[:, :, -self.max_cache_len :, :]

        new_cache = (k, v)
        total_k = k.size(2)
        past_len = total_k - t

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 因果/Chunk 掩码：chunk_frames=1 为严格因果；>1 时同一 chunk 内可互相看到（流式 chunk 推理时当前 chunk 无未来帧，无需未来掩码）
        if self.chunk_frames > 1:
            if kv_cache is None:
                q_pos = torch.arange(past_len, past_len + t, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
                q_blk = torch.div(q_pos, self.chunk_frames, rounding_mode="floor")
                k_blk = torch.div(k_pos, self.chunk_frames, rounding_mode="floor")
                scores = scores.masked_fill((k_blk > q_blk).unsqueeze(0).unsqueeze(0), -1e4)
        else:
            q_pos = torch.arange(past_len, past_len + t, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            causal_mask = k_pos > q_pos
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        return self.proj(out), new_cache


class StreamingConformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, kernel_size: int = 15, dropout: float = 0.1, chunk_frames: int = 1) -> None:
        super().__init__()
        self.ffn1_norm = nn.LayerNorm(dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = CausalMultiHeadAttention(dim, num_heads=num_heads, chunk_frames=chunk_frames)
        self.conv_norm = nn.LayerNorm(dim)
        self.conv = CausalDepthwiseSeparableConv1d(dim, kernel_size=kernel_size)
        self.ffn2_norm = nn.LayerNorm(dim)
        self.ffn2 = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        attn_out, new_kv = self.attn(self.attn_norm(x), kv_cache=kv_cache)
        x = x + attn_out
        conv_out, new_conv = self.conv(self.conv_norm(x), cache=conv_cache)
        x = x + conv_out
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x), new_conv, new_kv


class CausalSubsampling(nn.Module):
    """严格因果 2x 下采样模块，支持流式帧级缓存以消除 chunk 边界零填充伪影。"""

    def __init__(self, n_mels: int, hidden_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, hidden_dim, kernel_size=3, stride=2, padding=0)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=0)

    def forward(
        self,
        log_mel: torch.Tensor,
        mel_cache: torch.Tensor | None = None,
        hid_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # log_mel: (B, T_mel, n_mels)
        x = log_mel.transpose(1, 2)  # (B, n_mels, T_mel)
        if mel_cache is None:
            x_pad = F.pad(x, (2, 0))
        else:
            x_pad = torch.cat([mel_cache, x], dim=-1)
        new_mel_cache = x_pad[:, :, -2:]
        h = F.silu(self.conv1(x_pad))  # (B, hidden_dim, T_mel // 2)

        if hid_cache is None:
            h_pad = F.pad(h, (2, 0))
        else:
            h_pad = torch.cat([hid_cache, h], dim=-1)
        new_hid_cache = h_pad[:, :, -2:]
        out = F.silu(self.conv2(h_pad)).transpose(1, 2)  # (B, T_sub, hidden_dim)
        return out, new_mel_cache, new_hid_cache


class StreamingLyricsAlignerModel(nn.Module):
    """端到端流式歌词对齐声学模型：2x 因果下采样 + N 层因果 Conformer + CTC Head。"""

    def __init__(
        self,
        n_mels: int = 80,
        hidden_dim: int = 192,
        num_layers: int = 5,
        num_heads: int = 4,
        kernel_size: int = 15,
        vocab_size: int = 101,
        dropout: float = 0.1,
        chunk_frames: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.chunk_frames = max(1, int(chunk_frames))
        self.subsampling = CausalSubsampling(n_mels, hidden_dim)
        self.blocks = nn.ModuleList([
            StreamingConformerBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                kernel_size=kernel_size,
                dropout=dropout,
                chunk_frames=self.chunk_frames,
            )
            for _ in range(num_layers)
        ])
        self.ctc_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        批处理训练前向（无历史缓存）。
        Args:
            log_mel: (B, T_frames, n_mels)
        Returns:
            logits: (B, T_sub, vocab_size)
        """
        x, _, _ = self.subsampling(log_mel)  # (B, T/2, D)
        for block in self.blocks:
            x, _, _ = block(x)
        return self.ctc_head(x)

    def forward_chunk(
        self,
        log_mel_chunk: torch.Tensor,
        conv_caches: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        sub_mel_cache: torch.Tensor | None = None,
        sub_hid_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        有状态流式 Chunk 前向（专用于 ONNX 导出与实时流式推理）。
        Args:
            log_mel_chunk: (1, T_chunk, n_mels)
            conv_caches: (num_layers, 1, hidden_dim, kernel_size - 1)
            k_caches: (num_layers, 1, num_heads, T_cache, head_dim)
            v_caches: (num_layers, 1, num_heads, T_cache, head_dim)
            sub_mel_cache: (1, n_mels, 2)
            sub_hid_cache: (1, hidden_dim, 2)
        """
        x, new_sub_mel, new_sub_hid = self.subsampling(
            log_mel_chunk, mel_cache=sub_mel_cache, hid_cache=sub_hid_cache
        )
        new_conv_list = []
        new_k_list = []
        new_v_list = []
        for idx, block in enumerate(self.blocks):
            x, nc, (nk, nv) = block(
                x,
                conv_cache=conv_caches[idx],
                kv_cache=(k_caches[idx], v_caches[idx]),
            )
            new_conv_list.append(nc)
            new_k_list.append(nk)
            new_v_list.append(nv)

        logits = self.ctc_head(x)
        return (
            logits,
            torch.stack(new_conv_list, dim=0),
            torch.stack(new_k_list, dim=0),
            torch.stack(new_v_list, dim=0),
            new_sub_mel,
            new_sub_hid,
        )
