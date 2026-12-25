"""声学前端：16kHz 重采样、可选人声带通增强、80 维 Log-Mel 特征提取。"""

from __future__ import annotations

import numpy as np
import torch
import torchaudio
from scipy.signal import butter, sosfilt


class StreamingMelFrontend(torch.nn.Module):
    """支持训练批处理与流式增量调用的 80 维 Log-Mel 前端。"""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        win_length_ms: float = 25.0,
        hop_length_ms: float = 10.0,
        use_bandpass: bool = False,
        bandpass_low_hz: float = 300.0,
        bandpass_high_hz: float = 3400.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.win_length = int(round(sample_rate * win_length_ms / 1000.0))
        self.hop_length = int(round(sample_rate * hop_length_ms / 1000.0))
        self.n_fft = 512
        self.use_bandpass = use_bandpass

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=n_mels,
            f_min=50.0,
            f_max=float(sample_rate // 2),
            power=2.0,
        )
        if use_bandpass:
            self._sos = butter(
                4,
                [bandpass_low_hz, bandpass_high_hz],
                btype="bandpass",
                fs=sample_rate,
                output="sos",
            )
        else:
            self._sos = None

    def apply_bandpass_np(self, wav: np.ndarray) -> np.ndarray:
        if self._sos is None:
            return wav
        return sosfilt(self._sos, wav).astype(np.float32)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, T_samples) 或 (B, C, T_samples)
        Returns:
            log_mel: (B, T_frames, n_mels)
        """
        if waveform.dim() == 3:
            waveform = waveform.mean(dim=1)
        mel = self.mel_spec(waveform)  # (B, n_mels, T_frames)
        log_mel = torch.log(mel.clamp(min=1e-6))
        # 每条样本做均值方差归一化，增强抗伴奏音量变化鲁棒性
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True).clamp(min=1e-5)
        log_mel = (log_mel - mean) / std
        return log_mel.transpose(1, 2)  # (B, T_frames, n_mels)
