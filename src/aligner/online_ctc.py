"""在线帧同步 CTC 强制对齐解码器（无需等待整首歌结束即可流式输出时间戳）。"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class TokenTimestamp:
    index: int
    token_id: int
    start_sec: float
    end_sec: float


class OnlineCTCAligner:
    """帧同步在线 CTC 前向强制对齐状态机。"""

    def __init__(
        self,
        token_ids: list[int],
        blank_id: int = 0,
        frame_sec: float = 0.02,
    ) -> None:
        self.token_ids = token_ids
        self.blank_id = blank_id
        self.frame_sec = frame_sec

        # 扩展序列: [blank, t0, blank, t1, ..., blank]
        self.ext_seq: list[int] = [blank_id]
        for tid in token_ids:
            self.ext_seq.append(tid)
            self.ext_seq.append(blank_id)

        self.num_states = len(self.ext_seq)
        self.dp = np.full(self.num_states, -1e9, dtype=np.float64)
        self.dp[0] = 0.0
        if self.num_states > 1:
            self.dp[1] = 0.0

        self.frame_idx = 0
        self.max_state_reached = 0
        self.token_starts: dict[int, float] = {}
        self.token_ends: dict[int, float] = {}
        self.committed_idx = -1

    def step(self, log_probs: np.ndarray) -> list[TokenTimestamp]:
        """
        处理单帧或一个 Chunk 的帧级 log_probs: (T_frames, vocab_size) 或 (vocab_size,)。
        返回本步新确认结束的 Token 时间戳列表。
        """
        if log_probs.ndim == 1:
            log_probs = log_probs[None, :]

        newly_committed: list[TokenTimestamp] = []
        for frame_lp in log_probs:
            t_sec = self.frame_idx * self.frame_sec
            new_dp = np.full(self.num_states, -1e9, dtype=np.float64)

            for s in range(self.num_states):
                tok = self.ext_seq[s]
                best_prev = self.dp[s]
                if s >= 1 and self.dp[s - 1] > best_prev:
                    best_prev = self.dp[s - 1]
                if (
                    s >= 2
                    and tok != self.blank_id
                    and tok != self.ext_seq[s - 2]
                    and self.dp[s - 2] > best_prev
                ):
                    best_prev = self.dp[s - 2]
                new_dp[s] = best_prev + float(frame_lp[tok])

            self.dp = new_dp
            best_s = int(np.argmax(self.dp))
            if best_s > self.max_state_reached:
                self.max_state_reached = best_s

            # 记录当前活跃非 blank token 的起止时间
            if best_s % 2 == 1:
                tok_idx = best_s // 2
                if tok_idx not in self.token_starts:
                    self.token_starts[tok_idx] = t_sec
                self.token_ends[tok_idx] = t_sec + self.frame_sec

            # 若游标已越过之前的 token，即可流式提交（commit）
            cur_tok_idx = (best_s - 1) // 2 if best_s > 0 else -1
            while self.committed_idx + 1 < cur_tok_idx:
                self.committed_idx += 1
                idx = self.committed_idx
                s_t = self.token_starts.get(idx, t_sec)
                e_t = self.token_ends.get(idx, s_t + self.frame_sec)
                newly_committed.append(
                    TokenTimestamp(
                        index=idx,
                        token_id=self.token_ids[idx],
                        start_sec=round(s_t, 3),
                        end_sec=round(max(e_t, s_t + self.frame_sec), 3),
                    )
                )

            self.frame_idx += 1

        return newly_committed

    def finalize(self) -> list[TokenTimestamp]:
        """音频结束时提交剩余未闭合的 Token。"""
        end_t = self.frame_idx * self.frame_sec
        remaining: list[TokenTimestamp] = []
        while self.committed_idx + 1 < len(self.token_ids):
            self.committed_idx += 1
            idx = self.committed_idx
            s_t = self.token_starts.get(idx, max(0.0, end_t - self.frame_sec))
            e_t = self.token_ends.get(idx, end_t)
            remaining.append(
                TokenTimestamp(
                    index=idx,
                    token_id=self.token_ids[idx],
                    start_sec=round(s_t, 3),
                    end_sec=round(max(e_t, s_t + self.frame_sec), 3),
                )
            )
        return remaining
