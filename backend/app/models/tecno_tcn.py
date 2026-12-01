"""Causal Multi-Stage Temporal Convolutional Network (TeCNO, Czempiel et al., MICCAI 2020)."""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalDilatedConv1d(nn.Module):
    """Strictly causal 1D convolution: output at t depends only on <= t."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.padding,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class DilatedResidualLayer(nn.Module):
    """Causal dilated residual block used in each TeCNO TCN stage."""

    def __init__(self, dilation: int, channels: int) -> None:
        super().__init__()
        self.conv_dilated = CausalDilatedConv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


class SingleStageCausalTCN(nn.Module):
    """Single stage of causal dilated residual layers."""

    def __init__(self, num_layers: int, f_maps: int, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.conv_in = nn.Conv1d(in_dim, f_maps, kernel_size=1)
        self.layers = nn.ModuleList(
            [DilatedResidualLayer(dilation=2**i, channels=f_maps) for i in range(num_layers)]
        )
        self.conv_out = nn.Conv1d(f_maps, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class TeCNOCausalTCN(nn.Module):
    """Two-stage causal MS-TCN for online surgical phase recognition (7 phases)."""

    def __init__(
        self,
        in_dim: int = 2048,
        num_classes: int = 7,
        num_stages: int = 2,
        num_layers: int = 4,
        f_maps: int = 64,
    ) -> None:
        super().__init__()
        self.stage1 = SingleStageCausalTCN(num_layers, f_maps, in_dim, num_classes)
        self.stages = nn.ModuleList(
            [SingleStageCausalTCN(num_layers, f_maps, num_classes, num_classes) for _ in range(num_stages - 1)]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass on sequence [B, D, T]. Returns list of stage logits [B, C, T]."""
        out = self.stage1(x)
        outputs = [out]
        for stage in self.stages:
            out = stage(F.softmax(out, dim=1))
            outputs.append(out)
        return outputs


class PhaseAntiFlickerSmoother:
    """Sliding-window majority-vote + hysteresis smoother for surgical phases."""

    def __init__(
        self,
        window_size: int = 5,
        min_votes: int = 3,
        hysteresis_margin: float = 0.08,
        ema_alpha: float = 0.65,
    ) -> None:
        self.window_size = max(3, window_size)
        self.min_votes = max(2, min(min_votes, self.window_size))
        self.hysteresis_margin = hysteresis_margin
        self.ema_alpha = ema_alpha
        self._ema_probs: Optional[torch.Tensor] = None
        self._vote_window: Deque[int] = deque(maxlen=self.window_size)
        self._stable_idx: Optional[int] = None
        self._phase_entry_frame: int = 0

    def reset(self) -> None:
        self._ema_probs = None
        self._vote_window.clear()
        self._stable_idx = None
        self._phase_entry_frame = 0

    @property
    def ema_probs(self) -> Optional[torch.Tensor]:
        return self._ema_probs

    def update(self, raw_probs: torch.Tensor, frame_idx: int) -> Tuple[int, float, torch.Tensor, float]:
        """Smooth frame-level probabilities and return (phase_idx, confidence, ema_probs, elapsed_seconds)."""
        if self._ema_probs is None:
            self._ema_probs = raw_probs.detach().clone()
        else:
            self._ema_probs = self.ema_alpha * raw_probs.detach() + (1.0 - self.ema_alpha) * self._ema_probs

        raw_idx = int(self._ema_probs.argmax().item())
        self._vote_window.append(raw_idx)

        if self._stable_idx is None:
            self._stable_idx = raw_idx
            self._phase_entry_frame = frame_idx
        elif raw_idx != self._stable_idx:
            counts = Counter(self._vote_window)
            candidate_idx, candidate_votes = counts.most_common(1)[0]
            stable_votes = counts.get(self._stable_idx, 0)
            cand_prob = float(self._ema_probs[candidate_idx].item())
            stable_prob = float(self._ema_probs[self._stable_idx].item())

            majority_switch = (
                candidate_idx != self._stable_idx
                and candidate_votes >= self.min_votes
                and candidate_votes > stable_votes
                and (
                    cand_prob >= stable_prob + self.hysteresis_margin
                    or candidate_votes >= max(self.min_votes, self.window_size - 1)
                )
            )
            collapse_switch = (
                candidate_idx != self._stable_idx
                and stable_prob < 0.45
                and candidate_votes >= 2
                and cand_prob >= stable_prob + self.hysteresis_margin
            )
            if majority_switch or collapse_switch:
                self._stable_idx = candidate_idx
                self._phase_entry_frame = frame_idx

        phase_conf = round(float(self._ema_probs[self._stable_idx].item()), 3)
        elapsed_seconds = round(max(0.0, float(frame_idx - self._phase_entry_frame)), 2)
        return self._stable_idx, phase_conf, self._ema_probs, elapsed_seconds
