"""Causal Multi-Stage Temporal Convolutional Network (TeCNO, Czempiel et al., MICCAI 2020)."""

from __future__ import annotations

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
