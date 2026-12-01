"""Spatial feature extractors (ResNet-50 / ConvNeXt-Small) + multi-task tool, CVS & anatomy heads."""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as models

from app.config import CHOLEC80_TOOLS

logger = logging.getLogger(__name__)


class ResNet50ToolEncoder(nn.Module):
    """ImageNet-pretrained vision backbone (ResNet-50 or ConvNeXt-Small) with multi-task heads."""

    def __init__(
        self,
        num_tools: int = len(CHOLEC80_TOOLS),
        pretrained: bool = True,
        arch: str = "resnet50",
    ) -> None:
        super().__init__()
        self.arch = arch
        if arch == "convnext_small":
            weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            try:
                backbone = models.convnext_small(weights=weights)
            except Exception as exc:
                logger.warning("Could not load ConvNeXt-Small weights (%s); using random init.", exc)
                weights = None
            if weights is None:
                rng_state = torch.get_rng_state()
                torch.manual_seed(42)
                backbone = models.convnext_small(weights=None)
                torch.set_rng_state(rng_state)
            in_features = backbone.classifier[2].in_features
            backbone.classifier[2] = nn.Identity()
        else:
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            try:
                backbone = models.resnet50(weights=weights)
            except Exception as exc:
                logger.warning("Could not load ImageNet weights (%s); using deterministic random init.", exc)
                weights = None
            if weights is None:
                rng_state = torch.get_rng_state()
                torch.manual_seed(42)
                backbone = models.resnet50(weights=None)
                torch.set_rng_state(rng_state)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()

        self.backbone = backbone
        self.embed_dim = in_features
        self.tool_head = nn.Linear(in_features, num_tools)
        self.cvs_head = nn.Linear(in_features, 3)
        self.anatomy_head = nn.Linear(in_features, 6)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (embeddings [B, D], tool_logits [B, 7])."""
        feats = self.backbone(x)
        tool_logits = self.tool_head(feats)
        return feats, tool_logits

    def forward_cvs(self, feats: torch.Tensor) -> torch.Tensor:
        """Return 3-criterion CVS logits [B, 3] from backbone embeddings."""
        return self.cvs_head(feats)

    def forward_anatomy(self, feats: torch.Tensor) -> torch.Tensor:
        """Return 6-structure Endoscapes anatomy/tool logits [B, 6]."""
        return self.anatomy_head(feats)


SurgicalVisionEncoder = ResNet50ToolEncoder
