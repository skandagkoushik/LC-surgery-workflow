"""ResNet-50 spatial feature extractor + frame-level 7-tool presence head."""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as models

from app.config import CHOLEC80_TOOLS

logger = logging.getLogger(__name__)


class ResNet50ToolEncoder(nn.Module):
    """ImageNet-pretrained ResNet-50 backbone with a 7-tool multi-label head."""

    def __init__(self, num_tools: int = len(CHOLEC80_TOOLS), pretrained: bool = True) -> None:
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (embeddings [B, 2048], tool_logits [B, 7])."""
        feats = self.backbone(x)
        tool_logits = self.tool_head(feats)
        return feats, tool_logits

    def forward_cvs(self, feats: torch.Tensor) -> torch.Tensor:
        """Return 3-criterion CVS logits [B, 3] from backbone embeddings."""
        return self.cvs_head(feats)
