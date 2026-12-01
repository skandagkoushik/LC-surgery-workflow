"""Locally train the open-source ResNet-50 + TeCNO Causal TCN model on real surgical videos.

Stage 1: Fine-tunes ResNet-50 (layer4 + tool_head + stage1 phase head) end-to-end
         on real surgical frames using CUDA GPU.
Stage 2: Trains the causal Multi-Stage TCN (TeCNO, Czempiel et al., MICCAI 2020)
         on the fine-tuned spatial embeddings.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import (
    CHOLEC80_PHASES,
    CHOLEC80_TOOLS,
    EVAL_METRICS_PATH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    TECNO_CHECKPOINT_PATH,
)
from app.datasets.cholec80_loader import SurgicalCase, discover_cases
from app.models.feature_extractor import ResNet50ToolEncoder
from app.models.tecno_tcn import TeCNOCausalTCN

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (FRAME_WIDTH, FRAME_HEIGHT))
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1)


def load_case_tensors(case: SurgicalCase) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load 1 FPS video frames into CPU tensors ([T, 3, 224, 224], phase_y, tool_y)."""
    cap = cv2.VideoCapture(str(case.video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    step = max(1, int(round(fps)))
    tensors: List[torch.Tensor] = []
    raw_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_idx % step == 0:
            tensors.append(preprocess_frame(frame))
        raw_idx += 1
    cap.release()

    n = min(len(tensors), len(case.phase_labels), len(case.tool_labels))
    x = torch.stack(tensors[:n])
    phase_y = torch.tensor(case.phase_labels[:n], dtype=torch.long)
    tool_y = torch.tensor(case.tool_labels[:n], dtype=torch.float32)
    return x, phase_y, tool_y


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Locally training open-source ResNet-50 + TeCNO Causal TCN on device: {device}")

    cases = discover_cases()
    if not cases:
        raise RuntimeError("No cases found. Run scripts/prepare_cited_datasets.py first.")

    train_cases = [c for c in cases if c.split == "train"]
    test_cases = [c for c in cases if c.split == "test"]

    encoder = ResNet50ToolEncoder(pretrained=True).to(device)
    frame_phase_head = nn.Linear(encoder.embed_dim, len(CHOLEC80_PHASES)).to(device)
    tecno = TeCNOCausalTCN(in_dim=encoder.embed_dim, num_classes=len(CHOLEC80_PHASES)).to(device)

    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()

    # Load all cases once
    train_data = [(c, *load_case_tensors(c)) for c in train_cases]
    test_data = [(c, *load_case_tensors(c)) for c in test_cases]

    # Stage 1: Fine-tune open-source ResNet-50 (layer4 + tool_head + frame phase head)
    for param in encoder.backbone.parameters():
        param.requires_grad = False
    for param in encoder.backbone.layer4.parameters():
        param.requires_grad = True

    spatial_opt = torch.optim.AdamW(
        list(encoder.backbone.layer4.parameters())
        + list(encoder.tool_head.parameters())
        + list(frame_phase_head.parameters()),
        lr=3e-4,
        weight_decay=1e-4,
    )

    print("Stage 1/2: Fine-tuning open-source ResNet-50 spatial backbone (layer4 + tool head)...")
    encoder.train()
    frame_phase_head.train()
    for epoch in range(1, 13):
        total_loss = 0.0
        for _, x_cpu, phase_y_cpu, tool_y_cpu in train_data:
            x = x_cpu.to(device)
            phase_y = phase_y_cpu.to(device)
            tool_y = tool_y_cpu.to(device)

            spatial_opt.zero_grad()
            feats, tool_logits = encoder(x)
            phase_logits = frame_phase_head(feats)
            loss = ce_loss(phase_logits, phase_y) + 0.5 * bce_loss(tool_logits, tool_y)
            loss.backward()
            spatial_opt.step()
            total_loss += float(loss.item())
        if epoch in (1, 6, 12):
            print(f"  Spatial Epoch {epoch:02d}/12 | loss={total_loss / max(1, len(train_data)):.4f}")

    # Extract fine-tuned embeddings for Stage 2 temporal training
    encoder.eval()
    cached_train: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    cached_test: List[Tuple[SurgicalCase, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for _, x_cpu, phase_y_cpu, tool_y_cpu in train_data:
            feats, _ = encoder(x_cpu.to(device))
            cached_train.append((feats, phase_y_cpu.to(device), tool_y_cpu.to(device)))
        for c, x_cpu, phase_y_cpu, _ in test_data:
            feats, _ = encoder(x_cpu.to(device))
            cached_test.append((c, feats, phase_y_cpu.to(device)))

    # Stage 2: Train open-source TeCNO Causal Multi-Stage TCN
    print("Stage 2/2: Training open-source TeCNO Causal TCN...")
    tcn_opt = torch.optim.AdamW(tecno.parameters(), lr=1e-3, weight_decay=1e-4)
    tecno.train()
    for epoch in range(1, 36):
        total_loss = 0.0
        for feats, phase_y, _ in cached_train:
            tcn_opt.zero_grad()
            seq_x = feats.unsqueeze(0).permute(0, 2, 1)
            stage_outputs = tecno(seq_x)
            loss = sum(ce_loss(out.squeeze(0).permute(1, 0), phase_y) for out in stage_outputs)
            loss.backward()
            tcn_opt.step()
            total_loss += float(loss.item())
        if epoch in (1, 15, 35):
            print(f"  TeCNO Epoch {epoch:02d}/35 | loss={total_loss / max(1, len(cached_train)):.4f}")

    # Evaluate on train & test splits
    tecno.eval()
    correct_train, total_train = 0, 0
    with torch.no_grad():
        for feats, phase_y, _ in cached_train:
            preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
            correct_train += int((preds == phase_y).sum().item())
            total_train += int(phase_y.numel())

    correct_test, total_test = 0, 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for _, feats, phase_y in cached_test:
            preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
            correct_test += int((preds == phase_y).sum().item())
            total_test += int(phase_y.numel())
    tcn_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, total_test), 2)

    train_acc = round(100.0 * correct_train / max(1, total_train), 2)
    test_acc = round(100.0 * correct_test / max(1, total_test), 2)

    TECNO_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": encoder.backbone.state_dict(),
            "tool_head": encoder.tool_head.state_dict(),
            "tecno": tecno.state_dict(),
            "embed_dim": encoder.embed_dim,
            "num_phases": len(CHOLEC80_PHASES),
            "num_tools": len(CHOLEC80_TOOLS),
        },
        TECNO_CHECKPOINT_PATH,
    )

    metrics = {
        "model_architecture": "Open-Source ResNet-50 (fine-tuned layer4) + TeCNO Causal MS-TCN",
        "train_phase_accuracy_pct": train_acc,
        "cholec80_test_phase_accuracy_pct": test_acc,
        "published_tecno_cholec80_pct": 88.56,
        "avg_tcn_latency_ms_per_frame": tcn_ms,
        "checkpoint": str(TECNO_CHECKPOINT_PATH),
    }
    EVAL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved fine-tuned open-source checkpoint: {TECNO_CHECKPOINT_PATH}")
    print(f"Metrics: {json.dumps(metrics, indent=2)}")


if __name__ == "__main__":
    main()
