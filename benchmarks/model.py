"""Qwen3.5 adapters for local, motion, and question-dependent video evidence."""

import math

import torch
from torch import nn
from transformers import Qwen3_5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutputWithPooling

from common import MOTION_DIM, PAIR_COUNT


class CachedVideoQwen(Qwen3_5ForConditionalGeneration):
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      mm_encoder_outputs=None, **kwargs):
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, **kwargs
        )
        if past_key_values is None or not past_key_values.get_seq_length():
            inputs["mm_encoder_outputs"] = mm_encoder_outputs
        return inputs


def masked_mean(values, valid, dim):
    weights = valid.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(dim) / weights.sum(dim).clamp_min(1)


class MotionEvidence(nn.Module):
    def __init__(self, hidden, local="difference", motion="corrected", fusion="question", width=128):
        super().__init__()
        self.local_mode = local
        self.motion_mode = motion
        self.fusion_mode = fusion
        self.local_encoder = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(48, width, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        ) if local != "off" else None
        self.local_project = nn.Sequential(
            nn.Linear(width * (1 if local == "mean" else 3) + 4, width), nn.GELU(),
            nn.LayerNorm(width),
        ) if self.local_encoder is not None else None
        self.motion_project = nn.Sequential(
            nn.Linear(MOTION_DIM, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width),
        ) if motion != "off" else None
        self.global_project = nn.Sequential(nn.Linear(hidden, width), nn.LayerNorm(width))
        self.query = nn.Linear(hidden, width)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.delta = nn.Linear(width, hidden, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.reference = nn.Linear(width, 2)

    def forward(self, tokens, question, evidence):
        batch, length, hidden = tokens.shape
        pair_count = evidence["motion"].shape[1]
        if length % pair_count:
            raise ValueError("Cannot align cached visual tokens to frame pairs")
        video = tokens.reshape(batch, pair_count, length // pair_count, hidden)
        global_features = self.global_project(video.mean(dim=2))
        features = [global_features]
        valid = [torch.ones((batch, pair_count), dtype=torch.bool, device=tokens.device)]
        if self.local_encoder is not None:
            images = evidence["crops"]
            c = images.shape[-2]
            encoded = self.local_encoder(
                images.reshape(-1, c, c, 3).permute(0, 3, 1, 2).float() / 255
            ).reshape(*images.shape[:4], -1)
            fg, bg = encoded.unbind(3)
            joined = ([(fg + bg) * 0.5] if self.local_mode == "mean" else [fg, bg, fg - bg])
            local = self.local_project(torch.cat([*joined, evidence["local_quality"]], dim=-1))
            mask = evidence["local_valid"]
            local = local.reshape(batch, pair_count, -1, local.shape[-1])
            mask = mask.reshape(batch, pair_count, -1)
            features.append(masked_mean(local, mask, dim=2))
            valid.append(mask.any(dim=2))
        if self.motion_project is not None:
            movement = evidence["motion"].clone()
            movement[..., :6] *= 20
            movement[..., 8] = torch.log1p(movement[..., 8])
            if self.motion_mode == "raw":
                movement[..., 2:6] = 0
                movement[..., 9:11] = 0
            elif self.motion_mode == "ungated":
                movement[..., 4:6] = torch.where(
                    evidence["fit_valid"][:, :, None, None],
                    movement[..., 4:6], movement[..., :2],
                )
                movement[..., 9:11] = 1
            mask = evidence["motion_valid"]
            features.append(masked_mean(self.motion_project(movement), mask, dim=2))
            valid.append(mask.any(dim=2))
        bank = torch.stack(features, dim=2)
        mask = torch.stack(valid, dim=2)
        query = self.query(torch.zeros_like(question) if self.fusion_mode == "fixed" else question)
        score = (self.key(bank) * query[:, None, None]).sum(-1, dtype=torch.float32) / math.sqrt(query.shape[-1])
        weights = score.masked_fill(~mask, -torch.inf).flatten(1).softmax(dim=-1).reshape_as(score)
        value = self.value(bank)
        pooled = (weights.unsqueeze(-1).to(value.dtype) * value).sum(dim=2)
        delta = self.delta(pooled).to(video.dtype)
        combined = video + self.gate.tanh().to(video.dtype) * delta.unsqueeze(2)
        pair_weights = weights.sum(dim=2)
        return (combined.reshape_as(tokens), pair_weights,
                self.reference(pooled.sum(dim=1)).float())


def multimodal_outputs(tokens):
    return {"video": BaseModelOutputWithPooling(pooler_output=tuple(tokens.unbind(0)))}
