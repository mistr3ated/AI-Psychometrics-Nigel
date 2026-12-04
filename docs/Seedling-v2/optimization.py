# Seedling — optimiser and learning rate schedule
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: AI for Psychological Measurement. https://psychometrics.ai.
#
# See the chapter "How LLMs learn (4 of 4): Optimization". The worked example there takes one plain
# SGD step; Seedling uses AdamW (Loshchilov & Hutter, 2019), which adapts the step size per parameter.

import math

import torch


def make_optimizer(model, cfg, device):
    """AdamW with weight decay on the weight matrices and embeddings only.
    Biases and LayerNorm gains/shifts are not decayed."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas, eps=1e-8, fused=device.type == "cuda")


def learning_rate(step, cfg):
    """Linear warm-up to the peak, then cosine decay to min_lr at the last step."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))
