# Seedling — the model (forward pass)
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: AI for Psychological Measurement. https://psychometrics.ai.
#
# A GPT-2 style decoder (Radford et al., 2019). The parts follow the order of the chapter
# "How LLMs learn (2 of 4): Forward pass": embeddings, LayerNorm, attention, residual,
# LayerNorm, MLP, residual, final LayerNorm, logits with tied embeddings.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class Attention(nn.Module):
    """Causal multi-head self-attention: Q = XW_Q, K = XW_K, V = XW_V per head,
    softmax(QK^T / sqrt(d_k)) V with future positions masked, heads joined and multiplied by W_O."""

    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_k = cfg.n_embd // cfg.n_head
        self.W_Q = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.W_K = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.W_V = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.W_O = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.W_O.residual = True
        self.dropout = cfg.dropout

    def split_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.n_head, self.d_k).transpose(1, 2)   # (B, heads, T, d_k)

    def forward(self, x, return_weights=False):
        B, T, C = x.shape
        Q, K, V = self.split_heads(self.W_Q(x)), self.split_heads(self.W_K(x)), self.split_heads(self.W_V(x))
        if return_weights:
            # Written out in full, as on the page; used only for the attention figures
            scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
            Z = weights @ V
        else:
            # The same calculation in one fused GPU kernel
            weights = None
            Z = F.scaled_dot_product_attention(Q, K, V, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        Z = Z.transpose(1, 2).contiguous().view(B, T, C)   # join the heads
        return self.W_O(Z), weights


class MLP(nn.Module):
    """Position-wise feed-forward layer: GELU(X W1 + b1) W2 + b2, four times wider in the middle."""

    def __init__(self, cfg):
        super().__init__()
        self.W1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.W2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.W2.residual = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.W2(F.gelu(self.W1(x), approximate="tanh")))


class Block(nn.Module):
    """One transformer layer with pre-LayerNorm: R = X + O, then R2 = R + U."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, X, return_weights=False):
        O, weights = self.attn(self.ln1(X), return_weights)
        R = X + O
        U = self.mlp(self.ln2(R))
        return R + U, weights


class Seedling(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.E = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token embeddings
        self.P = nn.Embedding(cfg.seq_len, cfg.n_embd)      # learned position embeddings
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.apply(self._init)

    def _init(self, m):
        # GPT-2 initialisation: N(0, 0.02), with the two layers that write into the residual stream
        # (W_O and W2) scaled by 1/sqrt(2 x n_layer) so the stream doesn't grow with depth
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.cfg.n_layer) if getattr(m, "residual", False) else 0.02
            nn.init.normal_(m.weight, 0.0, std)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None, return_weights=False):
        B, T = idx.shape
        X = self.drop(self.E(idx) + self.P(torch.arange(T, device=idx.device)))
        all_weights = []
        for block in self.blocks:
            X, w = block(X, return_weights)
            all_weights.append(w)
        Y_f = self.ln_f(X)
        logits = Y_f @ self.E.weight.T          # weight tying: the output layer reuses E
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        if return_weights:
            return logits, loss, all_weights
        return logits, loss

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.E.weight.numel() - self.P.weight.numel()
