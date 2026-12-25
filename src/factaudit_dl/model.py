"""PyTorch Deep Learning architectures for FactAudit Intent Chatbot (Word+Subword BiGRU-Attention & Deep Subword MLP)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class EmbeddingMLPClassifier(nn.Module):
    """Baseline Deep Learning classifier: Word Embedding + Masked Mean/Max Pooling + MLP."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 96,
        hidden_dim: int = 128,
        dropout: float = 0.35,
        pad_idx: int = 0,
        ngram_vocab_size: int = 2,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        ngram_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = (input_ids != self.pad_idx).unsqueeze(-1).float()
        emb = self.embedding(input_ids) * mask
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = emb.sum(dim=1) / lengths

        neg_inf = torch.full_like(emb, -1e9)
        masked_emb = torch.where(mask.bool(), emb, neg_inf)
        max_pool = masked_emb.max(dim=1).values

        features = torch.cat([mean_pool, max_pool], dim=-1)
        logits = self.net(features)
        attn = (mask.squeeze(-1) / lengths).detach()
        return logits, attn


class BiGRUAttentionIntentClassifier(nn.Module):
    """Sequence Deep Learning Intent Classifier: Word BiGRU + Self-Attention + Subword Char-Ngram Branch."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 96,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.30,
        pad_idx: int = 0,
        ngram_vocab_size: int = 2,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_drop = nn.Dropout(dropout * 0.6)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        gru_out_dim = hidden_dim * 2
        self.attn_proj = nn.Sequential(
            nn.Linear(gru_out_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.ngram_embedding = nn.Embedding(max(2, ngram_vocab_size), embed_dim, padding_idx=pad_idx)
        self.ngram_proj = nn.Sequential(
            nn.Dropout(dropout * 0.6),
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        fused_dim = gru_out_dim * 2 + hidden_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        ngram_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = input_ids != self.pad_idx
        emb = self.embed_drop(self.embedding(input_ids))
        seq_out, _ = self.gru(emb)

        scores = self.attn_proj(seq_out).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_ctx = torch.bmm(attn_weights.unsqueeze(1), seq_out).squeeze(1)

        mask_f = mask.unsqueeze(-1).float()
        mean_ctx = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        if ngram_ids is not None:
            ng_mask = (ngram_ids != self.pad_idx).unsqueeze(-1).float()
            ng_emb = self.ngram_embedding(ngram_ids) * ng_mask
            ng_mean = ng_emb.sum(dim=1) / ng_mask.sum(dim=1).clamp(min=1.0)
            ng_ctx = self.ngram_proj(ng_mean)
        else:
            ng_ctx = torch.zeros(input_ids.size(0), self.gru.hidden_size, device=input_ids.device)

        combined = torch.cat([attn_ctx, mean_ctx, ng_ctx], dim=-1)
        logits = self.classifier(combined)
        return logits, attn_weights


class DeepSubwordNeuralNet(nn.Module):
    """Deep Feed-Forward Neural Network (PyTorch) over Word+Char-wb Subword representations."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 192,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)
