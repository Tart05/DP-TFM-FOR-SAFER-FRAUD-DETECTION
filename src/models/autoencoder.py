"""Opacus-compatible Latent Autoencoder for mixed continuous/categorical sequences."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm residual MLP block (no BatchNorm, no Dropout for Opacus DP-SGD)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc2(self.act(self.fc1(h)))
        return x + h


class LatentAutoencoder(nn.Module):
    """Maps mixed transaction sequences into a continuous latent space and back.

    Uses strictly `LayerNorm`, `Linear`, `Embedding`, and `SiLU` (no `BatchNorm` or
    `Dropout`) so per-sample gradient computation in Opacus remains exact.
    """

    def __init__(
        self,
        continuous_dim: int,
        vocab_sizes: Sequence[int],
        cat_embed_dim: int = 16,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if continuous_dim < 1:
            raise ValueError(f"continuous_dim must be >= 1, got {continuous_dim}")
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")

        self.continuous_dim = int(continuous_dim)
        self.vocab_sizes = [int(v) for v in vocab_sizes]
        self.cat_embed_dim = int(cat_embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)

        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(num_embeddings=v, embedding_dim=self.cat_embed_dim) for v in self.vocab_sizes]
        )
        in_dim = self.continuous_dim + len(self.vocab_sizes) * self.cat_embed_dim

        self.encoder_in = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.encoder_blocks = nn.ModuleList(
            [ResidualMLPBlock(self.hidden_dim) for _ in range(max(1, num_layers))]
        )
        self.encoder_out = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

        self.decoder_in = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.decoder_blocks = nn.ModuleList(
            [ResidualMLPBlock(self.hidden_dim) for _ in range(max(1, num_layers))]
        )
        self.decoder_norm = nn.LayerNorm(self.hidden_dim)
        self.cont_head = nn.Linear(self.hidden_dim, self.continuous_dim)
        self.cat_heads = nn.ModuleList(
            [nn.Linear(self.hidden_dim, v) for v in self.vocab_sizes]
        )

    def encode(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode mixed continuous + categorical sequences into latent trajectories `(B, L, D_z)`."""
        parts = [continuous]
        for idx, emb in enumerate(self.cat_embeddings):
            parts.append(emb(categorical[..., idx]))
        x = torch.cat(parts, dim=-1)

        h = self.encoder_in(x)
        for block in self.encoder_blocks:
            h = block(h)
        z = self.encoder_out(h)

        if attention_mask is not None:
            z = z * attention_mask.unsqueeze(-1).to(z.dtype)
        return z

    def decode(
        self,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Decode latent trajectories into reconstructed continuous values and categorical logits."""
        h = self.decoder_in(z)
        for block in self.decoder_blocks:
            h = block(h)
        h = self.decoder_norm(h)

        cont_hat = self.cont_head(h)
        if attention_mask is not None:
            cont_hat = cont_hat * attention_mask.unsqueeze(-1).to(cont_hat.dtype)
        cat_logits = [head(h) for head in self.cat_heads]
        return cont_hat, cat_logits

    def forward(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Encode and reconstruct sequence batch, returning `(z, cont_hat, cat_logits)`."""
        z = self.encode(continuous, categorical, attention_mask=attention_mask)
        cont_hat, cat_logits = self.decode(z, attention_mask=attention_mask)
        return z, cont_hat, cat_logits

    @torch.no_grad()
    def decode_to_tokens(
        self,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode latent trajectories into continuous tensor and argmax categorical token IDs."""
        cont_hat, cat_logits = self.decode(z, attention_mask=attention_mask)
        if cat_logits:
            cat_tokens = torch.stack([logits.argmax(dim=-1) for logits in cat_logits], dim=-1)
        else:
            cat_tokens = torch.zeros(
                (z.shape[0], z.shape[1], 0), dtype=torch.long, device=z.device
            )
        if attention_mask is not None:
            cat_tokens = cat_tokens * attention_mask.unsqueeze(-1).long()
        return cont_hat, cat_tokens

    def compute_loss(
        self,
        continuous: torch.Tensor,
        categorical: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cont_weight: float = 1.0,
        cat_weight: float = 1.0,
        latent_reg_weight: float = 1e-4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute per-sample masked mixed reconstruction + latent regularization loss."""
        z, cont_hat, cat_logits = self.forward(continuous, categorical, attention_mask=attention_mask)

        if attention_mask is None:
            mask = torch.ones(continuous.shape[:2], dtype=continuous.dtype, device=continuous.device)
        else:
            mask = attention_mask.to(dtype=continuous.dtype)

        valid_per_sample = mask.sum(dim=1).clamp(min=1.0)

        # Continuous MSE per step averaged over features, then masked mean per sequence.
        cont_step_mse = ((cont_hat - continuous) ** 2).mean(dim=-1) * mask
        cont_loss = (cont_step_mse.sum(dim=1) / valid_per_sample).mean()

        # Categorical cross-entropy across each vocabulary head.
        if cat_logits:
            cat_loss_sum = torch.zeros(continuous.shape[0], dtype=continuous.dtype, device=continuous.device)
            for idx, logits in enumerate(cat_logits):
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    categorical[..., idx].reshape(-1),
                    reduction="none",
                ).reshape(continuous.shape[0], continuous.shape[1])
                cat_loss_sum = cat_loss_sum + ((ce * mask).sum(dim=1) / valid_per_sample)
            cat_loss = (cat_loss_sum / float(len(cat_logits))).mean()
        else:
            cat_loss = torch.zeros((), dtype=continuous.dtype, device=continuous.device)

        # Mild L2 latent regularization to stabilize flow matching target geometry.
        latent_step_norm = (z ** 2).mean(dim=-1) * mask
        latent_reg = (latent_step_norm.sum(dim=1) / valid_per_sample).mean()

        total_loss = (
            cont_weight * cont_loss
            + cat_weight * cat_loss
            + latent_reg_weight * latent_reg
        )
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "cont_loss": float(cont_loss.detach().item()),
            "cat_loss": float(cat_loss.detach().item()),
            "latent_reg": float(latent_reg.detach().item()),
        }
        return total_loss, metrics
