"""Opacus-compatible Temporal Transformer and Optimal-Transport Flow Matching with CFG."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time `t in [0, 1]`."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        if embed_dim < 2 or embed_dim % 2 != 0:
            raise ValueError(f"time_embed_dim must be an even integer >= 2, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / max(1, half - 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Map flow times `(B,)` to sinusoidal embeddings `(B, embed_dim)`."""
        args = t.float().unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class OpacusSelfAttention(nn.Module):
    """Multi-head self-attention built solely from `nn.Linear` for Opacus DP-SGD compatibility."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked self-attention on `(B, L, D)` sequences."""
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attention_mask is not None:
            # Mask padded keys before softmax; keep at least zero-safe weights.
            key_valid = attention_mask[:, None, None, :] > 0.5
            scores = scores.masked_fill(~key_valid, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)
        out = self.out_proj(out)

        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).to(out.dtype)
        return out


class TemporalTransformerBlock(nn.Module):
    """AdaLN-conditioned Temporal Transformer block using LayerNorm and no Dropout."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = OpacusSelfAttention(hidden_dim=hidden_dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_dim)

        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp_fc1 = nn.Linear(hidden_dim, mlp_hidden)
        self.mlp_act = nn.SiLU()
        self.mlp_fc2 = nn.Linear(mlp_hidden, hidden_dim)

        # Predict (shift1, scale1, gate1, shift2, scale2, gate2) from time + typology conditioning.
        self.cond_proj = nn.Linear(hidden_dim, hidden_dim * 6)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply AdaLN-modulated self-attention and MLP to `(B, L, D)` sequence."""
        mod = self.cond_proj(F.silu(cond)).unsqueeze(1)
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        x = x + gate1 * self.attn(h1, attention_mask=attention_mask)

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        mlp_out = self.mlp_fc2(self.mlp_act(self.mlp_fc1(h2)))
        x = x + gate2 * mlp_out

        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return x


class TemporalVelocityNet(nn.Module):
    """Temporal Transformer velocity predictor `v_theta(z_t, t, typology_id)`."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        time_embed_dim: int = 32,
        num_typologies: int = 5,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_typologies = int(num_typologies)
        self.null_class_id = self.num_typologies
        self.max_seq_len = int(max_seq_len)

        self.in_proj = nn.Linear(self.latent_dim, self.hidden_dim)
        self.pos_embedding = nn.Embedding(self.max_seq_len, self.hidden_dim)

        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # +1 index reserved for unconditional CFG null token.
        self.class_embedding = nn.Embedding(self.num_typologies + 1, self.hidden_dim)

        self.blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(hidden_dim=self.hidden_dim, num_heads=num_heads)
                for _ in range(max(1, num_layers))
            ]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.latent_dim)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        typology_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict OT velocity field `(B, L, D_z)` at time `t` conditioned on `typology_ids`."""
        bsz, seq_len, _ = z_t.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len ({self.max_seq_len})."
            )

        # Expand position IDs along batch dim so Opacus per-sample hooks see leading dim == B.
        pos_ids = torch.arange(seq_len, device=z_t.device, dtype=torch.long).unsqueeze(0).expand(
            bsz, seq_len
        )
        h = self.in_proj(z_t) + self.pos_embedding(pos_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(h.dtype)

        cond = self.time_mlp(self.time_embed(t)) + self.class_embedding(typology_ids.long())
        for block in self.blocks:
            h = block(h, cond=cond, attention_mask=attention_mask)

        v = self.out_proj(self.out_norm(h))
        if attention_mask is not None:
            v = v * attention_mask.unsqueeze(-1).to(v.dtype)
        return v


class TemporalFlowMatcher(nn.Module):
    """Optimal-Transport Flow Matching wrapper supporting Classifier-Free Guidance (CFG)."""

    def __init__(
        self,
        velocity_net: TemporalVelocityNet,
        sigma_min: float = 1e-4,
        cfg_dropout_prob: float = 0.10,
    ) -> None:
        super().__init__()
        self.velocity_net = velocity_net
        self.sigma_min = float(sigma_min)
        self.cfg_dropout_prob = float(cfg_dropout_prob)

    @property
    def null_class_id(self) -> int:
        return self.velocity_net.null_class_id

    @property
    def latent_dim(self) -> int:
        return self.velocity_net.latent_dim

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        typology_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass through the underlying velocity network."""
        return self.velocity_net(z_t, t, typology_ids, attention_mask=attention_mask)

    def compute_flow_loss(
        self,
        z_1: torch.Tensor,
        typology_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute masked Optimal-Transport Conditional Flow Matching loss with CFG label dropout."""
        bsz, seq_len, _ = z_1.shape
        device = z_1.device
        dtype = z_1.dtype

        if attention_mask is None:
            mask = torch.ones((bsz, seq_len), dtype=dtype, device=device)
        else:
            mask = attention_mask.to(dtype=dtype)

        t = torch.rand((bsz,), device=device, dtype=dtype)
        z_0 = torch.randn_like(z_1) * mask.unsqueeze(-1)

        t_view = t.view(bsz, 1, 1)
        one_minus_sigma = 1.0 - self.sigma_min
        z_t = (1.0 - one_minus_sigma * t_view) * z_0 + t_view * z_1
        target_v = (z_1 - one_minus_sigma * z_0) * mask.unsqueeze(-1)

        # Classifier-free guidance conditioning dropout (label-level, Opacus-safe).
        cond_ids = typology_ids.long().clone()
        if self.training and self.cfg_dropout_prob > 0.0:
            drop_mask = torch.rand((bsz,), device=device) < self.cfg_dropout_prob
            cond_ids = torch.where(
                drop_mask,
                torch.full_like(cond_ids, self.null_class_id),
                cond_ids,
            )

        pred_v = self.forward(z_t, t, cond_ids, attention_mask=mask)
        step_mse = ((pred_v - target_v) ** 2).mean(dim=-1) * mask
        valid_per_sample = mask.sum(dim=1).clamp(min=1.0)
        loss = (step_mse.sum(dim=1) / valid_per_sample).mean()

        return loss, {"flow_loss": float(loss.detach().item())}

    @torch.no_grad()
    def guided_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        typology_ids: torch.Tensor,
        guidance_scale: float = 2.0,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute classifier-free guided velocity `v_uncond + w * (v_cond - v_uncond)`."""
        bsz = z_t.shape[0]
        uncond_ids = torch.full((bsz,), self.null_class_id, dtype=torch.long, device=z_t.device)

        if abs(guidance_scale) < 1e-12:
            return self.forward(z_t, t, uncond_ids, attention_mask=attention_mask)
        if abs(guidance_scale - 1.0) < 1e-12:
            return self.forward(z_t, t, typology_ids, attention_mask=attention_mask)

        # Batch unconditional and conditional calls together.
        z_both = torch.cat([z_t, z_t], dim=0)
        t_both = torch.cat([t, t], dim=0)
        ids_both = torch.cat([uncond_ids, typology_ids.long()], dim=0)
        mask_both = (
            torch.cat([attention_mask, attention_mask], dim=0)
            if attention_mask is not None
            else None
        )

        v_both = self.forward(z_both, t_both, ids_both, attention_mask=mask_both)
        v_uncond, v_cond = v_both.chunk(2, dim=0)
        return v_uncond + float(guidance_scale) * (v_cond - v_uncond)

    @torch.no_grad()
    def sample_latents(
        self,
        num_samples: int,
        seq_len: int,
        typology_ids: torch.Tensor | int,
        guidance_scale: float = 2.0,
        ode_solver: str = "euler",
        ode_steps: int = 50,
        attention_mask: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate the learned flow ODE from `t=0` to `t=1` using CFG."""
        if ode_steps < 1:
            raise ValueError(f"ode_steps must be >= 1, got {ode_steps}")

        target_device = torch.device(device)
        if isinstance(typology_ids, int):
            cond_ids = torch.full((num_samples,), typology_ids, dtype=torch.long, device=target_device)
        else:
            cond_ids = typology_ids.to(device=target_device, dtype=torch.long)
            if cond_ids.shape != (num_samples,):
                raise ValueError(
                    f"Expected typology_ids shape ({num_samples},), got {tuple(cond_ids.shape)}"
                )

        if attention_mask is None:
            mask = torch.ones((num_samples, seq_len), dtype=torch.float32, device=target_device)
        else:
            mask = attention_mask.to(device=target_device, dtype=torch.float32)

        z = torch.randn(
            (num_samples, seq_len, self.latent_dim),
            dtype=torch.float32,
            device=target_device,
            generator=generator,
        ) * mask.unsqueeze(-1)

        dt = 1.0 / float(ode_steps)
        solver = ode_solver.lower()

        def rhs(state: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_tensor = torch.full((num_samples,), t_scalar, dtype=torch.float32, device=target_device)
            return self.guided_velocity(
                state,
                t_tensor,
                cond_ids,
                guidance_scale=guidance_scale,
                attention_mask=mask,
            )

        for step in range(ode_steps):
            t0 = float(step) * dt
            if solver == "euler":
                z = z + dt * rhs(z, t0)
            elif solver == "midpoint":
                k1 = rhs(z, t0)
                k2 = rhs(z + 0.5 * dt * k1, t0 + 0.5 * dt)
                z = z + dt * k2
            elif solver == "rk4":
                k1 = rhs(z, t0)
                k2 = rhs(z + 0.5 * dt * k1, t0 + 0.5 * dt)
                k3 = rhs(z + 0.5 * dt * k2, t0 + 0.5 * dt)
                k4 = rhs(z + dt * k3, t0 + dt)
                z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                raise ValueError(f"Unsupported ode_solver '{ode_solver}'; use euler, midpoint, or rk4.")

            z = z * mask.unsqueeze(-1)

        return z
