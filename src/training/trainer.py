"""Training loops for Latent Autoencoder and DP-SGD Temporal Flow Matching with CFG."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from opacus import PrivacyEngine
from torch.utils.data import DataLoader

from src.data.dataset import create_dataloader, load_processed_artifacts
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher, TemporalVelocityNet
from src.privacy.dp_engine import DPPrivacyTracker, attach_privacy_engine
from src.utils.config import resolve_device, set_seed


def compute_ae_step_loss(
    ae_module: nn.Module,
    continuous: torch.Tensor,
    categorical: torch.Tensor,
    attention_mask: torch.Tensor,
    cont_weight: float = 1.0,
    cat_weight: float = 1.0,
    latent_reg_weight: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked mixed reconstruction loss by calling `ae_module(...)` directly."""
    z, cont_hat, cat_logits = ae_module(continuous, categorical, attention_mask=attention_mask)
    mask = attention_mask.to(dtype=continuous.dtype)
    valid_per_sample = mask.sum(dim=1).clamp(min=1.0)

    cont_step_mse = ((cont_hat - continuous) ** 2).mean(dim=-1) * mask
    cont_loss = (cont_step_mse.sum(dim=1) / valid_per_sample).mean()

    if cat_logits:
        cat_loss_sum = torch.zeros(
            continuous.shape[0], dtype=continuous.dtype, device=continuous.device
        )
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

    latent_step_norm = (z ** 2).mean(dim=-1) * mask
    latent_reg = (latent_step_norm.sum(dim=1) / valid_per_sample).mean()

    total = cont_weight * cont_loss + cat_weight * cat_loss + latent_reg_weight * latent_reg
    metrics = {
        "total_loss": float(total.detach().item()),
        "cont_loss": float(cont_loss.detach().item()),
        "cat_loss": float(cat_loss.detach().item()),
    }
    return total, metrics


def compute_flow_step_loss(
    flow_module: nn.Module,
    z_1: torch.Tensor,
    typology_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    sigma_min: float = 1e-4,
    cfg_dropout_prob: float = 0.10,
    null_class_id: int = 5,
    apply_cfg_dropout: bool = True,
) -> torch.Tensor:
    """Compute masked OT Flow Matching loss by calling `flow_module(...)` directly."""
    bsz, seq_len, _ = z_1.shape
    device = z_1.device
    dtype = z_1.dtype
    mask = attention_mask.to(dtype=dtype)

    t = torch.rand((bsz,), device=device, dtype=dtype)
    z_0 = torch.randn_like(z_1) * mask.unsqueeze(-1)

    t_view = t.view(bsz, 1, 1)
    one_minus_sigma = 1.0 - sigma_min
    z_t = (1.0 - one_minus_sigma * t_view) * z_0 + t_view * z_1
    target_v = (z_1 - one_minus_sigma * z_0) * mask.unsqueeze(-1)

    cond_ids = typology_ids.long().clone()
    if apply_cfg_dropout and cfg_dropout_prob > 0.0:
        drop_mask = torch.rand((bsz,), device=device) < cfg_dropout_prob
        cond_ids = torch.where(
            drop_mask,
            torch.full_like(cond_ids, null_class_id),
            cond_ids,
        )

    pred_v = flow_module(z_t, t, cond_ids, attention_mask=mask)
    step_mse = ((pred_v - target_v) ** 2).mean(dim=-1) * mask
    valid_per_sample = mask.sum(dim=1).clamp(min=1.0)
    return (step_mse.sum(dim=1) / valid_per_sample).mean()


def _unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap Opacus `GradSampleModule` and remove active grad-sample hooks."""
    if hasattr(module, "remove_hooks"):
        module.remove_hooks()
    return module._module if hasattr(module, "_module") else module


def _release_grad_sample_buffers(*modules: nn.Module) -> None:
    """Drop Opacus per-sample gradient buffers and free memory between DP stages.

    With `grad_sample_mode="hooks"` Opacus stores a `_current_grad_sample` tensor on
    every parameter (batch_size x num_params). Those buffers outlive the stage and
    would otherwise sit next to the next stage's buffers, which is what exhausts RAM
    when the autoencoder hands over to flow matching on the full dataset.
    """
    for module in modules:
        for param in module.parameters():
            if hasattr(param, "_current_grad_sample"):
                param._current_grad_sample = None
        if hasattr(module, "_module"):
            for param in module._module.parameters():
                if hasattr(param, "_current_grad_sample"):
                    param._current_grad_sample = None
    gc.collect()


def train_autoencoder(
    ae_model: LatentAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    device: torch.device | str = "cpu",
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dp_enabled: bool = False,
    target_epsilon: float = 0.25,
    target_delta: float = 5e-6,
    max_grad_norm: float = 1.0,
    noise_multiplier: float | None = None,
    accountant: str = "rdp",
    poisson_sampling: bool = True,
    secure_mode: bool = False,
    grad_sample_mode: str = "hooks",
) -> tuple[LatentAutoencoder, dict[str, list[float]], PrivacyEngine | None]:
    """Train `LatentAutoencoder` with optional Opacus DP-SGD."""
    dev = torch.device(device)
    ae_model = ae_model.to(dev)
    optimizer = torch.optim.AdamW(ae_model.parameters(), lr=lr, weight_decay=weight_decay)

    privacy_engine: PrivacyEngine | None = None
    active_model: nn.Module = ae_model
    active_loader = train_loader
    num_epochs = max(1, int(epochs))

    if dp_enabled:
        print(f"[AE] Attaching Opacus PrivacyEngine (epochs={num_epochs}, target_eps={target_epsilon})...", flush=True)
        t_dp = time.perf_counter()
        active_model, optimizer, active_loader, privacy_engine = attach_privacy_engine(
            module=ae_model,
            optimizer=optimizer,
            data_loader=train_loader,
            epochs=num_epochs,
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            max_grad_norm=max_grad_norm,
            noise_multiplier=noise_multiplier,
            accountant=accountant,
            poisson_sampling=poisson_sampling,
            secure_mode=secure_mode,
            grad_sample_mode=grad_sample_mode,
        )
        print(f"[AE] PrivacyEngine ready in {time.perf_counter() - t_dp:.1f}s.", flush=True)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "epsilon": []}

    for epoch_idx in range(num_epochs):
        t_ep = time.perf_counter()
        active_model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in active_loader:
            if batch["continuous"].shape[0] == 0:
                continue
            cont = batch["continuous"].to(dev)
            cat = batch["categorical"].to(dev)
            mask = batch["attention_mask"].to(dev)

            optimizer.zero_grad()
            loss, _ = compute_ae_step_loss(active_model, cont, cat, mask)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().item())
            n_batches += 1

        history["train_loss"].append(total_loss / max(1, n_batches))
        if privacy_engine is not None:
            history["epsilon"].append(float(privacy_engine.get_epsilon(delta=target_delta)))

        if val_loader is not None:
            val_loss = evaluate_autoencoder(active_model, val_loader, dev)
            history["val_loss"].append(val_loss)

        elapsed = time.perf_counter() - t_ep
        val_str = f" | val_loss={history['val_loss'][-1]:.4f}" if history["val_loss"] else ""
        eps_str = f" | eps={history['epsilon'][-1]:.4f}" if history["epsilon"] else ""
        print(
            f"[AE] epoch {epoch_idx + 1}/{num_epochs} ({elapsed:.1f}s) | "
            f"train_loss={history['train_loss'][-1]:.4f}{val_str}{eps_str}",
            flush=True,
        )

    clean_ae = _unwrap_module(active_model)
    assert isinstance(clean_ae, LatentAutoencoder)
    return clean_ae, history, privacy_engine


@torch.no_grad()
def evaluate_autoencoder(
    ae_module: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluate average masked reconstruction loss on a validation loader."""
    was_training = ae_module.training
    ae_module.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in val_loader:
        if batch["continuous"].shape[0] == 0:
            continue
        cont = batch["continuous"].to(device)
        cat = batch["categorical"].to(device)
        mask = batch["attention_mask"].to(device)
        loss, _ = compute_ae_step_loss(ae_module, cont, cat, mask)
        total_loss += float(loss.item())
        n_batches += 1
    if was_training:
        ae_module.train()
    return total_loss / max(1, n_batches)


def train_flow_matching(
    flow_matcher: TemporalFlowMatcher,
    ae_model: LatentAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    device: torch.device | str = "cpu",
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dp_enabled: bool = True,
    target_epsilon: float = 0.75,
    target_delta: float = 5e-6,
    max_grad_norm: float = 1.0,
    noise_multiplier: float | None = None,
    accountant: str = "rdp",
    poisson_sampling: bool = True,
    secure_mode: bool = False,
    grad_sample_mode: str = "hooks",
) -> tuple[TemporalFlowMatcher, dict[str, list[float]], PrivacyEngine | None]:
    """Train `TemporalFlowMatcher` over frozen AE latents under optional Opacus DP-SGD."""
    dev = torch.device(device)
    ae_model = ae_model.to(dev)
    ae_model.eval()
    for param in ae_model.parameters():
        param.requires_grad_(False)

    flow_matcher = flow_matcher.to(dev)
    optimizer = torch.optim.AdamW(flow_matcher.parameters(), lr=lr, weight_decay=weight_decay)

    privacy_engine: PrivacyEngine | None = None
    active_model: nn.Module = flow_matcher
    active_loader = train_loader
    num_epochs = max(1, int(epochs))

    if dp_enabled:
        print(f"[FM] Attaching Opacus PrivacyEngine (epochs={num_epochs}, target_eps={target_epsilon})...", flush=True)
        t_dp = time.perf_counter()
        active_model, optimizer, active_loader, privacy_engine = attach_privacy_engine(
            module=flow_matcher,
            optimizer=optimizer,
            data_loader=train_loader,
            epochs=num_epochs,
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            max_grad_norm=max_grad_norm,
            noise_multiplier=noise_multiplier,
            accountant=accountant,
            poisson_sampling=poisson_sampling,
            secure_mode=secure_mode,
            grad_sample_mode=grad_sample_mode,
        )
        print(f"[FM] PrivacyEngine ready in {time.perf_counter() - t_dp:.1f}s.", flush=True)

    sigma_min = flow_matcher.sigma_min
    cfg_drop = flow_matcher.cfg_dropout_prob
    null_id = flow_matcher.null_class_id
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "epsilon": []}

    for epoch_idx in range(num_epochs):
        t_ep = time.perf_counter()
        active_model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in active_loader:
            if batch["continuous"].shape[0] == 0:
                continue
            cont = batch["continuous"].to(dev)
            cat = batch["categorical"].to(dev)
            mask = batch["attention_mask"].to(dev)
            typology = batch["window_typology"].to(dev)

            with torch.no_grad():
                z_1 = ae_model.encode(cont, cat, attention_mask=mask)

            optimizer.zero_grad()
            loss = compute_flow_step_loss(
                active_model,
                z_1=z_1,
                typology_ids=typology,
                attention_mask=mask,
                sigma_min=sigma_min,
                cfg_dropout_prob=cfg_drop,
                null_class_id=null_id,
                apply_cfg_dropout=True,
            )
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().item())
            n_batches += 1

        history["train_loss"].append(total_loss / max(1, n_batches))
        if privacy_engine is not None:
            history["epsilon"].append(float(privacy_engine.get_epsilon(delta=target_delta)))

        if val_loader is not None:
            val_loss = evaluate_flow_matching(
                active_model,
                ae_model=ae_model,
                val_loader=val_loader,
                device=dev,
                sigma_min=sigma_min,
                null_class_id=null_id,
            )
            history["val_loss"].append(val_loss)

        elapsed = time.perf_counter() - t_ep
        val_str = f" | val_loss={history['val_loss'][-1]:.4f}" if history["val_loss"] else ""
        eps_str = f" | eps={history['epsilon'][-1]:.4f}" if history["epsilon"] else ""
        print(
            f"[FM] epoch {epoch_idx + 1}/{num_epochs} ({elapsed:.1f}s) | "
            f"train_loss={history['train_loss'][-1]:.4f}{val_str}{eps_str}",
            flush=True,
        )

    clean_fm = _unwrap_module(active_model)
    assert isinstance(clean_fm, TemporalFlowMatcher)
    return clean_fm, history, privacy_engine


@torch.no_grad()
def evaluate_flow_matching(
    flow_module: nn.Module,
    ae_model: LatentAutoencoder,
    val_loader: DataLoader,
    device: torch.device,
    sigma_min: float = 1e-4,
    null_class_id: int = 5,
) -> float:
    """Evaluate average OT flow velocity MSE on a validation loader."""
    was_training = flow_module.training
    flow_module.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in val_loader:
        if batch["continuous"].shape[0] == 0:
            continue
        cont = batch["continuous"].to(device)
        cat = batch["categorical"].to(device)
        mask = batch["attention_mask"].to(device)
        typology = batch["window_typology"].to(device)
        z_1 = ae_model.encode(cont, cat, attention_mask=mask)
        loss = compute_flow_step_loss(
            flow_module,
            z_1=z_1,
            typology_ids=typology,
            attention_mask=mask,
            sigma_min=sigma_min,
            cfg_dropout_prob=0.0,
            null_class_id=null_class_id,
            apply_cfg_dropout=False,
        )
        total_loss += float(loss.item())
        n_batches += 1
    if was_training:
        flow_module.train()
    return total_loss / max(1, n_batches)


@torch.no_grad()
def generate_synthetic_sequences(
    ae_model: LatentAutoencoder,
    flow_matcher: TemporalFlowMatcher,
    num_samples: int,
    seq_len: int,
    typology_ids: torch.Tensor | int,
    guidance_scale: float = 2.0,
    ode_solver: str = "euler",
    ode_steps: int = 50,
    attention_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Generate guided synthetic sequences from noise using CFG ODE integration + AE decoding."""
    dev = torch.device(device)
    ae_model = ae_model.to(dev).eval()
    flow_matcher = flow_matcher.to(dev).eval()

    generator = None
    if seed is not None:
        generator = torch.Generator(device=dev)
        generator.manual_seed(int(seed))

    if isinstance(typology_ids, int):
        cond_ids = torch.full((num_samples,), typology_ids, dtype=torch.long, device=dev)
    else:
        cond_ids = typology_ids.to(device=dev, dtype=torch.long)

    mask = (
        torch.ones((num_samples, seq_len), dtype=torch.float32, device=dev)
        if attention_mask is None
        else attention_mask.to(device=dev, dtype=torch.float32)
    )

    z_hat = flow_matcher.sample_latents(
        num_samples=num_samples,
        seq_len=seq_len,
        typology_ids=cond_ids,
        guidance_scale=guidance_scale,
        ode_solver=ode_solver,
        ode_steps=ode_steps,
        attention_mask=mask,
        device=dev,
        generator=generator,
    )
    cont_hat, cat_tokens = ae_model.decode_to_tokens(z_hat, attention_mask=mask)
    return {
        "latents": z_hat.cpu(),
        "continuous": cont_hat.cpu(),
        "categorical": cat_tokens.cpu(),
        "attention_mask": mask.cpu(),
        "typology_ids": cond_ids.cpu(),
    }


def train_dp_tfm_pipeline(
    config: dict[str, Any],
    save_dir: str | Path | None = None,
    ae_epochs_override: int | None = None,
    epochs_override: int | None = None,
    epsilon_override: float | None = None,
    batch_size_override: int | None = None,
    num_synthetic_per_typology: int = 16,
) -> dict[str, Any]:
    """End-to-end Stage 2 training runner loading `data/processed/` artifacts."""
    proj_cfg = config.get("project", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    priv_cfg = config.get("privacy", {})
    train_cfg = config.get("training", {})

    seed = int(proj_cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(proj_cfg.get("device", "auto")))
    print(f"[Pipeline] Using device={device}", flush=True)

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    # Training never touches `test.pt`; skipping it saves ~290 MB of resident tensors.
    datasets, _, metadata = load_processed_artifacts(processed_dir, splits=("train", "val"))
    if "train" not in datasets:
        raise RuntimeError(f"Training dataset 'train.pt' not found in {processed_dir}")

    batch_size = int(
        batch_size_override if batch_size_override is not None else train_cfg.get("batch_size", 256)
    )
    num_workers = int(train_cfg.get("num_workers", 0))
    train_loader = create_dataloader(
        datasets["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = (
        create_dataloader(
            datasets["val"], batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        if "val" in datasets
        else None
    )

    continuous_dim = len(metadata["continuous_cols"])
    vocab_sizes = [int(metadata["vocab_sizes"][col]) for col in metadata["categorical_cols"]]
    seq_len = int(metadata.get("sequence_length", data_cfg.get("sequence_length", 32)))

    ae_model = LatentAutoencoder(
        continuous_dim=continuous_dim,
        vocab_sizes=vocab_sizes,
        cat_embed_dim=int(model_cfg.get("cat_embed_dim", 16)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        latent_dim=int(model_cfg.get("latent_dim", 64)),
        num_layers=int(model_cfg.get("ae_num_layers", 2)),
    )

    velocity_net = TemporalVelocityNet(
        latent_dim=int(model_cfg.get("latent_dim", 64)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_layers=int(model_cfg.get("num_layers", 4)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 32)),
        num_typologies=int(model_cfg.get("num_typologies", 5)),
        max_seq_len=max(seq_len, 128),
    )
    flow_matcher = TemporalFlowMatcher(
        velocity_net=velocity_net,
        sigma_min=float(model_cfg.get("sigma_min", 1e-4)),
        cfg_dropout_prob=float(model_cfg.get("cfg_dropout_prob", 0.10)),
    )

    dp_enabled = bool(priv_cfg.get("enabled", True))
    dp_ae = bool(priv_cfg.get("dp_autoencoder", True)) and dp_enabled
    total_epsilon = float(
        epsilon_override if epsilon_override is not None else priv_cfg.get("target_epsilon", 1.0)
    )
    target_delta = float(priv_cfg.get("target_delta", 5e-6))
    ae_frac = float(priv_cfg.get("ae_epsilon_fraction", 0.25))
    ae_eps = total_epsilon * ae_frac if dp_ae else total_epsilon
    fm_eps = total_epsilon * (1.0 - ae_frac) if dp_ae else total_epsilon

    ae_epochs = int(
        ae_epochs_override if ae_epochs_override is not None else train_cfg.get("ae_epochs", 10)
    )
    fm_epochs = int(
        epochs_override if epochs_override is not None else train_cfg.get("epochs", 50)
    )
    lr = float(train_cfg.get("learning_rate", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    max_grad_norm = float(priv_cfg.get("max_grad_norm", 1.0))
    noise_mult = priv_cfg.get("noise_multiplier", None)
    accountant = str(priv_cfg.get("accountant", "rdp"))
    poisson = bool(priv_cfg.get("poisson_sampling", True))
    secure_mode = bool(priv_cfg.get("secure_mode", False))
    grad_sample_mode = str(priv_cfg.get("grad_sample_mode", "hooks"))

    tracker = DPPrivacyTracker(
        target_epsilon=total_epsilon,
        target_delta=target_delta,
        accountant_type=accountant,
    )

    ae_model, ae_hist, ae_engine = train_autoencoder(
        ae_model=ae_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=ae_epochs,
        lr=lr,
        weight_decay=wd,
        dp_enabled=dp_ae,
        target_epsilon=ae_eps,
        target_delta=target_delta,
        max_grad_norm=max_grad_norm,
        noise_multiplier=noise_mult,
        accountant=accountant,
        poisson_sampling=poisson,
        secure_mode=secure_mode,
        grad_sample_mode=grad_sample_mode,
    )
    if ae_engine is not None:
        tracker.register_engine("autoencoder", ae_engine)

    # Free the autoencoder's per-sample gradient buffers before the flow stage.
    _release_grad_sample_buffers(ae_model)
    if ae_engine is not None:
        _release_grad_sample_buffers(getattr(ae_engine, "module", ae_model))

    flow_matcher, fm_hist, fm_engine = train_flow_matching(
        flow_matcher=flow_matcher,
        ae_model=ae_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=fm_epochs,
        lr=lr,
        weight_decay=wd,
        dp_enabled=dp_enabled,
        target_epsilon=fm_eps,
        target_delta=target_delta,
        max_grad_norm=max_grad_norm,
        noise_multiplier=noise_mult,
        accountant=accountant,
        poisson_sampling=poisson,
        secure_mode=secure_mode,
        grad_sample_mode=grad_sample_mode,
    )
    if fm_engine is not None:
        tracker.register_engine("flow_matching", fm_engine)

    # Generate CFG-steered synthetic samples across legit and rare fraud typologies.
    print("[Pipeline] Generating synthetic samples...", flush=True)
    t_gen = time.perf_counter()
    num_typologies = int(model_cfg.get("num_typologies", 5))
    cond_list = []
    for tid in range(num_typologies):
        cond_list.append(torch.full((num_synthetic_per_typology,), tid, dtype=torch.long))
    synth_typologies = torch.cat(cond_list, dim=0)
    synthetic_samples = generate_synthetic_sequences(
        ae_model=ae_model,
        flow_matcher=flow_matcher,
        num_samples=len(synth_typologies),
        seq_len=seq_len,
        typology_ids=synth_typologies,
        guidance_scale=float(model_cfg.get("cfg_guidance_scale", 2.0)),
        ode_solver=str(model_cfg.get("ode_solver", "euler")),
        ode_steps=int(model_cfg.get("ode_steps", 50)),
        device=device,
        seed=seed,
    )
    print(f"[Pipeline] Synthetic samples generated in {time.perf_counter() - t_gen:.1f}s.", flush=True)

    privacy_summary = tracker.summary() if dp_enabled else {"enabled": False}
    summary: dict[str, Any] = {
        "device": str(device),
        "dp_enabled": dp_enabled,
        "privacy": privacy_summary,
        "autoencoder_history": ae_hist,
        "flow_matching_history": fm_hist,
        "synthetic_shape": {
            "continuous": list(synthetic_samples["continuous"].shape),
            "categorical": list(synthetic_samples["categorical"].shape),
        },
    }

    out_dir = Path(save_dir or proj_cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ae_model.state_dict(), out_dir / "autoencoder.pt")
    torch.save(flow_matcher.state_dict(), out_dir / "flow_matcher.pt")
    torch.save(synthetic_samples, out_dir / "synthetic_samples.pt")
    with (out_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[Pipeline] Saved checkpoints and summary to {out_dir}.", flush=True)

    return summary