"""Zero-retrain Fisher-damped customer-trajectory unlearning / scrubbing."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import SparkovSequenceDataset
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher
from src.training.trainer import compute_ae_step_loss, compute_flow_step_loss


def _select_customer_subsets(
    dataset: SparkovSequenceDataset,
    target_cc_num: int | None = None,
    retain_sample_size: int = 256,
    seed: int = 42,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Identify forget indices for `target_cc_num` and a compact retain sample."""
    cc_arr = dataset.cc_num.detach().cpu().numpy()
    if len(cc_arr) == 0:
        raise ValueError("Cannot unlearn from an empty dataset.")

    if target_cc_num is None:
        unique_cards, counts = np.unique(cc_arr, return_counts=True)
        # Pick a representative customer with multiple windows.
        target_cc_num = int(unique_cards[int(np.argmax(counts))])

    forget_idx = np.flatnonzero(cc_arr == int(target_cc_num))
    if len(forget_idx) == 0:
        raise ValueError(f"Target customer cc_num={target_cc_num} not found in dataset.")

    retain_candidates = np.flatnonzero(cc_arr != int(target_cc_num))
    if len(retain_candidates) == 0:
        raise ValueError("Dataset contains only the target customer; no retain samples available.")

    rng = np.random.default_rng(seed)
    n_retain = min(len(retain_candidates), int(retain_sample_size))
    retain_idx = rng.choice(retain_candidates, size=n_retain, replace=False)

    return (
        int(target_cc_num),
        torch.as_tensor(forget_idx, dtype=torch.long),
        torch.as_tensor(retain_idx, dtype=torch.long),
    )


def _compute_diagonal_fisher(
    model: nn.Module,
    loss_fn: Any,
    batch_indices: torch.Tensor,
    chunk_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Estimate diagonal Fisher information on retain samples via squared gradients."""
    fisher: dict[str, torch.Tensor] = {
        name: torch.zeros_like(param)
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    n_total = len(batch_indices)
    n_chunks = 0
    model.eval()
    for start in range(0, n_total, chunk_size):
        chunk = batch_indices[start : start + chunk_size]
        model.zero_grad()
        loss = loss_fn(model, chunk)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[name] += param.grad.detach() ** 2
        n_chunks += 1

    model.zero_grad()
    denom = float(max(1, n_chunks))
    for name in fisher:
        fisher[name] /= denom
    return fisher


def _apply_fisher_scrub_step(
    model: nn.Module,
    fisher: dict[str, torch.Tensor],
    forget_loss_fn: Any,
    retain_loss_fn: Any,
    forget_idx: torch.Tensor,
    retain_idx: torch.Tensor,
    lr: float,
    damping: float,
    retain_weight: float,
    max_update_norm: float = 0.5,
) -> None:
    """Perform one Fisher-damped ascent step on forget set plus retain-anchoring step."""
    model.zero_grad()
    forget_loss = forget_loss_fn(model, forget_idx)
    forget_loss.backward()
    forget_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }

    model.zero_grad()
    retain_loss = retain_loss_fn(model, retain_idx)
    retain_loss.backward()
    retain_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    model.zero_grad()

    with torch.no_grad():
        total_sq_norm = 0.0
        deltas: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            g_f = forget_grads.get(name)
            g_r = retain_grads.get(name)
            if g_f is None:
                continue
            inv_fisher = 1.0 / (fisher[name] + damping)
            # Ascend on forget loss (+g_f), descend on retain loss (-retain_weight * g_r).
            step_vec = g_f - (retain_weight * g_r if g_r is not None else 0.0)
            delta = lr * inv_fisher * step_vec
            deltas[name] = delta
            total_sq_norm += float((delta ** 2).sum().item())

        update_norm = float(np.sqrt(total_sq_norm))
        clip_coef = min(1.0, max_update_norm / max(update_norm, 1e-12))
        for name, param in model.named_parameters():
            if name in deltas:
                param.add_(deltas[name] * clip_coef)


@torch.no_grad()
def _eval_subset_losses(
    ae_model: LatentAutoencoder,
    flow_matcher: TemporalFlowMatcher,
    dataset: SparkovSequenceDataset,
    indices: torch.Tensor,
    device: torch.device,
    seed: int = 42,
) -> tuple[float, float]:
    cont = dataset.continuous[indices].to(device)
    cat = dataset.categorical[indices].to(device)
    mask = dataset.attention_mask[indices].to(device)
    typology = dataset.window_typology[indices].to(device)

    ae_loss, _ = compute_ae_step_loss(ae_model, cont, cat, mask)
    z_1 = ae_model.encode(cont, cat, attention_mask=mask)

    torch.manual_seed(seed)
    fm_loss = compute_flow_step_loss(
        flow_matcher,
        z_1=z_1,
        typology_ids=typology,
        attention_mask=mask,
        sigma_min=flow_matcher.sigma_min,
        cfg_dropout_prob=0.0,
        null_class_id=flow_matcher.null_class_id,
        apply_cfg_dropout=False,
    )
    return float(ae_loss.item()), float(fm_loss.item())


def scrub_customer_trajectory(
    ae_model: LatentAutoencoder,
    flow_matcher: TemporalFlowMatcher,
    train_dataset: SparkovSequenceDataset,
    target_cc_num: int | None = None,
    retain_sample_size: int = 256,
    scrub_steps: int = 3,
    lr: float = 5e-4,
    damping: float = 1e-2,
    retain_weight: float = 0.5,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> tuple[LatentAutoencoder, TemporalFlowMatcher, dict[str, Any]]:
    """Remove a customer trajectory's influence via Fisher-damped scrubbing without full retrain."""
    dev = torch.device(device)
    ae_scrubbed = copy.deepcopy(ae_model).to(dev)
    fm_scrubbed = copy.deepcopy(flow_matcher).to(dev)

    cc_id, forget_idx, retain_idx = _select_customer_subsets(
        train_dataset,
        target_cc_num=target_cc_num,
        retain_sample_size=retain_sample_size,
        seed=seed,
    )

    pre_forget_ae, pre_forget_fm = _eval_subset_losses(
        ae_scrubbed, fm_scrubbed, train_dataset, forget_idx, dev, seed=seed
    )
    pre_retain_ae, pre_retain_fm = _eval_subset_losses(
        ae_scrubbed, fm_scrubbed, train_dataset, retain_idx, dev, seed=seed
    )

    def ae_loss_on_indices(model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
        loss, _ = compute_ae_step_loss(
            model,
            train_dataset.continuous[idx].to(dev),
            train_dataset.categorical[idx].to(dev),
            train_dataset.attention_mask[idx].to(dev),
        )
        return loss

    def fm_loss_on_indices(model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
        cont = train_dataset.continuous[idx].to(dev)
        cat = train_dataset.categorical[idx].to(dev)
        mask = train_dataset.attention_mask[idx].to(dev)
        typology = train_dataset.window_typology[idx].to(dev)
        with torch.no_grad():
            z_1 = ae_scrubbed.encode(cont, cat, attention_mask=mask)
        torch.manual_seed(seed)
        return compute_flow_step_loss(
            model,
            z_1=z_1,
            typology_ids=typology,
            attention_mask=mask,
            sigma_min=flow_matcher.sigma_min,
            cfg_dropout_prob=0.0,
            null_class_id=flow_matcher.null_class_id,
            apply_cfg_dropout=False,
        )

    t_start = time.perf_counter()

    # 1. Scrub Latent Autoencoder using diagonal Fisher estimated on retain batch.
    for p in ae_scrubbed.parameters():
        p.requires_grad_(True)
    ae_fisher = _compute_diagonal_fisher(ae_scrubbed, ae_loss_on_indices, retain_idx)
    for _ in range(max(1, int(scrub_steps))):
        _apply_fisher_scrub_step(
            model=ae_scrubbed,
            fisher=ae_fisher,
            forget_loss_fn=ae_loss_on_indices,
            retain_loss_fn=ae_loss_on_indices,
            forget_idx=forget_idx,
            retain_idx=retain_idx,
            lr=lr,
            damping=damping,
            retain_weight=retain_weight,
        )

    # 2. Scrub Temporal Flow Matcher using diagonal Fisher estimated on retain batch.
    ae_scrubbed.eval()
    for p in ae_scrubbed.parameters():
        p.requires_grad_(False)
    for p in fm_scrubbed.parameters():
        p.requires_grad_(True)

    fm_fisher = _compute_diagonal_fisher(fm_scrubbed, fm_loss_on_indices, retain_idx)
    for _ in range(max(1, int(scrub_steps))):
        _apply_fisher_scrub_step(
            model=fm_scrubbed,
            fisher=fm_fisher,
            forget_loss_fn=fm_loss_on_indices,
            retain_loss_fn=fm_loss_on_indices,
            forget_idx=forget_idx,
            retain_idx=retain_idx,
            lr=lr,
            damping=damping,
            retain_weight=retain_weight,
        )

    scrub_elapsed = time.perf_counter() - t_start

    post_forget_ae, post_forget_fm = _eval_subset_losses(
        ae_scrubbed, fm_scrubbed, train_dataset, forget_idx, dev, seed=seed
    )
    post_retain_ae, post_retain_fm = _eval_subset_losses(
        ae_scrubbed, fm_scrubbed, train_dataset, retain_idx, dev, seed=seed
    )

    report = {
        "target_cc_num": cc_id,
        "num_forget_windows": int(len(forget_idx)),
        "num_retain_probe_windows": int(len(retain_idx)),
        "total_train_windows": int(len(train_dataset)),
        "fraction_of_train_scrubbed": float(len(forget_idx) / max(1, len(train_dataset))),
        "scrub_steps": int(scrub_steps),
        "scrub_wall_time_seconds": float(scrub_elapsed),
        "pre_scrub": {
            "forget_ae_loss": pre_forget_ae,
            "forget_fm_loss": pre_forget_fm,
            "retain_ae_loss": pre_retain_ae,
            "retain_fm_loss": pre_retain_fm,
        },
        "post_scrub": {
            "forget_ae_loss": post_forget_ae,
            "forget_fm_loss": post_forget_fm,
            "retain_ae_loss": post_retain_ae,
            "retain_fm_loss": post_retain_fm,
        },
        "deltas": {
            "forget_ae_loss_delta": float(post_forget_ae - pre_forget_ae),
            "forget_fm_loss_delta": float(post_forget_fm - pre_forget_fm),
            "retain_ae_loss_delta": float(post_retain_ae - pre_retain_ae),
            "retain_fm_loss_delta": float(post_retain_fm - pre_retain_fm),
        },
    }
    return ae_scrubbed, fm_scrubbed, report
