"""Unit tests for Stage 2 Latent Autoencoder, Temporal Flow Matching, CFG, and Opacus DP-SGD."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from opacus.accountants import RDPAccountant

from src.data.dataset import SparkovSequenceDataset, create_dataloader
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher, TemporalVelocityNet
from src.privacy.dp_engine import (
    DPPrivacyTracker,
    step_rdp_accountant,
    validate_dp_compatibility,
)
from src.training.trainer import (
    compute_ae_step_loss,
    compute_flow_step_loss,
    generate_synthetic_sequences,
    train_autoencoder,
    train_flow_matching,
)
from src.utils.config import load_config


def _make_dummy_dataset(
    n_samples: int = 32,
    seq_len: int = 12,
    d_cont: int = 18,
    vocab_sizes: tuple[int, ...] = (15, 30, 10, 12),
) -> SparkovSequenceDataset:
    rng = np.random.default_rng(42)
    cont = rng.normal(size=(n_samples, seq_len, d_cont)).astype(np.float32)
    cat = np.stack(
        [rng.integers(0, v, size=(n_samples, seq_len), dtype=np.int64) for v in vocab_sizes],
        axis=-1,
    )
    mask = np.ones((n_samples, seq_len), dtype=np.float32)
    mask[:4, -3:] = 0.0
    cont[:4, -3:, :] = 0.0

    step_labels = np.zeros((n_samples, seq_len), dtype=np.int64)
    step_labels[:6, 0] = 1
    step_typologies = np.zeros((n_samples, seq_len), dtype=np.int64)
    step_typologies[:6, 0] = 2

    window_label = (step_labels.sum(axis=1) > 0).astype(np.int64)
    window_typology = np.where(window_label == 1, 2, 0).astype(np.int64)

    windows = {
        "continuous": cont,
        "categorical": cat,
        "attention_mask": mask,
        "step_labels": step_labels,
        "step_typologies": step_typologies,
        "timestamps": np.tile(np.arange(seq_len, dtype=np.int64) * 60 + 1_500_000_000, (n_samples, 1)),
        "window_label": window_label,
        "last_step_label": step_labels[:, -1],
        "window_typology": window_typology,
        "cc_num": np.arange(1000, 1000 + n_samples, dtype=np.int64),
        "subgroups": {
            "gender": np.array(["F" if i % 2 == 0 else "M" for i in range(n_samples)], dtype=object),
            "age_group": np.array(["25-44"] * n_samples, dtype=object),
        },
    }
    return SparkovSequenceDataset(windows)


def test_autoencoder_shapes_masking_and_opacus_layers() -> None:
    vocab_sizes = [15, 30, 10, 12]
    ae = LatentAutoencoder(
        continuous_dim=18,
        vocab_sizes=vocab_sizes,
        cat_embed_dim=8,
        hidden_dim=32,
        latent_dim=16,
        num_layers=2,
    )
    validate_dp_compatibility(ae)

    # Confirm LayerNorm is present and BatchNorm/Dropout are absent.
    modules = list(ae.modules())
    assert any(isinstance(m, nn.LayerNorm) for m in modules)
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.Dropout)) for m in modules)

    x_cont = torch.randn(4, 12, 18)
    x_cat = torch.randint(0, 10, (4, 12, 4))
    mask = torch.ones(4, 12)
    mask[0, 8:] = 0.0

    z, cont_hat, cat_logits = ae(x_cont, x_cat, attention_mask=mask)
    assert z.shape == (4, 12, 16)
    assert cont_hat.shape == (4, 12, 18)
    assert [lg.shape for lg in cat_logits] == [(4, 12, v) for v in vocab_sizes]
    assert torch.all(z[0, 8:] == 0.0)
    assert torch.all(cont_hat[0, 8:] == 0.0)

    loss, metrics = compute_ae_step_loss(ae, x_cont, x_cat, mask)
    assert torch.isfinite(loss)
    assert metrics["total_loss"] > 0.0
    loss.backward()


def test_flow_matching_cfg_guidance_and_ode_solvers() -> None:
    vnet = TemporalVelocityNet(
        latent_dim=16,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        time_embed_dim=16,
        num_typologies=5,
        max_seq_len=32,
    )
    fm = TemporalFlowMatcher(velocity_net=vnet, sigma_min=1e-4, cfg_dropout_prob=0.2)
    validate_dp_compatibility(fm)

    z_1 = torch.randn(4, 12, 16)
    mask = torch.ones(4, 12)
    mask[1, 10:] = 0.0
    typology = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    loss = compute_flow_step_loss(
        fm,
        z_1=z_1,
        typology_ids=typology,
        attention_mask=mask,
        sigma_min=fm.sigma_min,
        cfg_dropout_prob=fm.cfg_dropout_prob,
        null_class_id=fm.null_class_id,
    )
    assert torch.isfinite(loss)
    loss.backward()

    fm.eval()
    t = torch.full((4,), 0.5)
    v_uncond = fm.guided_velocity(z_1, t, typology, guidance_scale=0.0, attention_mask=mask)
    v_cond = fm.guided_velocity(z_1, t, typology, guidance_scale=1.0, attention_mask=mask)
    v_guided = fm.guided_velocity(z_1, t, typology, guidance_scale=3.0, attention_mask=mask)

    expected_guided = v_uncond + 3.0 * (v_cond - v_uncond)
    assert torch.allclose(v_guided, expected_guided, atol=1e-5)
    assert torch.all(v_guided[1, 10:] == 0.0)

    for solver in ("euler", "midpoint", "rk4"):
        gen = torch.Generator(device="cpu").manual_seed(7)
        samples = fm.sample_latents(
            num_samples=4,
            seq_len=12,
            typology_ids=2,
            guidance_scale=2.0,
            ode_solver=solver,
            ode_steps=4,
            attention_mask=mask,
            generator=gen,
        )
        assert samples.shape == (4, 12, 16)
        assert torch.all(torch.isfinite(samples))
        assert torch.all(samples[1, 10:] == 0.0)


def test_rdp_accountant_and_config_budget() -> None:
    cfg = load_config("config.yaml")
    assert cfg["model"]["normalization"] == "layer_norm"
    assert cfg["model"]["dropout"] == 0.0
    assert cfg["privacy"]["accountant"] == "rdp"
    assert cfg["privacy"]["target_epsilon"] <= 1.0
    assert cfg["privacy"]["target_delta"] < 1e-5
    assert cfg["training"]["num_workers"] == 0

    acc = RDPAccountant()
    step_rdp_accountant(acc, noise_multiplier=1.5, sample_rate=0.05, num_steps=5)
    eps1 = acc.get_epsilon(delta=5e-6)
    step_rdp_accountant(acc, noise_multiplier=1.5, sample_rate=0.05, num_steps=5)
    eps2 = acc.get_epsilon(delta=5e-6)
    assert eps1 > 0.0
    assert eps2 > eps1


def test_dp_sgd_end_to_end_training_and_generation() -> None:
    ds = _make_dummy_dataset(n_samples=32, seq_len=12, d_cont=18)
    loader = create_dataloader(ds, batch_size=16, shuffle=True, num_workers=0)
    assert loader.num_workers == 0

    ae = LatentAutoencoder(
        continuous_dim=18,
        vocab_sizes=[15, 30, 10, 12],
        cat_embed_dim=8,
        hidden_dim=32,
        latent_dim=16,
        num_layers=1,
    )
    vnet = TemporalVelocityNet(
        latent_dim=16,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        time_embed_dim=16,
        num_typologies=5,
        max_seq_len=32,
    )
    fm = TemporalFlowMatcher(velocity_net=vnet, sigma_min=1e-4, cfg_dropout_prob=0.1)

    tracker = DPPrivacyTracker(target_epsilon=1.0, target_delta=5e-6, accountant_type="rdp")

    ae, ae_hist, ae_engine = train_autoencoder(
        ae_model=ae,
        train_loader=loader,
        val_loader=loader,
        device="cpu",
        epochs=1,
        lr=1e-3,
        dp_enabled=True,
        target_epsilon=0.25,
        target_delta=5e-6,
        max_grad_norm=1.0,
        noise_multiplier=3.5,
        accountant="rdp",
    )
    assert ae_engine is not None
    tracker.register_engine("autoencoder", ae_engine)
    assert len(ae_hist["epsilon"]) == 1 and ae_hist["epsilon"][0] > 0.0

    fm, fm_hist, fm_engine = train_flow_matching(
        flow_matcher=fm,
        ae_model=ae,
        train_loader=loader,
        val_loader=loader,
        device="cpu",
        epochs=1,
        lr=1e-3,
        dp_enabled=True,
        target_epsilon=0.75,
        target_delta=5e-6,
        max_grad_norm=1.0,
        noise_multiplier=3.5,
        accountant="rdp",
    )
    assert fm_engine is not None
    tracker.register_engine("flow_matching", fm_engine)
    assert len(fm_hist["epsilon"]) == 1 and fm_hist["epsilon"][0] > 0.0

    priv_summary = tracker.summary()
    assert priv_summary["composed_epsilon"] > 0.0

    synth = generate_synthetic_sequences(
        ae_model=ae,
        flow_matcher=fm,
        num_samples=6,
        seq_len=12,
        typology_ids=1,
        guidance_scale=2.5,
        ode_solver="midpoint",
        ode_steps=4,
        device="cpu",
        seed=42,
    )
    assert synth["continuous"].shape == (6, 12, 18)
    assert synth["categorical"].shape == (6, 12, 4)
    assert torch.all(torch.isfinite(synth["continuous"]))
