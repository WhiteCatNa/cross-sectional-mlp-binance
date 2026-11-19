"""Small synthetic checks for frozen ablation loss, chronology and interface."""
import sys
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tft_ablation_models as ablation
from xs_models import listnet_loss, portfolio_weights, xs_bins


class LastFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))

    def forward(self, x, day, coin, n_days):
        return {'pred': (x[:, -1, :1] * self.weight).expand(-1, 7)}


def test_blocks_respect_calendar_gaps_and_feature_only_predecessor():
    dates = pd.DatetimeIndex(['2024-01-01', '2024-01-02', '2024-01-04', '2024-01-05',
                              '2024-01-06', '2024-01-07'])
    adj = ablation._daily_adjacency(len(dates), dates)
    blocks = ablation._blocks(np.array([0, 1, 2, 3, 5]), adj, batch_days=2)
    assert [(x.tolist(), c) for x, c in blocks] == [([0, 1], None), ([2, 3], None), ([5], 4)]
    with pytest.raises(ValueError, match='timestamps'):
        ablation._daily_adjacency(len(dates), dates[::-1])


def test_turnover_has_first_day_cost_and_uses_only_real_previous_book():
    features = np.zeros((3, 6, 14), dtype=np.float32)
    features[:, :, 0] = [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [1, 2, 3, 4, 5, 0]]
    mask = np.ones((3, 6), dtype=bool)
    y = np.arange(3 * 6 * 7, dtype=np.float32).reshape(3, 6, 7) / 100
    y[1, 0, 2] = np.nan  # this coin remains in the inference/turnover portfolio
    model = LastFeatureModel()
    a = ablation._batch_loss(model, features, mask, y, np.array([1, 2]), 0, True)
    w = portfolio_weights(torch.tensor(features[:, :, 0] * 7), torch.tensor(mask))
    expected_cost = .0009 * ((w[1] - w[0]).abs().sum() + (w[2] - w[1]).abs().sum()) / 2
    torch.testing.assert_close(a[3], expected_cost)
    changed = y.copy()
    changed[0] = 1e8  # context labels must not influence any loss
    b = ablation._batch_loss(model, features, mask, changed, np.array([1, 2]), 0, True)
    for x, z in zip(a, b):
        torch.testing.assert_close(x, z)
    without_context = ablation._batch_loss(model, features, mask, y, np.array([1, 2]), None, True)
    expected_empty = .0009 * (w[1].abs().sum() + (w[2] - w[1]).abs().sum()) / 2
    torch.testing.assert_close(without_context[3], expected_empty)
    assert a[3] > without_context[3]
    a[0].backward()
    assert torch.isfinite(model.weight.grad)


def test_rank_uses_only_complete_seven_day_targets_and_mse_excludes_context():
    rng = np.random.default_rng(9)
    F = rng.normal(size=(3, 6, 14)).astype(np.float32)
    mask = np.ones((3, 6), dtype=bool)
    labels = rng.normal(size=(3, 6, 7)).astype(np.float32)
    labels[1, 0, 3] = np.nan
    labels[1, 1, 4] = np.inf
    actual = ablation._batch_loss(LastFeatureModel(), F, mask, labels, np.array([1, 2]), 0, True)
    pred = torch.tensor(F[1:, :, 0, None]).expand(-1, -1, 7)
    y = torch.tensor(labels[1:])
    valid_h = torch.isfinite(y)
    expected_mse = ((pred[valid_h] - y[valid_h]) ** 2).mean()
    valid_rank = mask[1:] & np.isfinite(labels[1:]).all(axis=2)
    sums = np.nan_to_num(labels[1:], nan=0., posinf=0., neginf=0.).sum(axis=2)
    bins = np.nan_to_num(xs_bins(sums, valid_rank))
    expected_rank = listnet_loss(pred.sum(dim=2), torch.tensor(bins, dtype=torch.float32), torch.tensor(valid_rank))
    torch.testing.assert_close(actual[1], expected_mse)
    torch.testing.assert_close(actual[2], expected_rank)
    torch.testing.assert_close(actual[0], actual[1] + .2 * actual[2] + 100 * actual[3])
    original = ablation._batch_loss(LastFeatureModel(), F, mask, labels, np.array([1, 2]), 0, False)
    torch.testing.assert_close(original[0], expected_mse)
    assert original[2] == 0 and original[3] == 0


@pytest.mark.parametrize('variant,channels', [('tft_original', 14), ('tft_rank_cost', 14),
                                               ('tft_rank_cost_state', 24)])
def test_tft_fit_predict_smoke_and_history(variant, channels):
    rng = np.random.default_rng(21)
    F = rng.normal(size=(11, 6, channels)).astype(np.float32)
    mask = np.ones((11, 6), dtype=bool)
    mask[9, 5] = False
    Yz = rng.normal(size=(11, 6, 7)).astype(np.float32)
    Yz[9] = np.nan  # labels must never affect inference
    timestamps = pd.date_range('2020-01-01', periods=11, freq='D')
    predictor = ablation.fit(variant, F, mask, Yz, np.arange(6), np.arange(6, 9),
                             seed=4, max_epochs=1, timestamps=timestamps)
    assert predictor.model.vsn.emb_w.shape == (channels, 16)
    assert predictor.model.dec1.attn.h == 4
    assert predictor.model.dec1.attn.drop.p == pytest.approx(.2)
    score, path = predictor(np.array([9, 10]), return_path=True)
    assert np.isfinite(score[0, :5]).all() and np.isnan(score[0, 5])
    np.testing.assert_allclose(score[0, :5], path[0, :5].sum(axis=-1), rtol=1e-6)
    assert predictor.epochs == predictor.best_epoch == 1 and predictor.seed == 4
    assert predictor.training_device == 'cpu'
    assert predictor.training_device_detail == 'cpu' and predictor.prediction_device == 'cpu'
    assert not predictor.early_stopped
    for stage in ('train', 'validation'):
        assert np.isfinite(list(predictor.history[0][stage].values())).all()


def test_rejects_unordered_or_overlapping_training_validation():
    F = np.ones((5, 6, 14), dtype=np.float32)
    mask = np.ones((5, 6), dtype=bool)
    y = np.ones((5, 6, 7), dtype=np.float32)
    with pytest.raises(ValueError, match='strictly precede'):
        ablation.fit('tft_original', F, mask, y, np.array([0, 2]), np.array([2, 3]), max_epochs=1)
    with pytest.raises(ValueError, match='ordered'):
        ablation.fit('tft_original', F, mask, y, np.array([1, 0]), np.array([3]), max_epochs=1)


def test_mps_unavailable_or_fallback_enabled_fails_without_silent_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='unavailable'):
        ablation.fit('tft_original', None, None, None, None, None, device='mps')
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(RuntimeError, match='fallback'):
        ablation.fit('tft_original', None, None, None, None, None, device='mps')
    with pytest.raises(ValueError, match='device must be'):
        ablation.fit('tft_original', None, None, None, None, None, device='cuda')


def test_requested_device_is_checked_against_actual_model(monkeypatch):
    class Unmoved(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def to(self, *args, **kwargs):
            return self  # simulate a failed move; metadata must not claim MPS

    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setattr(torch.mps, 'manual_seed', lambda seed: None)
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    monkeypatch.setattr(ablation.seq_models, 'build', lambda *args: Unmoved())
    F = np.ones((5, 6, 14), dtype=np.float32)
    mask = np.ones((5, 6), dtype=bool)
    labels = np.ones((5, 6, 7), dtype=np.float32)
    with pytest.raises(RuntimeError, match='actual model device'):
        ablation.fit('tft_original', F, mask, labels, np.array([0, 1]), np.array([2, 3]),
                     max_epochs=1, device='mps')


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
def test_mps_loss_gradients_match_cpu(monkeypatch):
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    rng = np.random.default_rng(7)
    F = rng.normal(size=(6, 6, 14)).astype(np.float32)
    mask = np.ones((6, 6), dtype=bool)
    labels = rng.normal(size=(6, 6, 7)).astype(np.float32)
    labels[1, 0, 2] = np.nan
    torch.manual_seed(3)
    cpu = ablation.seq_models.build('tft', 14, 6).eval()
    mps = copy.deepcopy(cpu).to('mps').eval()
    targets = np.array([1, 2])
    cpu_loss = ablation._batch_loss(cpu, F, mask, labels, targets, 0, True, device='cpu')
    mps_loss = ablation._batch_loss(mps, F, mask, labels, targets, 0, True, device='mps')
    for a, b in zip(cpu_loss, mps_loss):
        assert b.device.type == 'mps' and torch.isfinite(b)
        torch.testing.assert_close(a, b.cpu(), rtol=2e-4, atol=2e-5)
    cpu_loss[0].backward()
    mps_loss[0].backward()
    for (name_a, a), (name_b, b) in zip(cpu.named_parameters(), mps.named_parameters()):
        assert name_a == name_b
        assert a.grad is not None and b.grad is not None and torch.isfinite(b.grad).all()
        torch.testing.assert_close(a.grad, b.grad.cpu(), rtol=5e-3, atol=2e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
@pytest.mark.parametrize('variant,channels', [('tft_original', 14), ('tft_rank_cost', 14),
                                               ('tft_rank_cost_state', 24)])
def test_mps_fit_returns_cpu_model_and_seeded_prediction(monkeypatch, variant, channels):
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    rng = np.random.default_rng(7)
    F = rng.normal(size=(6, 6, channels)).astype(np.float32)
    mask = np.ones((6, 6), dtype=bool)
    labels = rng.normal(size=(6, 6, 7)).astype(np.float32)
    def train():
        return ablation.fit(variant, F, mask, labels, np.arange(3), np.arange(3, 5),
                            seed=7, max_epochs=1, device='mps')
    predictor = train()
    assert predictor.training_device == 'mps'
    assert predictor.training_device_detail.startswith('mps')
    assert predictor.prediction_device == 'cpu'
    assert all(p.device.type == 'cpu' for p in predictor.model.parameters())
    assert all(p.device.type == 'cpu' for p in predictor.model.state_dict().values())
    assert np.isfinite(predictor(np.array([5]))).all()
    assert np.isfinite(list(predictor.history[0]['train'].values())).all()
    assert np.isfinite(list(predictor.history[0]['validation'].values())).all()
    if variant == 'tft_rank_cost':
        again = train()
        np.testing.assert_allclose(predictor(np.array([5])), again(np.array([5])), rtol=1e-6, atol=1e-6)
