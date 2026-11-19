"""Frozen TFT ablation training, with causal feature-only turnover context."""
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import xs_seq_models as seq_models
from xs_models import listnet_loss, portfolio_weights, xs_bins
from xs_seq import HORIZON

VARIANTS = ('tft_original', 'tft_rank_cost', 'tft_rank_cost_state')
LR, BATCH_DAYS, PATIENCE, GRAD_CLIP = .001, 16, 5, 1.
COST_RATE, RANK_WEIGHT, COST_WEIGHT = .0009, .2, 100.


def _rows(rows, length, name):
    a = np.asarray(rows)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or not len(a):
        raise ValueError(f'{name} must be a nonempty 1D integer array')
    a = a.astype(np.int64, copy=False)
    if (a < 0).any() or (a >= length).any() or (np.diff(a) <= 0).any():
        raise ValueError(f'{name} must be ordered, unique, and within the panel')
    return a


def _daily_adjacency(length, timestamps):
    """Adjacent panel rows denote a calendar day only when timestamps say so.

    Without timestamps, the caller explicitly assumes a complete daily panel.
    """
    if timestamps is None:
        return np.ones(max(length - 1, 0), dtype=bool)
    dates = pd.DatetimeIndex(timestamps)
    if len(dates) != length or dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError('timestamps must be unique, ordered, complete and aligned with F')
    return np.asarray((dates[1:] - dates[:-1]) == pd.Timedelta(days=1))


def _blocks(rows, adjacent, batch_days=BATCH_DAYS):
    """Chronological targets in blocks of <=16 plus a feature-only predecessor."""
    split = np.flatnonzero((np.diff(rows) != 1) | ~adjacent[rows[:-1]]) + 1
    result = []
    for run in np.split(rows, split):
        for pos in range(0, len(run), batch_days):
            target = run[pos:pos + batch_days]
            first = int(target[0])
            context = first - 1 if first > 0 and adjacent[first - 1] else None
            result.append((target, context))
    return result


def _model_device(model):
    """Inspect actual parameters and buffers, requiring one concrete device."""
    devices = {tensor.device for tensor in (*model.parameters(), *model.buffers())}
    if len(devices) != 1:
        raise RuntimeError('model parameters and buffers must reside on one device')
    return next(iter(devices))


def _horizon_weights(gamma: float, device, dtype=torch.float32):
    if abs(float(gamma) - 1.0) < 1e-12:
        return None
    w = np.power(float(gamma), np.arange(HORIZON, dtype=np.float64))
    w = w * (HORIZON / w.sum())
    return torch.as_tensor(w, dtype=dtype, device=device)


def _prepare_block(F, mask, Yz, targets, context, augmented, *, device='cpu',
                   exec_mask=None, horizon_gamma=1.0):
    """Pre-stage sequence tensors, masks and ListNet target bins once per block."""
    rows = np.r_[context, targets] if context is not None else targets
    offset = int(context is not None)
    b = seq_models.make_batch(F, mask, rows)
    if not len(b['day']):
        return None
    for key in ('x', 'day', 'coin'):
        b[key] = b[key].to(device)
    target_sample = b['day'] >= offset
    day = b['day'][target_sample] - offset
    coin = b['coin'][target_sample]
    y = torch.as_tensor(Yz[targets], dtype=torch.float32, device=device)[day, coin]
    ok = torch.isfinite(y)
    y_clean = torch.where(ok, y, torch.zeros_like(y))
    h_weights = _horizon_weights(horizon_gamma, device=device, dtype=torch.float32)
    block = {
        'b': b,
        'rows_len': len(rows),
        'n_coins': mask.shape[1],
        'offset': offset,
        'target_sample': target_sample,
        'y_clean': y_clean,
        'ok': ok,
        'h_weights': h_weights,
    }
    if augmented:
        inference_mask = torch.as_tensor(mask[rows], dtype=torch.bool, device=device)
        target_y = np.asarray(Yz[targets])
        valid = mask[targets] & np.isfinite(target_y).all(axis=2)
        clean_y = np.nan_to_num(target_y, nan=0., posinf=0., neginf=0.)
        if h_weights is not None:
            hw_np = h_weights.detach().cpu().numpy()
            raw_sums = (clean_y * hw_np[None, None, :]).sum(axis=2)
        else:
            raw_sums = clean_y.sum(axis=2)
        sums = np.where(valid, raw_sums, 0.)
        bins = xs_bins(sums, valid)
        block['inference_mask'] = inference_mask
        block['bins'] = torch.as_tensor(np.nan_to_num(bins), dtype=torch.float32, device=device)
        block['valid'] = torch.as_tensor(valid, dtype=torch.bool, device=device)
        if exec_mask is not None:
            joint_mask = mask & np.asarray(exec_mask, dtype=bool)
            exec_valid = joint_mask[targets] & np.isfinite(target_y).all(axis=2)
            exec_sums = np.where(exec_valid, raw_sums, 0.)
            exec_bins = xs_bins(exec_sums, exec_valid)
            block['exec_inference_mask'] = torch.as_tensor(joint_mask[rows], dtype=torch.bool, device=device)
            block['exec_bins'] = torch.as_tensor(np.nan_to_num(exec_bins), dtype=torch.float32, device=device)
            block['exec_valid'] = torch.as_tensor(exec_valid, dtype=torch.bool, device=device)
    return block


def _prestaged_batch_loss(model, block, augmented, *, exec_loss_weight=0.5):
    """Compute MSE, ListNet ranking and turnover cost from a pre-staged block."""
    if block is None:
        return None
    b = block['b']
    pred = seq_models._forward(model, b)['pred']
    pred_target = pred[block['target_sample']]
    y_clean = block['y_clean'].to(dtype=pred.dtype)
    mse = seq_models.masked_mse(pred_target, y_clean, block['ok'])
    zero = pred.sum() * 0.
    rank_loss, cost = zero, zero
    if augmented:
        hw = block['h_weights']
        score = (pred * hw.to(dtype=pred.dtype)).sum(dim=1) if hw is not None else pred.sum(dim=1)
        grid = pred.new_zeros((block['rows_len'], block['n_coins']))
        grid[b['day'], b['coin']] = score
        offset = block['offset']
        weights = portfolio_weights(grid, block['inference_mask'])
        previous = weights[:-1] if offset else torch.cat((torch.zeros_like(weights[:1]), weights[:-1]), dim=0)
        current = weights[offset:]
        cost = COST_RATE * (current - previous).abs().sum(dim=1).mean()
        rank_loss = listnet_loss(grid[offset:], block['bins'].to(dtype=pred.dtype), block['valid'])
        if 'exec_inference_mask' in block and exec_loss_weight > 0:
            ew = portfolio_weights(grid, block['exec_inference_mask'])
            eprev = ew[:-1] if offset else torch.cat((torch.zeros_like(ew[:1]), ew[:-1]), dim=0)
            ecurr = ew[offset:]
            ecost = COST_RATE * (ecurr - eprev).abs().sum(dim=1).mean()
            erank = listnet_loss(grid[offset:], block['exec_bins'].to(dtype=pred.dtype), block['exec_valid'])
            w_e = float(exec_loss_weight)
            cost = (1.0 - w_e) * cost + w_e * ecost
            rank_loss = (1.0 - w_e) * rank_loss + w_e * erank
    loss = mse + (RANK_WEIGHT * rank_loss + COST_WEIGHT * cost if augmented else zero)
    return loss, mse, rank_loss, cost


def _batch_loss(model, F, mask, Yz, targets, context, augmented, *, device='cpu',
                exec_mask=None, exec_loss_weight=0.5, horizon_gamma=1.0):
    """MSE and ranking exclude context labels; turnover uses inference mask."""
    block = _prepare_block(F, mask, Yz, targets, context, augmented,
                           device=device, exec_mask=exec_mask, horizon_gamma=horizon_gamma)
    return _prestaged_batch_loss(model, block, augmented, exec_loss_weight=exec_loss_weight)


def fit(variant, F, mask, Yz, tr_rows, va_rows, seed=0, max_epochs=40, *,
        timestamps=None, device='cpu', model_kind='tft', d_model=16, d_var=8,
        weight_decay=0.0, exec_mask=None, exec_loss_weight=0.5,
        early_stop_metric='loss', horizon_gamma=1.0):
    """Train one fixed arm; predict(rows, return_path=False) matches xs_seq_models.

    Timestamps must be supplied for panels with calendar gaps. If omitted, row
    neighbors are assumed to be consecutive calendar days. ``mask`` is the
    inference mask; individual missing labels only affect supervised losses.
    Training and validation use the requested CPU or MPS device; prediction
    and returned model state always use CPU. MPS never silently falls back.
    """
    if variant not in VARIANTS:
        raise ValueError(f'unknown variant: {variant}')
    if early_stop_metric not in ('loss', 'rank_cost'):
        raise ValueError(f'unknown early_stop_metric: {early_stop_metric}')
    device = torch.device(device)
    if device.type not in ('cpu', 'mps') or device.index is not None:
        raise ValueError('device must be cpu or mps without a device index')
    if device.type == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS was requested but is unavailable')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') not in ('', '0'):
            raise RuntimeError('MPS CPU fallback must be disabled')
    F, mask, Yz = np.asarray(F, dtype=np.float32), np.asarray(mask), np.asarray(Yz)
    expected_channels = 24 if variant == 'tft_rank_cost_state' else 14
    if F.ndim != 3 or F.shape[2] != expected_channels or mask.shape != F.shape[:2]:
        raise ValueError(f'expected F [days, coins, {expected_channels}] and matching mask')
    if mask.dtype != np.bool_ or Yz.shape != (*mask.shape, HORIZON):
        raise ValueError('mask must be boolean; Yz must have seven horizons per coin')
    if exec_mask is not None:
        exec_mask = np.asarray(exec_mask)
        if exec_mask.shape != mask.shape or exec_mask.dtype != np.bool_:
            raise ValueError('exec_mask must be boolean with same shape as mask')
    if not np.isfinite(F).all():
        raise ValueError('F must contain only finite values')
    if not isinstance(max_epochs, (int, np.integer)) or not 1 <= max_epochs <= 40:
        raise ValueError('max_epochs must be between 1 and 40')
    tr = _rows(tr_rows, len(F), 'tr_rows')
    va = _rows(va_rows, len(F), 'va_rows')
    if tr[-1] >= va[0]:
        raise ValueError('training rows must strictly precede validation rows')
    for name, rows in (('training', tr), ('validation', va)):
        if not (np.isfinite(Yz[rows]) & mask[rows, :, None]).any():
            raise ValueError(f'{name} has no valid target labels')
    adjacent = _daily_adjacency(len(F), timestamps)
    train_blocks, val_blocks = _blocks(tr, adjacent), _blocks(va, adjacent)
    torch.manual_seed(seed)
    if device.type == 'mps':
        torch.mps.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if model_kind == 'tft' and d_model == 16 and d_var == 8:
        model = seq_models.build('tft', F.shape[2], mask.shape[1]).to(device)
    else:
        model = seq_models.build(model_kind, F.shape[2], mask.shape[1], d=d_model, d_var=d_var).to(device)
    observed_training_device = _model_device(model)
    if observed_training_device.type != device.type:
        raise RuntimeError('actual model device differs from requested training device')
    if weight_decay > 0.0:
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=float(weight_decay))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=LR)
    augmented = variant != 'tft_original'
    staged_train = [
        (target, _prepare_block(F, mask, Yz, target, ctx, augmented,
                                device=device, exec_mask=exec_mask, horizon_gamma=horizon_gamma))
        for target, ctx in train_blocks
    ]
    staged_val = [
        (target, _prepare_block(F, mask, Yz, target, ctx, augmented,
                                device=device, exec_mask=exec_mask, horizon_gamma=horizon_gamma))
        for target, ctx in val_blocks
    ]
    best, best_loss, best_epoch, bad, history = None, np.inf, 0, 0, []

    def epoch(staged_blocks, training):
        model.train(training)
        totals, days = np.zeros(4), 0
        order = rng.permutation(len(staged_blocks)) if training else range(len(staged_blocks))
        for i in order:
            target, block = staged_blocks[i]
            with torch.set_grad_enabled(training):
                losses = _prestaged_batch_loss(model, block, augmented, exec_loss_weight=exec_loss_weight)
                if losses is None:
                    continue
                if not all(torch.isfinite(v).item() for v in losses):
                    raise ValueError('non-finite loss in TFT ablation')
                if training:
                    opt.zero_grad()
                    losses[0].backward()
                    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                    opt.step()
            totals += np.array([float(v.detach()) for v in losses]) * len(target)
            days += len(target)
        if not days:
            raise ValueError('no inference-eligible observations in split')
        return dict(zip(('loss', 'mse', 'listnet', 'turnover_cost'), (totals / days).tolist()))

    for ep in range(1, max_epochs + 1):
        train_metrics = epoch(staged_train, True)
        val_metrics = epoch(staged_val, False)
        history.append({'epoch': ep, 'train': train_metrics, 'validation': val_metrics})
        if early_stop_metric == 'rank_cost' and augmented:
            es_score = RANK_WEIGHT * val_metrics['listnet'] + COST_WEIGHT * val_metrics['turnover_cost']
        else:
            es_score = val_metrics['loss']
        if es_score < best_loss - 1e-6:
            best, best_loss, best_epoch, bad = copy.deepcopy(model.state_dict()), es_score, ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best)
    if _model_device(model) != observed_training_device:
        raise RuntimeError('model device changed during training')
    model.to('cpu')
    if _model_device(model).type != 'cpu':
        raise RuntimeError('prediction model must reside on CPU')
    model.eval()

    def predict(rows, return_path=False):
        rows = np.asarray(rows, dtype=np.int64)
        if abs(float(horizon_gamma) - 1.0) < 1e-12:
            return seq_models.predict_with(model, F, mask, rows, return_path)
        scores, path = seq_models.predict_with(model, F, mask, rows, return_path=True)
        w = np.power(float(horizon_gamma), np.arange(HORIZON, dtype=np.float64))
        w = w * (HORIZON / w.sum())
        weighted_scores = np.tensordot(path, w, axes=([2], [0]))
        return (weighted_scores, path) if return_path else weighted_scores

    predict.model, predict.epochs, predict.history = model, len(history), history
    predict.seed, predict.best_epoch, predict.best_validation_loss = seed, best_epoch, best_loss
    predict.early_stopped = bad >= PATIENCE
    predict.training_device = observed_training_device.type
    predict.training_device_detail = str(observed_training_device)
    predict.prediction_device = _model_device(model).type
    return predict
