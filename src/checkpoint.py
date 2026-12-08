"""Complete MMRest snapshots, including the independent metric and cluster cache."""
import os
import random
import warnings
import math
from pathlib import Path

import numpy as np
import torch
from model_storage import optimizer_parameter_names, restore_main_optimizer


def semantic_version(payload):
    version = payload.get('format_version')
    if version == 7:
        version = payload.get('semantic_format_version')
        storage = payload.get('storage', {})
        if (version not in (2, 3, 4, 5)
                or storage.get('model_layout') not in ('active_only', 'legacy')
                or storage.get('state_policy') not in ('full', 'inference')):
            raise ValueError('Invalid V7 storage metadata')
        if storage['state_policy'] == 'full' and not payload.get('optimizer_main_param_names'):
            raise ValueError('V7 full checkpoint requires optimizer parameter names')
    elif 'storage' in payload or 'semantic_format_version' in payload:
        raise ValueError('Storage metadata requires a V7 checkpoint')
    if version not in (1, 2, 3, 4, 5):
        raise ValueError('Unsupported or incomplete checkpoint version')
    return version


def save_checkpoint(path, model, metric, args, epoch, optimizer_main,
                    optimizer_metric, scheduler, selection, predictions, truths, loader_states=None,
                    state_policy=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    soft = hasattr(metric, 'centers')
    if soft:
        metric.sync_cache()
    version = (4 if metric.gate_mode != 'none' else 3) if soft else 2
    if getattr(args, 'geometry_mode', 'hard') == 'soft_pairs':
        version = 5  # Old readers must reject this prediction rule, not silently use hard geometry.
    payload = {
        'format_version': version,
        'metric_type': 'soft_prototypes' if soft else 'kmeans',
        'model': model.state_dict(),
        'metric': metric.state_dict(),
        'metric_config': {key: getattr(metric, key) for key in
                          ('v1', 'v2', 'alpha_', 'beta', 'max_clusters',
                           'max_pairs_per_cluster', 'random_state', 'xi', 'triplet_rule', 'reduction')},
        'feature_dim': metric._feat_dim,
        'clusters': {'centers': np.array(getattr(metric, '_cached_centers', np.empty((0, metric._feat_dim))), copy=True),
                     'count': getattr(metric, '_cached_K', 0),
                     'bins': list(getattr(metric, '_cached_centers_bins', []))},
        'loader_states': loader_states,
        'config': {key: value for key, value in vars(args).items() if key != 'word2id'},
        'epoch': epoch,
        'selection': selection,
        'optimizer_main': optimizer_main.state_dict(),
        'optimizer_metric': optimizer_metric.state_dict(),
        'scheduler': scheduler.state_dict(),
        'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()},
        'reference_test_predictions': None if predictions is None else predictions.detach().cpu(),
        'reference_test_truths': None if truths is None else truths.detach().cpu(),
    }
    policy = state_policy or getattr(args, 'checkpoint_state', 'full')
    if policy not in ('full', 'inference'):
        raise ValueError('Unknown checkpoint state policy')
    if getattr(model, 'unused_modules_pruned', False) or policy == 'inference':
        payload['semantic_format_version'] = version
        payload['format_version'] = 7
        payload['storage'] = {
            'model_layout': 'active_only' if getattr(model, 'unused_modules_pruned', False) else 'legacy',
            'state_policy': policy,
        }
        if policy == 'full':
            payload['optimizer_main_param_names'] = optimizer_parameter_names(model, optimizer_main)
        else:
            for key in ('optimizer_main', 'optimizer_metric', 'scheduler', 'rng', 'loader_states'):
                payload.pop(key, None)
    if soft:
        payload['metric_config'].update({key: getattr(metric, key) for key in
                                        ('temperature', 'semantic_weight', 'compact_weight', 'assignment_mode', 'route_norm')})
        if metric.gate_mode != 'none':
            payload['metric_config'].update({key: getattr(metric, key) for key in
                                            ('gate_mode', 'gate_penalty', 'gate_threshold', 'gate_initial_probability')})
            payload['clusters']['active_indices'] = metric.gate_diagnostics()['active_indices']
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_checkpoint(path, model, metric, device, optimizer_main=None,
                       optimizer_metric=None, scheduler=None, restore_rng=False):
    # Only load trusted local training artifacts.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    version = semantic_version(payload)
    if payload.get('storage', {}).get('state_policy') == 'inference' and (
            optimizer_main is not None or optimizer_metric is not None or scheduler is not None or restore_rng):
        raise ValueError('Inference-only checkpoint cannot restore optimizers or resume training')
    if version == 1 and not payload.get('loader_states'):
        warnings.warn('V1 full inference state loaded; DataLoader RNG states are absent, so epoch-boundary resume is unavailable.', RuntimeWarning)
    missing = {'model', 'metric', 'metric_config', 'feature_dim', 'clusters', 'config'} - payload.keys()
    if missing:
        raise ValueError('Incomplete checkpoint, missing: {}'.format(sorted(missing)))
    if version == 5:
        required = {'geometry_mode', 'geometry_temperature', 'geometry_gate_grad'}
        if not required <= payload['config'].keys() or payload['config']['geometry_mode'] != 'soft_pairs':
            raise ValueError('V5 checkpoint requires explicit soft geometry configuration')
        cfg = payload['config']
        if (payload.get('metric_type') != 'soft_prototypes' or cfg.get('projection', 'fig2') != 'fig2'
                or payload['metric_config'].get('route_norm', 'none') != 'none'
                or cfg['geometry_gate_grad'] != 'full'
                or payload['metric_config'].get('gate_mode', 'none') != 'none'
                or not math.isfinite(cfg['geometry_temperature']) or cfg['geometry_temperature'] <= 0):
            raise ValueError('Invalid V5 geometry configuration')
    elif payload['config'].get('geometry_mode', 'hard') != 'hard':
        raise ValueError('Soft geometry requires a V5 checkpoint')
    expected_type = 'soft_prototypes' if hasattr(metric, 'initialized') else 'kmeans'
    if payload.get('metric_type', 'kmeans') != expected_type:
        raise ValueError('Checkpoint metric type mismatch; construct the matching metric class')
    if expected_type == 'soft_prototypes' and payload['metric_config'].get('gate_mode', 'none') != metric.gate_mode:
        raise ValueError('Checkpoint gate mode mismatch; construct the matching gate configuration')
    if not {'centers', 'count', 'bins'} <= payload['clusters'].keys():
        raise ValueError('Incomplete cluster cache in checkpoint')
    if payload['clusters']['count'] != len(payload['clusters']['centers']) or payload['clusters']['count'] != len(payload['clusters']['bins']):
        raise ValueError('Inconsistent cluster cache')
    for key, value in payload['metric_config'].items():
        setattr(metric, key, value)
    metric.triplet_rule = payload['metric_config'].get('triplet_rule', 'cluster')
    metric.reduction = payload['metric_config'].get('reduction', 'mean_n')
    if expected_type == 'soft_prototypes':
        metric.assignment_mode = payload['metric_config'].get('assignment_mode', 'soft')
        metric.route_norm = payload['metric_config'].get('route_norm', 'none')
    if hasattr(model, 'hp'):
        for key, default in [('use_geometry', True), ('gamma', .05), ('projection', 'fig2'),
                             ('geometry_mode', 'hard'), ('geometry_temperature', .1), ('geometry_gate_grad', 'full')]:
            setattr(model.hp, key, payload['config'].get(key, default))
        if model.hp.use_geometry and payload['clusters']['count'] == 0:
            raise ValueError('Geometry-enabled checkpoint has no inference centers; full inference is unavailable')
    metric._ensure_params(payload['feature_dim'], device)
    # Official forward registers this Parameter alias on its first call.
    # A fresh metric has not run forward yet, so create it before strict loading.
    if '_M_0' in payload['metric']:
        metric._M_0 = metric.M_0
    elif hasattr(metric, '_M_0'):
        # A never calls MMC.forward, so its original snapshot has no alias.
        # A previous restore creates the alias; remove it before strict loading
        # an alias-free snapshot again, then restore the alias below.
        delattr(metric, '_M_0')
    metric.load_state_dict(payload['metric'])
    metric._cached_centers = payload['clusters']['centers'].copy()
    metric._cached_K = payload['clusters']['count']
    metric._cached_centers_bins = list(payload['clusters']['bins'])
    metric._M_0 = metric.M_0
    if expected_type == 'soft_prototypes':
        if not bool(metric.initialized):
            raise ValueError('Soft prototype checkpoint is not initialized')
        np.testing.assert_array_equal(metric._cached_centers, metric.centers[metric.active_mask()].detach().cpu().numpy())
        if metric.gate_mode != 'none':
            if payload['clusters'].get('active_indices') != metric.gate_diagnostics()['active_indices']:
                raise ValueError('Inconsistent active prototype indices')
    model.load_state_dict(payload['model'])
    model.to(device)
    if optimizer_main is not None:
        restore_main_optimizer(model, optimizer_main, payload)
    for target, key in [(optimizer_metric, 'optimizer_metric'), (scheduler, 'scheduler')]:
        if target is not None:
            target.load_state_dict(payload[key])
    if restore_rng:
        random.setstate(payload['rng']['python'])
        np.random.set_state(payload['rng']['numpy'])
        torch.set_rng_state(payload['rng']['torch'])
        torch.cuda.set_rng_state_all(payload['rng']['cuda'])
    return payload
