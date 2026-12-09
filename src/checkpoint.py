"""Complete MMRest snapshots, including the independent metric and cluster cache."""
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, model, metric, args, epoch, optimizer_main,
                    optimizer_metric, scheduler, selection, predictions, truths, loader_states=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    soft = hasattr(metric, 'centers')
    if soft:
        metric.sync_cache()
    payload = {
        'format_version': (4 if metric.gate_mode != 'none' else 3) if soft else 2,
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
    if soft:
        payload['metric_config'].update({key: getattr(metric, key) for key in
                                        ('temperature', 'semantic_weight', 'compact_weight', 'assignment_mode', 'route_norm',
                                         'cluster_input_mode', 'align_cmd_weight', 'align_infonce_weight', 'align_infonce_temp',
                                         'rnc_weight', 'rnc_temperature', 'rnc_use_metric', 'ordinal_proto_weight')
                                        if hasattr(metric, key)})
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
    if payload.get('format_version') not in (1, 2, 3, 4):
        raise ValueError('Legacy/model-only checkpoint: missing MMC matrices, centers, configuration and training state; cannot claim complete MMRest inference')
    if payload['format_version'] == 1 and not payload.get('loader_states'):
        warnings.warn('V1 full inference state loaded; DataLoader RNG states are absent, so epoch-boundary resume is unavailable.', RuntimeWarning)
    missing = {'model', 'metric', 'metric_config', 'feature_dim', 'clusters', 'config'} - payload.keys()
    if missing:
        raise ValueError('Incomplete checkpoint, missing: {}'.format(sorted(missing)))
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
                             ('fusion_mode', 'legacy_bias'), ('cluster_input_mode', 'unimodal')]:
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
    for target, key in [(optimizer_main, 'optimizer_main'),
                        (optimizer_metric, 'optimizer_metric'), (scheduler, 'scheduler')]:
        if target is not None:
            target.load_state_dict(payload[key])
    if restore_rng:
        random.setstate(payload['rng']['python'])
        np.random.set_state(payload['rng']['numpy'])
        torch.set_rng_state(payload['rng']['torch'])
        torch.cuda.set_rng_state_all(payload['rng']['cuda'])
    return payload
