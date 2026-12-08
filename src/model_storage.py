"""Storage-only pruning of the public model's forward-unused modules."""
import copy

UNUSED_MODULES = (
    'ta_clip', 'tv_clip', 'av_clip', 'mass_t_clip', 'mass_v_clip',
    'mass_a_clip', 'mass_tav_clip', 'conv_tv', 'conv_av', 'conv_vt',
    'conv_tav', 'tfn_tv', 'tfn_ta', 'tfn_av', 'conv_tfn_t', 'conv_tfn_v', 'conv_tfn_a',
)


def unused_parameter(name):
    return name.split('.', 1)[0] in UNUSED_MODULES


def prune_unused_modules(model):
    removed = 0
    for name in UNUSED_MODULES:
        module = model._modules.get(name)
        if module is not None:
            removed += sum(p.numel() for p in module.parameters())
            delattr(model, name)
    model.unused_modules_pruned = True
    return removed


def active_state_dict(state):
    result = copy.copy(state)
    for key in list(result):
        if unused_parameter(key):
            del result[key]
    return result


def optimizer_parameter_names(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [[names[id(p)] for p in group['params']] for group in optimizer.param_groups]


def restore_main_optimizer(model, optimizer, payload):
    """Map legacy integer slots by parameter name, never by shifted position."""
    saved = payload['optimizer_main']
    source_names = payload.get('optimizer_main_param_names')
    if source_names is None:
        legacy = getattr(model, '_legacy_parameter_names', None)
        if not getattr(model, 'unused_modules_pruned', False) or legacy is None:
            optimizer.load_state_dict(saved)
            return
        source_names = [[n for n in legacy if 'bert' in n],
                        [n for n in legacy if 'bert' not in n and 'mi' not in n]]
    targets = optimizer_parameter_names(model, optimizer)
    if len(source_names) != len(saved['param_groups']) or len(targets) != len(source_names):
        raise ValueError('Checkpoint optimizer group count mismatch')
    mapped = {'state': {}, 'param_groups': []}
    for names, group, wanted in zip(source_names, saved['param_groups'], targets):
        if len(names) != len(group['params']) or len(names) != len(set(names)):
            raise ValueError('Checkpoint optimizer parameter-name mapping is invalid')
        ids = dict(zip(names, group['params']))
        extra = set(names) - set(wanted)
        if set(wanted) - set(names) or any(not unused_parameter(n) for n in extra):
            raise ValueError('Checkpoint optimizer active parameters differ')
        if any(saved['state'].get(ids[n]) for n in extra):
            raise ValueError('Refusing to discard optimizer history for a supposedly unused parameter')
        new_group = dict(group, params=[ids[n] for n in wanted])
        mapped['param_groups'].append(new_group)
        for name in wanted:
            if ids[name] in saved['state']:
                mapped['state'][ids[name]] = saved['state'][ids[name]]
    optimizer.load_state_dict(mapped)
