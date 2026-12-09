"""Check the published round3 opt-ins without opening any dataset or using GPU."""
import json
from test_ema_candidate import ROOT, parse


def rejected(config):
    try:
        parse(config)
    except SystemExit:
        return
    raise AssertionError('Unsupported configuration accepted: {}'.format(config))


def main():
    configs = {path.stem: json.loads(path.read_text())
               for path in (ROOT / 'experiments').glob('mosi_round3_*.json')}
    for config in configs.values():
        assert parse(config)
    fusion = configs['mosi_round3_fusion_ema']
    fusion_changes = [{'round3_fusion_ema': False}, {'research_ema_decay': .9},
                      {'use_mmc': True}, {'use_geometry': True}, {'skip_test': False},
                      {'dataset': 'mosei'}, {'prototype_route_norm': 'l2'},
                      {'prototype_gate': 'sigmoid'}, {'prototype_assignment': 'hard'},
                      {'geometry_mode': 'soft_pairs'}, {'checkpoint_state': 'full'},
                      {'resume': 'best.pt'}, {'save_last_checkpoint': True}]
    for change in fusion_changes:
        rejected(dict(fusion, **change))
    g1 = configs['mosi_round3_g1']
    gate_changes = [{'research_ema_decay': 0}, {'eta': .0054}, {'gamma': .1}, {'k': 6},
                    {'skip_test': False}, {'use_mmc': False}, {'use_geometry': False},
                    {'resume': 'best.pt'}, {'dataset': 'mosei'},
                    {'checkpoint_state': 'full'}, {'save_last_checkpoint': True},
                    {'prototype_assignment': 'hard'}, {'geometry_mode': 'hard'}]
    for mode in ['sign', 'diagnose']:
        enabled = dict(g1, round3_aux_gate=mode)
        assert parse(enabled).round3_aux_gate == mode
        for change in gate_changes:
            rejected(dict(enabled, **change))
    removed = {'round3_semantic_geometry': True, 'round3_consistency': 'paired',
               'round3_unimodal_aux': True, 'round3_mixup': 'mix'}
    for name, value in removed.items():
        rejected(dict(g1, **{name: value}))
    result = {'status': 'passed', 'published_configs_parse': len(configs),
              'fusion_ema_invalid_cases_rejected': len(fusion_changes),
              'g1_invalid_cases_rejected': 2 * len(gate_changes),
              'unretained_features_rejected': len(removed),
              'scope': 'CPU CLI boundaries only; no checkpoint load or trajectory replay'}
    (ROOT / 'reports/round3/release_boundary_checks.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
