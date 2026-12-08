"""CPU support-boundary checks for the retained optional fusion path."""
import json
from pathlib import Path
from test_ema_candidate import parse
ROOT=Path(__file__).resolve().parents[1]
configs={k:json.loads((ROOT/'experiments'/('mosi_round2_'+k+'.json')).read_text()) for k in ['ema','fusion']}
for config in configs.values():parse(config)
assert parse({}).research_ema_decay==0 and parse({}).lr_bert==5e-5
rejected=0
for change in [{'dataset':'mosei'},{'skip_test':False},{'checkpoint_state':'full'},{'resume':'best.pt'},{'save_last_checkpoint':True},{'prototype_gate':'sigmoid'},{'prototype_assignment':'hard'},{'prototype_route_norm':'l2'},{'research_ema_decay':.98}]:
    try:parse(dict(configs['fusion'],**change))
    except SystemExit:rejected+=1
    else:raise AssertionError('Unsupported fusion combination accepted: '+str(change))
print(json.dumps({'status':'passed','published_configs_parse':True,'original_defaults_unchanged':True,'unsupported_fusion_combinations_rejected':rejected},indent=2))
