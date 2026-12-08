"""Small CPU checks for the optional EMA and its supported configuration boundary."""
import contextlib,io,json,sys,tempfile
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from research_ema import ResearchEMA
from config import get_args

def parse(config):
    args=['check']
    for k,v in config.items():args+=['--'+k,str(v)]
    old=sys.argv
    try:
        sys.argv=args
        with contextlib.redirect_stderr(io.StringIO()):return get_args()
    finally:sys.argv=old

class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor([1.,3.]));self.register_buffer('count',torch.tensor(0));self.register_buffer('ready',torch.tensor(False))

def main():
    module=Toy();metric=Toy();ema=ResearchEMA((module,metric),.98)
    rng=torch.get_rng_state().clone()
    with torch.no_grad():
        for m in (module,metric):m.weight.add_(2);m.count.fill_(7);m.ready.fill_(True)
    before=[{k:v.clone() for k,v in m.state_dict().items()} for m in (module,metric)]
    ema.update()
    expected=torch.tensor([1.,3.])*.98+torch.tensor([3.,5.])*.02
    with ema.average_parameters():
        for m in (module,metric):
            torch.testing.assert_close(m.weight,expected,atol=0,rtol=0)
            assert m.count.item()==7 and m.ready.item()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'average.pt';torch.save(module.state_dict(),p)
            restored=Toy();restored.load_state_dict(torch.load(p,weights_only=False))
            for k,v in module.state_dict().items():torch.testing.assert_close(v,restored.state_dict()[k],atol=0,rtol=0)
    try:
        with ema.average_parameters():raise RuntimeError('Intentional exception')
    except RuntimeError:pass
    for m,state in zip((module,metric),before):
        for k,v in m.state_dict().items():torch.testing.assert_close(v,state[k],atol=0,rtol=0)
    assert torch.equal(rng,torch.get_rng_state())
    configs={name:json.loads((ROOT/'experiments'/('mosi_'+name+'_published.json')).read_text(encoding='utf8')) for name in ('soft7','ema')}
    for c in configs.values():parse(c)
    for change in ({'research_ema_decay':'nan'},{'research_ema_decay':1},{'resume':'inference-best.pt'},
                   {'checkpoint_state':'full'},{'save_last_checkpoint':True},{'skip_test':False},
                   {'prototype_gate':'sigmoid'},{'geometry_mode':'hard'},{'prototype_assignment':'hard'},
                   {'prototype_route_norm':'l2'},{'dataset':'mosei'},{'dataset':'ur_funny'}):
        try:parse(dict(configs['ema'],**change))
        except SystemExit:pass
        else:raise AssertionError('Unsupported combination accepted: '+str(change))
    assert parse(configs['soft7']).research_ema_decay==0
    result={'status':'passed','ema_update_formula':True,'model_and_metric_averaged':True,'integer_bool_copied':True,
            'temporary_swap_and_exception_restore_exact':True,'average_state_roundtrip_exact':True,'rng_unchanged':True,
            'both_published_configs_parse':True,'unsupported_combinations_rejected':12,'ema_default_off':True}
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
