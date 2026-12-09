import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from round3_auxiliary import agreement
for sign in [-1.,1.]:
    x=torch.tensor([2.,3.],requires_grad=True)
    task=x.sum(); aux=sign*x.sum()
    rng=torch.get_rng_state().clone()
    weight,d=agreement(task,aux,(x,),'sign')
    assert weight==float(sign>0) and abs(d['cosine']-sign)<1e-6
    assert x.grad is None and torch.equal(rng,torch.get_rng_state())
    (task+weight*aux).backward()
    torch.testing.assert_close(x.grad,torch.ones_like(x)*(2 if sign>0 else 1))
x=torch.ones(2,requires_grad=True);task=x.square().sum();aux=-x.square().sum()
w,d=agreement(task,aux,(x,),'diagnose');assert w==1
(task+w*aux).backward();assert torch.equal(x.grad,torch.zeros_like(x))
print('PASSED: signed gate, diagnostic identity, exact toy gradients, no RNG/.grad side effects')
