"""Inference-weight EMA; optimizer/trajectory resume is intentionally unsupported."""
from contextlib import contextmanager
import torch


class ResearchEMA:
    def __init__(self, modules, decay):
        self.modules = tuple(modules)
        self.decay = float(decay)
        self.steps = 0
        self.shadow = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in self.modules]

    @torch.no_grad()
    def update(self):
        for module, shadow in zip(self.modules, self.shadow):
            for key, value in module.state_dict().items():
                if value.is_floating_point():
                    shadow[key].mul_(self.decay).add_(value, alpha=1. - self.decay)
                else:
                    shadow[key].copy_(value)
        self.steps += 1

    @contextmanager
    def average_parameters(self):
        originals = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in self.modules]
        try:
            for module, shadow in zip(self.modules, self.shadow):
                module.load_state_dict(shadow, strict=True)
                if hasattr(module, 'sync_cache'):
                    module.sync_cache()
            yield
        finally:
            for module, original in zip(self.modules, originals):
                module.load_state_dict(original, strict=True)
                if hasattr(module, 'sync_cache'):
                    module.sync_cache()
