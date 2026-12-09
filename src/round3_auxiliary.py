"""Representation-gradient agreement for auxiliary supervision (research only).

Related idea: Du et al., Adapting Auxiliary Losses Using Gradient Similarity,
https://arxiv.org/abs/1812.02224 . This uses encoder representations, not the
whole shared parameter vector, and makes no parameter-space descent guarantee.
"""
import torch

def agreement(task_loss, auxiliary_loss, representations, mode):
    if mode not in ('diagnose', 'sign'):
        raise ValueError(mode)
    task = torch.autograd.grad(task_loss, representations, retain_graph=True, allow_unused=True)
    aux = torch.autograd.grad(auxiliary_loss, representations, retain_graph=True, allow_unused=True)
    dot = task_loss.new_zeros(())
    norm_task = dot.clone(); norm_aux = dot.clone()
    modality = []
    for t, a in zip(task, aux):
        if t is None or a is None:
            modality.append(None); continue
        t, a = t.detach(), a.detach()
        d = (t*a).sum(); nt=t.square().sum(); na=a.square().sum()
        dot += d; norm_task += nt; norm_aux += na
        modality.append(float(d / (nt*na).sqrt().clamp_min(1e-20)))
    cosine = dot / (norm_task*norm_aux).sqrt().clamp_min(1e-20)
    coefficient = 1. if mode == 'diagnose' else float(dot >= 0)
    return coefficient, {'cosine':float(cosine),'dot':float(dot),'coefficient':coefficient,
                         'modality_cosines_TAV':modality,'task_norm':float(norm_task.sqrt()),
                         'auxiliary_norm':float(norm_aux.sqrt())}
