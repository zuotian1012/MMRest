"""Explicit alternatives for the unresolved Figure 2 / Eq. (20) numerator."""
import torch
import math


def project_bias(u, v, metric, formula='fig2'):
    if formula not in ('fig2', 'eq20'):
        raise ValueError('Unknown projection formula')
    numerator = ((u @ metric) * (v if formula == 'fig2' else u)).sum(-1)
    denominator = torch.sqrt(torch.nan_to_num(((v @ metric) * v).sum(-1)).clamp_min(1e-12))
    return torch.nan_to_num(torch.nan_to_num(numerator) / denominator)


def soft_pair_geometry(features, centers, m0, delta, beta, log_gates, scale, temperature):
    """Ordered soft first/second selection with a zero-correction missing-pair mass.

    Uses Figure 2 only. Both training and inference use the same continuous
    gates. The binary threshold is NOT an inference mask in this relaxation.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Geometry temperature must be positive and finite')
    if not bool(torch.isfinite(scale).all()) or float(scale) <= 0:
        raise ValueError('Geometry routing scale must be positive and finite')
    k, dim = centers.shape
    if k < 1 or log_gates.shape != (k,):
        raise ValueError('Expected at least one center and K log gates')
    if not torch.isfinite(log_gates).all() or bool((log_gates > 0).any()):
        raise ValueError('Log gates must be finite and nonpositive')
    if k == 1:
        return features.sum(-1) * 0, {
            'first_probabilities': features.new_ones((len(features), 1)),
            'pair_weights': features.new_zeros((len(features), 1, 1)),
            'availability': features.new_zeros(1)}
    m0 = .5 * (m0 + m0.T)
    matrices = m0[None] + delta + beta * torch.eye(dim, device=m0.device, dtype=m0.dtype)
    diff = features[:, None] - centers[None]
    distance = (torch.einsum('nkd,kdf->nkf', diff, matrices) * diff).sum(-1)
    logits = -distance / (dim * scale * temperature) + log_gates
    first = logits.softmax(-1)
    diagonal = torch.eye(k, device=features.device, dtype=torch.bool)
    # Re-normalize logits with the first slot excluded: no subtraction of a
    # near-one probability, which would lose precision in the low-T limit.
    second = logits[:, None, :].expand(-1, k, -1).masked_fill(diagonal[None], -torch.inf).softmax(-1)
    gates = log_gates.exp()
    availability = 1 - (1 - gates)[None].expand(k, -1).masked_fill(diagonal, 1).prod(-1)
    weights = first[:, :, None] * second * availability[None, :, None]
    directions = centers[None, :, :] - centers[:, None, :]
    numerator = torch.einsum('nid,ijd->nij', diff @ m0, directions)
    denominator = torch.sqrt(torch.einsum('ijd,df,ijf->ij', directions, m0, directions).clamp_min(1e-12))
    projections = (numerator / denominator[None]).masked_fill(diagonal[None], 0)
    return (weights * projections).sum((1, 2)), {
        'first_probabilities': first, 'pair_weights': weights, 'availability': availability}
