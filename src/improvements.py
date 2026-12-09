"""Decoupled, toggleable improvement modules for MMRest ablation studies.

This module is pure PyTorch (no transformers dependency) so every component can be
unit-tested independently and toggled cleanly via CLI/config flags without altering
baseline behavior when disabled.

Modules:
  A. Modality Alignment (anti-modality-separation):
     - Central Moment Discrepancy (CMD, inspired by MISA)
     - Text-Anchored Cross-Modal InfoNCE (inspired by ConFEDE)
  B. Continuous / Ordinal Sentiment Metric Learning:
     - Rank-N-Contrast (RnC, NeurIPS 2023 Spotlight) with optional global metric M_0
     - Ordinal Prototype Structure Regularization
  C. Decision-Level Prototype Fusion:
     - Prototype Expected Sentiment + Normalized Distribution Entropy
     - Entropy-Guided Gated Residual Fusion (replaces fixed 0.05 geometric bias)
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Module A: Modality Alignment (CMD + Text-Anchored Cross-Modal InfoNCE)
# ---------------------------------------------------------------------------

def central_moment_discrepancy(x1: torch.Tensor, x2: torch.Tensor, n_moments: int = 5) -> torch.Tensor:
    """Bounded Central Moment Discrepancy (CMD) between two [B, D] modality distributions.

    Inputs are L2-normalized per sample so moments remain numerically well-conditioned
    across arbitrary feature scales without requiring a bounded activation.
    """
    if x1.ndim != 2 or x2.ndim != 2 or x1.shape[1] != x2.shape[1]:
        raise ValueError('CMD expects two 2D tensors with matching feature dimension')
    if len(x1) == 0 or len(x2) == 0:
        return x1.sum() * 0.0 + x2.sum() * 0.0
    z1 = F.normalize(x1, dim=-1, eps=1e-6)
    z2 = F.normalize(x2, dim=-1, eps=1e-6)
    m1 = z1.mean(dim=0)
    m2 = z2.mean(dim=0)
    loss = (m1 - m2).norm(p=2)
    c1 = z1 - m1
    c2 = z2 - m2
    for order in range(2, n_moments + 1):
        mom1 = c1.pow(order).mean(dim=0)
        mom2 = c2.pow(order).mean(dim=0)
        loss = loss + (mom1 - mom2).norm(p=2)
    return loss / float(n_moments)


def modality_cmd_loss(ct: torch.Tensor, cv: torch.Tensor, ca: torch.Tensor,
                      n_moments: int = 5) -> torch.Tensor:
    """Pairwise CMD loss aligning text, visual, and acoustic spaces."""
    return (
        central_moment_discrepancy(ct, cv, n_moments=n_moments)
        + central_moment_discrepancy(ct, ca, n_moments=n_moments)
        + central_moment_discrepancy(cv, ca, n_moments=n_moments)
    ) / 3.0


def _paired_infonce(anchor: torch.Tensor, positive: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric cross-modal InfoNCE where index i in anchor matches index i in positive."""
    batch_size = anchor.shape[0]
    if batch_size < 2:
        return anchor.sum() * 0.0 + positive.sum() * 0.0
    a = F.normalize(anchor, dim=-1, eps=1e-6)
    p = F.normalize(positive, dim=-1, eps=1e-6)
    logits = (a @ p.T) / temperature
    targets = torch.arange(batch_size, device=anchor.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def text_anchored_infonce_loss(ct: torch.Tensor, cv: torch.Tensor, ca: torch.Tensor,
                               temperature: float = 0.1) -> torch.Tensor:
    """Text-anchored cross-modal InfoNCE pulling same-sample (T, V) and (T, A) together."""
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError('InfoNCE temperature must be positive and finite')
    return 0.5 * (
        _paired_infonce(ct, cv, temperature=temperature)
        + _paired_infonce(ct, ca, temperature=temperature)
    )


def compute_modality_alignment_losses(feats: torch.Tensor, cmd_weight: float = 0.0,
                                      infonce_weight: float = 0.0, temperature: float = 0.1,
                                      n_moments: int = 5) -> dict:
    """Compute active modality alignment terms from concatenated [3B, D] (L, V, A) features."""
    terms = {}
    if cmd_weight <= 0 and infonce_weight <= 0:
        return terms
    if feats.ndim != 2 or len(feats) % 3 != 0 or len(feats) == 0:
        raise ValueError('Modality alignment requires non-empty [3B, D] concatenated L/V/A features')
    ct, cv, ca = feats.chunk(3, dim=0)
    if cmd_weight > 0:
        terms['align_cmd'] = float(cmd_weight) * modality_cmd_loss(ct, cv, ca, n_moments=n_moments)
    if infonce_weight > 0:
        terms['align_infonce'] = float(infonce_weight) * text_anchored_infonce_loss(
            ct, cv, ca, temperature=temperature
        )
    return terms


# ---------------------------------------------------------------------------
# Module B: Continuous / Ordinal Sentiment Metric Learning (RnC + Ordinal)
# ---------------------------------------------------------------------------

def rank_n_contrast_loss(feats: torch.Tensor, labels: torch.Tensor,
                         temperature: float = 2.0,
                         metric_matrix: torch.Tensor = None) -> torch.Tensor:
    """Rank-N-Contrast (RnC, NeurIPS 2023) loss for continuous sentiment regression.

    Encourages the ordering of feature similarities to match the ordering of continuous
    label distances |y_i - y_j|, eliminating hard 7-bin discretization boundaries.
    If `metric_matrix` (D x D PSD) is provided, similarity is negative Mahalanobis
    distance per dimension; otherwise negative L2 distance on L2-normalized features.
    """
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError('RnC temperature must be positive and finite')
    labels = labels.reshape(-1)
    n, dim = feats.shape
    if n < 2:
        return feats.sum() * 0.0

    if metric_matrix is not None:
        sym_m = 0.5 * (metric_matrix + metric_matrix.T)
        diff = feats[:, None, :] - feats[None, :, :]  # [N, N, D]
        dist_sq = torch.einsum('ijd,de,ije->ij', diff, sym_m, diff).clamp_min(0.0) / float(dim)
        sim = -torch.sqrt(dist_sq + 1e-8) / temperature
    else:
        z = F.normalize(feats, dim=-1, eps=1e-6)
        sim = (z @ z.T) / temperature

    label_diff = (labels[:, None] - labels[None, :]).abs()  # [N, N]
    eye_mask = torch.eye(n, device=feats.device, dtype=torch.bool)

    # Numerically stable log-softmax over S_{i,j} = {k != i : |y_i - y_k| >= |y_i - y_j|}
    # Vectorized over all (i, j) pairs with i != j.
    # mask[i, j, k] is True iff k != i and |y_i - y_k| >= |y_i - y_j|.
    ge_mask = label_diff[:, None, :] >= (label_diff[:, :, None] - 1e-8)  # [N, N, N]
    valid_k = ~eye_mask[:, None, :]  # [N, 1, N]
    denom_mask = ge_mask & valid_k  # [N, N, N]

    sim_expanded = sim[:, None, :].expand(n, n, n)
    masked_sim = sim_expanded.masked_fill(~denom_mask, -torch.inf)
    log_denom = torch.logsumexp(masked_sim, dim=-1)  # [N, N]

    valid_pairs = ~eye_mask
    # Guard against degenerate rows where all pairs might be masked (impossible when n>=2)
    log_prob = sim - log_denom
    return -log_prob[valid_pairs].mean()


def ordinal_prototype_loss(centers: torch.Tensor, sentiments: torch.Tensor,
                           metric_matrix: torch.Tensor = None) -> torch.Tensor:
    """Align pairwise prototype distances with pairwise continuous sentiment gaps.

    Encourages prototypes with similar sentiment anchors s_j, s_l to stay closer in
    representation space than prototypes with opposite sentiment anchors (normalized
    Spearman/Pearson-style smooth L1 correlation on pairwise distance matrices).
    """
    k, dim = centers.shape
    if k < 3:
        return centers.sum() * 0.0 + sentiments.sum() * 0.0
    a, b = torch.triu_indices(k, k, offset=1, device=centers.device)
    diff = centers[a] - centers[b]
    if metric_matrix is not None:
        sym_m = 0.5 * (metric_matrix + metric_matrix.T)
        feat_dist = torch.sqrt(
            torch.einsum('pd,de,pe->p', diff, sym_m, diff).clamp_min(0.0) / float(dim) + 1e-8
        )
    else:
        feat_dist = torch.sqrt(diff.square().mean(dim=-1) + 1e-8)
    sent_dist = (sentiments[a] - sentiments[b]).abs()

    # Scale-invariant normalization so prototype spread does not collapse or explode
    feat_norm = feat_dist / feat_dist.mean().detach().clamp_min(1e-6)
    sent_norm = sent_dist / sent_dist.mean().detach().clamp_min(1e-6)
    return F.smooth_l1_loss(feat_norm, sent_norm)


def compute_continuous_metric_losses(feats: torch.Tensor, labels: torch.Tensor,
                                     centers: torch.Tensor = None,
                                     sentiments: torch.Tensor = None,
                                     metric_matrix: torch.Tensor = None,
                                     rnc_weight: float = 0.0,
                                     rnc_temperature: float = 2.0,
                                     rnc_use_metric: bool = False,
                                     ordinal_weight: float = 0.0) -> dict:
    """Compute active continuous/ordinal metric learning loss terms."""
    terms = {}
    if rnc_weight > 0:
        m = metric_matrix if rnc_use_metric else None
        terms['rnc'] = float(rnc_weight) * rank_n_contrast_loss(
            feats, labels, temperature=rnc_temperature, metric_matrix=m
        )
    if ordinal_weight > 0 and centers is not None and sentiments is not None:
        m = metric_matrix if rnc_use_metric else None
        terms['ordinal_proto'] = float(ordinal_weight) * ordinal_prototype_loss(
            centers, sentiments, metric_matrix=m
        )
    return terms


# ---------------------------------------------------------------------------
# Module C: Prototype Expected Sentiment & Entropy-Guided Gated Residual Fusion
# ---------------------------------------------------------------------------

def prototype_expected_sentiment(q: torch.Tensor, sentiments: torch.Tensor):
    """Compute expected continuous sentiment and normalized entropy from assignments q [N, K].

    Returns:
        y_proto: [N, 1] expected sentiment sum_k q_ik * s_k
        norm_entropy: [N, 1] normalized entropy H(q_i) / log(K) in [0, 1]
    """
    k = q.shape[-1]
    y_proto = (q * sentiments[None, :]).sum(dim=-1, keepdim=True)
    if k <= 1:
        norm_entropy = torch.zeros_like(y_proto)
    else:
        entropy = -(q * q.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True)
        norm_entropy = (entropy / math.log(float(k))).clamp(0.0, 1.0)
    return y_proto, norm_entropy


class EntropyGatedResidualFusion(nn.Module):
    """Lightweight entropy-guided gated residual fusion (replaces fixed 0.05 bias).

    Given main prediction y_main, prototype expected sentiment y_proto, and normalized
    routing entropy e in [0, 1], computes a per-sample gate g in (0, max_scale) from
    [1 - e, y_proto - y_main, y_main, y_proto] and outputs:
        y_hat = y_main + (max_scale * g) * (y_proto - y_main)

    Bounded by `max_scale` (default 0.25) and initialized with a conservative output
    bias so early training stays close to the backbone and never destabilizes regression.
    """

    def __init__(self, hidden_dim: int = 16, init_bias: float = -2.0, max_scale: float = 0.25):
        super().__init__()
        self.max_scale = float(max_scale)
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, float(init_bias))

    def forward(self, y_main: torch.Tensor, y_proto: torch.Tensor,
                norm_entropy: torch.Tensor):
        confidence = 1.0 - norm_entropy
        residual = y_proto - y_main
        gate_input = torch.cat([confidence, residual, y_main, y_proto], dim=-1)
        gate = self.max_scale * torch.sigmoid(self.net(gate_input))
        fused = y_main + gate * residual
        return fused, gate


def fuse_prototype_prediction(y_main: torch.Tensor, y_proto: torch.Tensor,
                              norm_entropy: torch.Tensor, mode: str = 'proto_expected',
                              gamma: float = 0.05, gate_module: nn.Module = None):
    """Unified decision-level fusion entrypoint for ablation studies.

    Modes:
      - 'proto_expected': parameter-free confidence-weighted residual
                          y_main + gamma * (1 - norm_entropy) * (y_proto - y_main)
      - 'entropy_gated':  learnable EntropyGatedResidualFusion module
    """
    if mode == 'proto_expected':
        weight = float(gamma) * (1.0 - norm_entropy)
        return y_main + weight * (y_proto - y_main), weight
    if mode == 'entropy_gated':
        if gate_module is None:
            raise ValueError('entropy_gated fusion requires a gate_module')
        return gate_module(y_main, y_proto, norm_entropy)
    raise ValueError(f'Unsupported prototype fusion mode: {mode}')


# ---------------------------------------------------------------------------
# Unified helper for SoftPrototypeLoss / Solver integration
# ---------------------------------------------------------------------------

def compute_auxiliary_improvement_losses(feats: torch.Tensor, labels: torch.Tensor,
                                         centers: torch.Tensor = None,
                                         sentiments: torch.Tensor = None,
                                         metric_matrix: torch.Tensor = None,
                                         cluster_input_mode: str = 'unimodal',
                                         align_cmd_weight: float = 0.0,
                                         align_infonce_weight: float = 0.0,
                                         align_infonce_temp: float = 0.1,
                                         rnc_weight: float = 0.0,
                                         rnc_temperature: float = 2.0,
                                         rnc_use_metric: bool = False,
                                         ordinal_proto_weight: float = 0.0) -> dict:
    """Compute all enabled auxiliary improvement losses as a clean dict for logging."""
    terms = {}
    if cluster_input_mode == 'unimodal':
        terms.update(compute_modality_alignment_losses(
            feats,
            cmd_weight=align_cmd_weight,
            infonce_weight=align_infonce_weight,
            temperature=align_infonce_temp,
        ))
    terms.update(compute_continuous_metric_losses(
        feats,
        labels,
        centers=centers,
        sentiments=sentiments,
        metric_matrix=metric_matrix,
        rnc_weight=rnc_weight,
        rnc_temperature=rnc_temperature,
        rnc_use_metric=rnc_use_metric,
        ordinal_weight=ordinal_proto_weight,
    ))
    return terms
