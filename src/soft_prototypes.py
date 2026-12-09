"""Persistent candidate prototypes with optional gates; a new objective, not paper MMC."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from PyMMLCNLoss import PyMMLCNLoss
from optimizers import PSDAdam
from improvements import compute_auxiliary_improvement_losses, prototype_expected_sentiment


class SoftPrototypeLoss(PyMMLCNLoss):
    def __init__(self, temperature=1.0, semantic_weight=1.0,
                 compact_weight=0.1, assignment_mode='soft', route_norm='none',
                 gate_mode='none', gate_penalty=0.02, gate_threshold=0.5,
                 gate_initial_probability=0.9, cluster_input_mode='unimodal',
                 align_cmd_weight=0.0, align_infonce_weight=0.0, align_infonce_temp=0.1,
                 rnc_weight=0.0, rnc_temperature=2.0, rnc_use_metric=False,
                 ordinal_proto_weight=0.0, **kwargs):
        super().__init__(**kwargs)
        if (not all(math.isfinite(v) for v in (temperature, semantic_weight, compact_weight))
                or temperature <= 0 or min(semantic_weight, compact_weight) < 0):
            raise ValueError('Invalid soft prototype weights/temperature')
        if self.triplet_rule != 'cluster' or self.reduction != 'mean_n':
            raise ValueError('Soft prototypes use cluster expectations and weight-normalized losses')
        if cluster_input_mode not in ('unimodal', 'fused'):
            raise ValueError('Unknown cluster_input_mode')
        if (not all(math.isfinite(v) for v in (align_cmd_weight, align_infonce_weight,
                                               align_infonce_temp, rnc_weight,
                                               rnc_temperature, ordinal_proto_weight))
                or min(align_cmd_weight, align_infonce_weight, rnc_weight, ordinal_proto_weight) < 0
                or min(align_infonce_temp, rnc_temperature) <= 0):
            raise ValueError('Invalid modular improvement weights/temperatures')
        self.cluster_input_mode = cluster_input_mode
        self.align_cmd_weight = float(align_cmd_weight)
        self.align_infonce_weight = float(align_infonce_weight)
        self.align_infonce_temp = float(align_infonce_temp)
        self.rnc_weight = float(rnc_weight)
        self.rnc_temperature = float(rnc_temperature)
        self.rnc_use_metric = bool(rnc_use_metric)
        self.ordinal_proto_weight = float(ordinal_proto_weight)
        self.temperature = float(temperature)
        self.semantic_weight = float(semantic_weight)
        self.compact_weight = float(compact_weight)
        if assignment_mode not in ('soft', 'hard', 'detached_soft'):
            raise ValueError('Unknown assignment mode')
        self.assignment_mode = assignment_mode
        if route_norm not in ('none', 'l2'):
            raise ValueError('Unknown routing normalization')
        self.route_norm = route_norm
        if gate_mode not in ('none', 'sigmoid'):
            raise ValueError('Unknown gate mode')
        if gate_mode != 'none' and assignment_mode == 'hard':
            raise ValueError('Gated routing requires soft or detached_soft assignment')
        if not (math.isfinite(gate_penalty) and gate_penalty >= 0 and
                0 < gate_threshold < gate_initial_probability < 1):
            raise ValueError('Invalid gate penalty, threshold or initial probability')
        self.gate_mode = gate_mode
        self.gate_penalty = float(gate_penalty)
        self.gate_threshold = float(gate_threshold)
        self.gate_initial_probability = float(gate_initial_probability)
        if gate_mode != 'none':
            self.register_buffer('gate_strength', torch.tensor(0.))
        self.register_buffer('initialized', torch.tensor(False))
        self.register_buffer('routing_scale', torch.tensor(1.0))

    def _ensure_params(self, feat_dim, device):
        if self._inited:
            if self._feat_dim != feat_dim:
                raise ValueError('Cannot change persistent prototype dimension')
            return
        super()._ensure_params(feat_dim, device)
        self.centers = nn.Parameter(torch.zeros(self.max_clusters, feat_dim, device=device))
        self.sentiment_logits = nn.Parameter(torch.zeros(self.max_clusters, device=device))
        if self.gate_mode != 'none':
            p = self.gate_initial_probability
            self.gate_logits = nn.Parameter(torch.full((self.max_clusters - 1,), math.log(p / (1 - p)), device=device))

    def gate_probabilities(self):
        if self.gate_mode == 'none' or float(self.gate_strength) == 0:
            return self.centers.new_ones(self.max_clusters)
        # Slot zero is always open. This also removes the global rescaling
        # degeneracy of normalized sigmoid weights under a count penalty.
        return torch.cat([self.centers.new_ones(1), self.gate_logits.sigmoid()])

    def active_mask(self):
        return self.gate_probabilities().detach() >= self.gate_threshold

    def routing_gates(self):
        g = self.gate_probabilities()
        return g if self.training else self.active_mask().to(g.dtype)

    def gate_diagnostics(self):
        if self.gate_mode == 'none':
            return None
        with torch.no_grad():
            g = self.gate_probabilities()
            return {'probabilities': g.cpu().tolist(), 'soft_capacity': float(g.sum()),
                    'active_k': int(self.active_mask().sum()),
                    'active_indices': self.active_mask().nonzero().flatten().cpu().tolist(),
                    'strength': float(self.gate_strength), 'threshold': self.gate_threshold}

    @property
    def sentiments(self):
        return 3.0 * self.sentiment_logits.tanh()

    @torch.no_grad()
    def initialize(self, feats, labels):
        if bool(self.initialized):
            raise RuntimeError('Persistent prototypes may only be initialized once')
        self._ensure_params(feats.shape[1], feats.device)
        if len(feats) < self.max_clusters or not torch.isfinite(feats).all():
            raise ValueError('Initialization needs at least K finite training features')
        labels = labels.reshape(-1)
        if len(labels) != len(feats) or not torch.isfinite(labels).all():
            raise ValueError('Invalid initialization labels')
        # A fixed random_state alone does not fix OpenMP reduction order.
        with threadpool_limits(limits=1):
            assignments, centers = self._kmeans_cpu(feats.cpu().numpy(), self.max_clusters, self.random_state)
        if len(np.unique(assignments)) != self.max_clusters:
            raise ValueError('Initialization produced empty prototypes; inspect feature collapse')
        self.centers.copy_(torch.as_tensor(centers, device=feats.device))
        assignments = torch.as_tensor(assignments, device=feats.device)
        means = torch.stack([labels[assignments == j].mean() for j in range(self.max_clusters)])
        self.sentiment_logits.copy_(torch.atanh((means / 3).clamp(-.999, .999)))
        # One frozen scalar from training data; routing cannot change its temperature
        # merely by shrinking a local metric. Distances below are per dimension.
        self.routing_scale.copy_(self.routing_features(feats).var(dim=0, unbiased=False).mean().clamp_min(1e-6))
        self.initialized.fill_(True)
        self.sync_cache()

    def routing_features(self, feats):
        return F.normalize(feats, dim=-1, eps=1e-6) if self.route_norm == 'l2' else feats

    def assignments(self, feats):
        if not bool(self.initialized):
            raise RuntimeError('Initialize from training features before assigning samples')
        routed = self.routing_features(feats)
        centers = self.routing_features(self.centers)
        distance = (routed[:, None] - centers[None]).square().mean(-1) / self.routing_scale
        logits = -distance / self.temperature
        if self.gate_mode != 'none' and float(self.gate_strength) > 0:
            if self.assignment_mode == 'detached_soft':
                logits = logits.detach()  # Gate gradients remain connected.
            gates = self.routing_gates()
            log_gates = gates.clamp_min(1e-12).log().masked_fill(gates == 0, -torch.inf)
            return torch.softmax(logits + log_gates, dim=-1), distance
        q = torch.softmax(logits, dim=-1)
        if self.assignment_mode == 'hard':
            q = F.one_hot(distance.argmin(-1), self.max_clusters).to(feats.dtype)
        elif self.assignment_mode == 'detached_soft':
            q = q.detach()
        return q, distance

    @torch.no_grad()
    def sync_cache(self):
        # Compatibility snapshot only. Geometry reads live parameters below.
        if bool(self.initialized):
            active = self.active_mask()
            self._cached_centers = self.centers[active].detach().cpu().numpy().copy()
            self._cached_K = int(active.sum())
            self._cached_centers_bins = self._label_bin(self.sentiments[active].cpu().numpy()).tolist()

    def get_current_clusters_info(self, device):
        if not bool(self.initialized):
            return super().get_current_clusters_info(device)
        if self.gate_mode == 'none':
            bins = self._label_bin(self.sentiments.detach().cpu().numpy()).tolist()
            return self.centers, self.M_0, self.Delta_M, self.max_clusters, bins, self.beta
        active = self.active_mask()
        bins = self._label_bin(self.sentiments[active].detach().cpu().numpy()).tolist()
        return self.centers[active], self.M_0, self.Delta_M[active], int(active.sum()), bins, self.beta

    def loss_terms(self, feats, labels):
        labels = labels.reshape(-1)
        if feats.ndim != 2 or len(feats) == 0 or len(labels) != len(feats):
            raise ValueError('Expected nonempty [N,D] features and N labels')
        q, routing_distance = self.assignments(feats)
        n, dim = feats.shape
        k = self.max_clusters
        metrics = self.M_0.unsqueeze(0) + self.Delta_M + self.beta * torch.eye(dim, device=feats.device)
        zero = feats.sum() * 0 + self.centers.sum() * 0
        # Expected within-cluster pair distances, conditional on sentiment match.
        # Upper triangle excludes self-pairs. All pairs are used (no RNG sampling).
        a, b = torch.triu_indices(n, n, offset=1, device=feats.device)
        bins = torch.as_tensor(self._label_bin(labels.detach().cpu().numpy()), device=feats.device)
        same = (bins[a] == bins[b]).to(feats.dtype)
        pair_weight = q[a] * q[b]
        delta = feats[a] - feats[b]
        pair_dist = torch.einsum('pd,kde,pe->pk', delta, metrics, delta)
        sw, dw = pair_weight * same[:, None], pair_weight * (1 - same[:, None])
        sm, dm = sw.sum(0), dw.sum(0)
        smean = (sw * pair_dist).sum(0) / sm.clamp_min(1e-8)
        dmean = (dw * pair_dist).sum(0) / dm.clamp_min(1e-8)
        valid = ((sm > 1e-8) & (dm > 1e-8)).to(feats.dtype)
        mass = (sm + dm) * valid
        intra = (mass * F.relu(smean - dmean + self.xi)).sum() / mass.sum().clamp_min(1e-8)
        # E_{positive ~ q_i, negative ~ Uniform(other centers)}[hinge].
        diff = feats[:, None] - self.centers[None]
        center_dist = torch.einsum('nkd,kde,nke->nk', diff, metrics, diff)
        if k > 1:
            margin = self.alpha_ * (self.centers[:, None] - self.centers[None]).square().sum(-1)
            hinge = F.relu(center_dist[:, :, None] - center_dist[:, None, :] + margin)
            offdiag = 1 - torch.eye(k, device=feats.device)
            if self.gate_mode != 'none' and float(self.gate_strength) > 0:
                negative_weights = self.routing_gates()[None, :] * offdiag
                negative_weights = negative_weights / negative_weights.sum(-1, keepdim=True).clamp_min(1e-8)
                inter = (q[:, :, None] * hinge * negative_weights).sum() / n
            else:
                inter = (q[:, :, None] * hinge * offdiag).sum() / (n * (k - 1))
        else:
            inter = zero
        errors = F.smooth_l1_loss(self.sentiments[None].expand(n, -1), labels[:, None].expand(-1, k), reduction='none')
        return {'intra': intra, 'inter': inter,
                'semantic': (q * errors).sum(-1).mean(),
                'compact': (q * routing_distance).sum(-1).mean(),
                'regularizer': self.M_0.square().sum() / dim}, q

    def predict_from_prototypes(self, feats):
        """Return expected continuous sentiment [N, 1], normalized entropy [N, 1], and q [N, K]."""
        q, _ = self.assignments(feats)
        y_proto, norm_entropy = prototype_expected_sentiment(q, self.sentiments)
        return y_proto, norm_entropy, q

    def weighted_terms(self, feats, labels):
        terms, q = self.loss_terms(feats, labels)
        weights = {'intra': 1., 'inter': self.v1, 'semantic': self.semantic_weight,
                   'compact': self.compact_weight, 'regularizer': self.v2}
        weighted = {name: value * weights[name] for name, value in terms.items()}
        if self.gate_mode != 'none':
            # Continuous capacity surrogate, NOT an exact L0/cluster count.
            weighted['capacity'] = self.gate_penalty * self.gate_strength * self.gate_logits.sigmoid().sum()
        aux = compute_auxiliary_improvement_losses(
            feats,
            labels,
            centers=self.centers,
            sentiments=self.sentiments,
            metric_matrix=self.M_0,
            cluster_input_mode=self.cluster_input_mode,
            align_cmd_weight=self.align_cmd_weight,
            align_infonce_weight=self.align_infonce_weight,
            align_infonce_temp=self.align_infonce_temp,
            rnc_weight=self.rnc_weight,
            rnc_temperature=self.rnc_temperature,
            rnc_use_metric=self.rnc_use_metric,
            ordinal_proto_weight=self.ordinal_proto_weight,
        )
        weighted.update(aux)
        return weighted, q

    def forward(self, feats, labels):
        terms, q = self.weighted_terms(feats, labels)
        with torch.no_grad():
            usage = q.mean(0)
            self.last_diagnostics = {
                'terms': {name: float(value) for name, value in terms.items()},
                'occupancy': usage.cpu().tolist(),
                'assignment_entropy': float(-(q * q.clamp_min(1e-12).log()).sum(-1).mean()),
                'effective_usage': float(torch.exp(-(usage * usage.clamp_min(1e-12).log()).sum())),
                'sentiments': self.sentiments.cpu().tolist(),
                'routing_scale': float(self.routing_scale),
                'sentiment_bin_mass': (q.T @ F.one_hot(torch.as_tensor(self._label_bin(labels.detach().cpu().numpy()), device=feats.device), 7).to(q.dtype)).cpu().tolist(),
            }
            if self.cluster_input_mode == 'unimodal' and len(feats) % 3 == 0:
                self.last_diagnostics['modality_mass_LVA'] = torch.stack([part.sum(0) for part in q.chunk(3)], dim=1).cpu().tolist()
            if self.gate_mode != 'none':
                self.last_diagnostics['gates'] = self.gate_diagnostics()
        return sum(terms.values())

    def gradient_diagnostics(self, feats, labels, eta):
        # Independent graph on the same feature values; does not populate .grad
        # or consume the model graph. Norms are BEFORE gradient clipping.
        x = feats.detach().requires_grad_(True)
        terms, _ = self.weighted_terms(x, labels)
        result = {}
        parameters = (x, self.centers, self.sentiment_logits, self.M_0, self.Delta_M)
        names = ('features', 'centers', 'sentiment_logits', 'M_0', 'Delta_M')
        if self.gate_mode != 'none':
            parameters += (self.gate_logits,)
            names += ('gate_logits',)
        for name, term in terms.items():
            grads = torch.autograd.grad(eta * term, parameters, retain_graph=True, allow_unused=True)
            result[name] = {key: 0. if grad is None else float(grad.norm()) for key, grad in zip(names, grads)}
        return result


class PrototypeOptimizer:
    """Only PSD matrices enter PSDAdam; centers and sentiment values use Adam."""
    def __init__(self, metric, lr, weight_decay, gate_lr=0.01):
        self.metric = metric
        self.matrix = PSDAdam([metric.M_0, metric.Delta_M], lr=lr, weight_decay=weight_decay)
        self.prototype = torch.optim.Adam([metric.centers, metric.sentiment_logits], lr=lr)
        self.gate = torch.optim.Adam([metric.gate_logits], lr=gate_lr) if metric.gate_mode != 'none' else None

    def zero_grad(self):
        self.matrix.zero_grad()
        self.prototype.zero_grad()
        if self.gate is not None:
            self.gate.zero_grad()

    def step(self):
        self.matrix.step()
        self.prototype.step()
        if self.gate is not None and float(self.metric.gate_strength) > 0:
            self.gate.step()

    def state_dict(self):
        state = {'matrix': self.matrix.state_dict(), 'prototype': self.prototype.state_dict()}
        if self.gate is not None:
            state['gate'] = self.gate.state_dict()
        return state

    def load_state_dict(self, state):
        self.matrix.load_state_dict(state['matrix'])
        self.prototype.load_state_dict(state['prototype'])
        if self.gate is not None:
            self.gate.load_state_dict(state['gate'])


def metric_from_config(config, mode='kmeans'):
    if mode == 'soft_prototypes':
        return SoftPrototypeLoss(**config)
    if mode != 'kmeans':
        raise ValueError('Unknown clustering mode: ' + mode)
    return PyMMLCNLoss(**config)
