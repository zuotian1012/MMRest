"""Unit tests and CUDA verification for decoupled MMRest improvement modules."""
import argparse
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from improvements import (
    central_moment_discrepancy,
    modality_cmd_loss,
    text_anchored_infonce_loss,
    rank_n_contrast_loss,
    ordinal_prototype_loss,
    prototype_expected_sentiment,
    EntropyGatedResidualFusion,
    fuse_prototype_prediction,
)
from soft_prototypes import SoftPrototypeLoss, PrototypeOptimizer, metric_from_config
from checkpoint import save_checkpoint, restore_checkpoint


def test_module_a_alignment(device):
    torch.manual_seed(0)
    b, d = 16, 64
    ct = torch.randn(b, d, device=device, requires_grad=True)
    cv = torch.randn(b, d, device=device, requires_grad=True)
    ca = torch.randn(b, d, device=device, requires_grad=True)

    # Identical distributions have ~0 CMD
    zero_cmd = central_moment_discrepancy(ct.detach(), ct.detach())
    assert float(zero_cmd) < 1e-6, f'Expected ~0 CMD for identical inputs, got {zero_cmd}'

    loss_cmd = modality_cmd_loss(ct, cv, ca)
    loss_nce = text_anchored_infonce_loss(ct, cv, ca, temperature=0.1)
    assert torch.isfinite(loss_cmd) and float(loss_cmd) > 0
    assert torch.isfinite(loss_nce) and float(loss_nce) > 0
    (loss_cmd + loss_nce).backward()
    for t in (ct, cv, ca):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.norm() > 0

    # Batch size 1 edge case must remain finite
    single = text_anchored_infonce_loss(ct[:1].detach(), cv[:1].detach(), ca[:1].detach())
    assert torch.isfinite(single) and float(single) == 0.0


def test_module_b_continuous_metric(device):
    torch.manual_seed(1)
    n, d, k = 18, 16, 7
    feats = torch.randn(n, d, device=device, requires_grad=True)
    labels = torch.linspace(-3.0, 3.0, n, device=device)
    m0 = torch.eye(d, device=device, requires_grad=True)

    # Standard cosine RnC
    loss_cos = rank_n_contrast_loss(feats, labels, temperature=2.0)
    assert torch.isfinite(loss_cos) and float(loss_cos) > 0
    loss_cos.backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all() and feats.grad.norm() > 0

    # Metric-aware RnC using M_0
    feats2 = feats.detach().clone().requires_grad_(True)
    loss_mah = rank_n_contrast_loss(feats2, labels, temperature=2.0, metric_matrix=m0)
    assert torch.isfinite(loss_mah) and float(loss_mah) > 0
    loss_mah.backward()
    assert feats2.grad.norm() > 0 and m0.grad.norm() > 0

    # Edge cases: singleton & identical labels
    assert float(rank_n_contrast_loss(feats[:1].detach(), labels[:1])) == 0.0
    const_loss = rank_n_contrast_loss(feats.detach(), torch.zeros_like(labels))
    assert torch.isfinite(const_loss)

    # Ordinal prototype regularization
    centers = torch.randn(k, d, device=device, requires_grad=True)
    sentiments = torch.linspace(-2.5, 2.5, k, device=device, requires_grad=True)
    loss_ord = ordinal_prototype_loss(centers, sentiments)
    assert torch.isfinite(loss_ord) and float(loss_ord) >= 0
    loss_ord.backward()
    assert centers.grad.norm() > 0 and sentiments.grad.norm() > 0


def test_module_c_fusion(device):
    torch.manual_seed(2)
    b, k = 12, 7
    logits = torch.randn(b, k, device=device, requires_grad=True)
    q = torch.softmax(logits, dim=-1)
    sentiments = torch.linspace(-3.0, 3.0, k, device=device)
    y_proto, norm_ent = prototype_expected_sentiment(q, sentiments)
    assert y_proto.shape == (b, 1) and norm_ent.shape == (b, 1)
    assert float(norm_ent.min()) >= 0.0 and float(norm_ent.max()) <= 1.0 + 1e-6

    y_main = torch.randn(b, 1, device=device, requires_grad=True)
    fused_exp, w_exp = fuse_prototype_prediction(y_main, y_proto, norm_ent, mode='proto_expected', gamma=0.2)
    assert fused_exp.shape == (b, 1) and torch.isfinite(fused_exp).all()

    gate_mod = EntropyGatedResidualFusion().to(device)
    fused_gate, w_gate = fuse_prototype_prediction(
        y_main, y_proto, norm_ent, mode='entropy_gated', gate_module=gate_mod
    )
    assert fused_gate.shape == (b, 1)
    assert float(w_gate.min()) > 0.0 and float(w_gate.max()) < 1.0
    fused_gate.square().mean().backward()
    assert y_main.grad.norm() > 0 and logits.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in gate_mod.parameters())


def test_ablation_integration_and_checkpoint(device):
    torch.manual_seed(3)
    b, d, k = 8, 16, 5
    feats_unimodal = torch.randn(3 * b, d, device=device, requires_grad=True)
    labels_unimodal = torch.linspace(-2.5, 2.5, b, device=device).repeat(3)
    feats_fused = torch.randn(b, d, device=device, requires_grad=True)
    labels_fused = torch.linspace(-2.5, 2.5, b, device=device)

    configs = {
        'Base_S7': dict(),
        'A_Align': dict(align_cmd_weight=0.5, align_infonce_weight=0.5),
        'B_RnC': dict(rnc_weight=0.5, rnc_temperature=2.0, ordinal_proto_weight=0.2),
        'ABC_Full': dict(align_cmd_weight=0.5, align_infonce_weight=0.5,
                         rnc_weight=0.5, rnc_temperature=2.0, ordinal_proto_weight=0.2),
        'Fused_BC': dict(cluster_input_mode='fused', rnc_weight=0.5,
                         rnc_temperature=2.0, ordinal_proto_weight=0.2),
    }

    for name, extra in configs.items():
        metric = SoftPrototypeLoss(max_clusters=k, v1=0.8, xi=3.0, **extra).to(device)
        metric._ensure_params(d, device)
        is_fused = extra.get('cluster_input_mode', 'unimodal') == 'fused'
        x = (feats_fused if is_fused else feats_unimodal).detach().clone().requires_grad_(True)
        y = labels_fused if is_fused else labels_unimodal
        metric.initialize(x.detach(), y)
        loss = metric(x, y)
        assert torch.isfinite(loss), f'{name} produced non-finite loss'
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm() > 0
        y_proto, norm_ent, _ = metric.predict_from_prototypes(x.detach())
        assert y_proto.shape == (len(x), 1) and norm_ent.shape == (len(x), 1)

        # Verify expected logged terms match enabled toggles
        logged = set(metric.last_diagnostics['terms'].keys())
        if extra.get('align_cmd_weight', 0) > 0:
            assert 'align_cmd' in logged
        if extra.get('align_infonce_weight', 0) > 0:
            assert 'align_infonce' in logged
        if extra.get('rnc_weight', 0) > 0:
            assert 'rnc' in logged
        if extra.get('ordinal_proto_weight', 0) > 0:
            assert 'ordinal_proto' in logged

    # Checkpoint save & exact reload round-trip with ABC_Full + EntropyGatedResidualFusion
    metric = SoftPrototypeLoss(
        max_clusters=k, v1=0.8, xi=3.0,
        align_cmd_weight=0.5, align_infonce_weight=0.5,
        rnc_weight=0.5, rnc_temperature=2.0, ordinal_proto_weight=0.2,
    ).to(device)
    metric._ensure_params(d, device)
    metric.initialize(feats_unimodal.detach(), labels_unimodal)

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.hp = argparse.Namespace(
                use_geometry=True, gamma=0.05, projection='fig2',
                fusion_mode='entropy_gated', cluster_input_mode='unimodal',
            )
            self.head = nn.Linear(d, 1)
            self.gate = EntropyGatedResidualFusion()

        def forward(self, x, m):
            y_main = self.head(x[:b])
            yp, ne, _ = m.predict_from_prototypes(x)
            yp_avg = sum(yp.chunk(3, dim=0)) / 3.0
            ne_avg = sum(ne.chunk(3, dim=0)) / 3.0
            return fuse_prototype_prediction(y_main, yp_avg, ne_avg, mode='entropy_gated', gate_module=self.gate)[0]

    model = DummyModel().to(device)
    opt_main = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt_metric = PrototypeOptimizer(metric, lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_main)

    # Take one optimization step
    opt_main.zero_grad()
    opt_metric.zero_grad()
    pred = model(feats_unimodal.detach(), metric)
    total = (pred.squeeze(-1) - labels_fused).abs().mean() + 0.01 * metric(feats_unimodal.detach(), labels_unimodal)
    total.backward()
    opt_main.step()
    opt_metric.step()
    metric.sync_cache()

    model.eval()
    metric.eval()
    with torch.no_grad():
        ref_pred = model(feats_unimodal.detach(), metric)
        ref_loss = metric(feats_unimodal.detach(), labels_unimodal)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / 'abc_full.pt'
        save_checkpoint(
            ckpt, model, metric,
            argparse.Namespace(
                cluster_mode='soft_prototypes', use_geometry=True, gamma=0.05,
                projection='fig2', fusion_mode='entropy_gated', cluster_input_mode='unimodal',
            ),
            1, opt_main, opt_metric, sched, {'rule': 'validation'}, ref_pred, labels_fused,
        )
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        fresh_metric = metric_from_config(payload['metric_config'], payload['metric_type']).to(device)
        fresh_metric._ensure_params(d, device)
        fresh_model = DummyModel().to(device)
        restore_checkpoint(ckpt, fresh_model, fresh_metric, device)
        fresh_model.eval()
        fresh_metric.eval()
        with torch.no_grad():
            reloaded_pred = fresh_model(feats_unimodal.detach(), fresh_metric)
            reloaded_loss = fresh_metric(feats_unimodal.detach(), labels_unimodal)
        torch.testing.assert_close(reloaded_pred, ref_pred, atol=0, rtol=0)
        torch.testing.assert_close(reloaded_loss, ref_loss, atol=0, rtol=0)


if __name__ == '__main__':
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda:0'))
    for dev in devices:
        test_module_a_alignment(dev)
        test_module_b_continuous_metric(dev)
        test_module_c_fusion(dev)
        test_ablation_integration_and_checkpoint(dev)
        print(f'PASS on {dev}: Module A (CMD+InfoNCE), Module B (RnC+Ordinal), Module C (EntropyGated), ablation toggles & checkpoint reload')
