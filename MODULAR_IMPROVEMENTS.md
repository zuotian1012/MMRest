# MMRest 模块化改进方案与消融指南

分支：`feature/modular-improvements`（基于 `origin/improvement`）。所有新增方法均以纯 PyTorch 函数/轻量模块解耦在 [src/improvements.py](src/improvements.py) 中，默认开关全部关闭，**与队友已有基线和历史 checkpoint 保持 100% 向后兼容**。

## 改进动机与文献依据

结合前期源码审计与原型诊断暴露的三大核心问题，设计 3 个可独立开关的轻量模块（以及融合后聚类选项）：

| 模块 | 针对的痛点 | 文献依据 | 核心函数 / 参数 |
|---|---|---|---|
| **模块 A：去模态化对齐** | 诊断发现 L/V/A 拆成 3 个独立点聚类时发生明显**模态分离**（按模态抱团而非按情感聚簇） | MISA (ACM MM 2020) CMD + ConFEDE (ACL 2023) 文本锚点跨模态 InfoNCE | `modality_cmd_loss`、`text_anchored_infonce_loss`<br>`--align_cmd_weight`、`--align_infonce_weight` |
| **模块 B：连续/序数度量学习** | 原论文硬切 7 档离散分箱，丢失了连续情感强弱顺序关系 | Rank-N-Contrast (NeurIPS 2023 Spotlight) + 序数原型结构正则 | `rank_n_contrast_loss`、`ordinal_prototype_loss`<br>`--rnc_weight`、`--rnc_temperature`、`--ordinal_proto_weight` |
| **模块 C：熵引导门控残差融合** | 复现证明原 `0.05 * bias` 几何投影几乎零增益（MAE `0.7138 -> 0.7136`） | 期望值回归 + 熵/置信度引导门控残差融合（2024–2026） | `prototype_expected_sentiment`、`EntropyGatedResidualFusion`<br>`--fusion_mode {legacy_bias, proto_expected, entropy_gated}` |
| **扩展对照：融合特征聚类** | 验证“先拼合三模态再聚类”是否比“三模态拆点聚类”更少受视听噪声污染 | 多模态联合表示空间聚类 | `MMRest.get_cluster_features`<br>`--cluster_input_mode {unimodal, fused}` |

## 单元测试与 CUDA 验证

无需下载 MOSI 数据集或 `transformers`，可直接在本机 CPU 与 GPU 上验证所有模块梯度、边界条件、消融开关与 checkpoint 0 误差重载：

```powershell
python scripts/test_soft_prototypes.py
python scripts/test_modular_improvements.py
```

## 一键消融实验（适配队友现有实验框架）

配置文件：[experiments/mosi_modular_ablation.json](experiments/mosi_modular_ablation.json)，包含 7 组渐进消融变体：
- `Base_S7`：队友现有 `SoftPrototypeLoss` 基线
- `A_Align`：仅开启模块 A（CMD + 文本锚点 InfoNCE）
- `B_RnC`：仅开启模块 B（Rank-N-Contrast + 序数原型正则）
- `C_GatedFusion`：仅开启模块 C（熵引导门控残差融合）
- `AB_Align_RnC`：模块 A + B
- `ABC_Full`：模块 A + B + C 全开
- `Fused_BC`：融合特征聚类 + 模块 B + C

在备好 MOSI 数据集和 `transformers` 的环境下，可直接用队友的 `run_mosi_matrix.py` 预览或执行：

```powershell
# 仅生成实验计划（不训练）
python scripts/run_mosi_matrix.py --config experiments/mosi_modular_ablation.json --output runs/modular-ablation-plan --variants Base_S7 A_Align B_RnC C_GatedFusion AB_Align_RnC ABC_Full Fused_BC

# 快速 smoke 验证（2 epoch, 3 batches）
python scripts/run_mosi_matrix.py --config experiments/mosi_modular_ablation.json --output runs/modular-ablation-smoke --variants Base_S7 ABC_Full Fused_BC --seeds 1111 --smoke --execute

# 正式多种子消融
python scripts/run_mosi_matrix.py --config experiments/mosi_modular_ablation.json --output runs/modular-ablation-full --variants Base_S7 A_Align B_RnC C_GatedFusion AB_Align_RnC ABC_Full Fused_BC --execute
```
