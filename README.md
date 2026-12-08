# MMRest 论文复现

## 第二轮研究：可选的省显存基础融合（2026-12-08）

新增19次真实训练及两个配对新种子后，没有候选达到预设精度晋级线。基础融合相对同200轮Soft7＋EMA参考，平均MAE降低0.00142、峰值显存减少12.63%，但Acc5下降；仅作为资源取舍选项保留。近中性加权一胜一负，平均MAE退步，不发布该训练功能。没有测试集、显著性或新算法创新声明，默认EMA和学习率设置不变。

见[中文完整报告、逐种子统计与复现命令](ROUND2_REPORT.md)、[全部尝试及未启动项](ROUND2_ATTEMPTS.md)、[方法与限制](ROUND2_METHODS.md)。发布源码通过40轮逐位重放和新增种子检查点独立重载；不是重新跑完全部历史实验。因磁盘不足提前收尾，实际用时与原始8小时截止均在报告中说明。

## 可选EMA候选版本（2026-12-08）

本分支在固定MOSI验证集上观察到小幅收益：八种子平均MAE下降约0.00294，6/8改善，Corr及部分情感档位存在退步。EMA是已有方法的适配，默认关闭，原学习率默认值保留；未声称测试集提升、统计显著性或新算法创新。

见[候选说明与运行命令](EMA_CANDIDATE.md)、[真实参考版本来源](EMA_PROVENANCE.md)、[全部八种子比较](EMA_COMPARISON.md)、[全部尝试及负面结果](EMA_ATTEMPTS.md)。大权重、失败源码和完整实验现场只保留在本地。


本项目用于复现 CVPR 2026 论文 **Multi-Metric Representation Learning Strategy Based on Clustering for Fine-Grained Multimodal Sentiment Analysis**。

## 当前状态

2026-12-07 已完成 [自适应 k 新增种子复核](ADAPTIVE_K_MULTISEED.md)：1111/4444/5555 三种子、9 个组合（6 个新增）。Fixed7S/Fixed6S/GateS 平均验证 MAE 为 .692182/.697786/.707269；GateS 在两个新增种子上均差于固定 6/7 簇，当前门控优势未复现。16 份最佳/末轮模型验证重载差异均为 0，未读取测试集，配置未调整。

2026-12-06 已完成 [固定 k=6 匹配训练对照](FIXED6_CONTROLS.md)：Fixed6S/Fixed6D 的验证 MAE 为 .706738/.701735，相对固定 7 簇分别变差 .015940、改善 .005387。GateS 相对 Fixed6S 仅好 .000931，尚无稳定自适应优势。新增可选末轮完整检查点保存；四份 best/last 独立重载差异均为 0，未读取测试集。

2026-12-06 已完成 [固定 GateS 参数的剪枝诊断](ADAPTIVE_PRUNING_DIAGNOSTIC.md)：6 簇/全部 7 簇/关闭几何的验证 MAE 为 .7058/.7142/.7190。关闭槽位 4 在这个模型上有局部收益（63 条改善、38 条受损），但仍未超过单独训练的 FixedS；不能据此声称泛化提升。模型状态不变、原预测重载差异为 0，仅读取验证集。

2026-12-06 已实现可选的 sigmoid 自适应簇门控，并完成 6 组各 12 轮的训练/验证 pilot。真实训练末轮可从 7 簇降至 6/5 簇，全部验证预测重载差异为 0；最低验证 MAE 为 GateD0 的 .6871，但该最佳模型仍保留 7 簇，尚未证明剪枝改善预测。未读取测试集，默认配置不变。详见 [门控设计、边界与实验结果](ADAPTIVE_K.md)。

2026-12-06 已完成原型路由三种子复核：RawS/RawD/L2S/L2D 共 12 个组合（8 个补跑），平均验证 MAE 为 .6753/.6788/.6740/.6724。L2D 平均最低，但新增两个种子的规范化收益方向相反、平均仅 .0004，单种子明显改善未稳定复现。全部重载预测差异为 0，未读取测试集。详见 [三种子结果与配对分析](PROTOTYPE_MULTISEED.md)。

2026-12-06 已完成路由 L2 规范化对照：H7/S7/D7 的验证 MAE 为 .6718/.6809/.6705；D7 改善较明显，S7 几乎不变，模态分离未缓解。六份新旧模型独立重载差异均为 0，未读取测试集，默认路由不变。详见 [规范化设计与结果](ROUTING_NORMALIZATION.md)。

2026-12-06 已完成固定 k=7 的 H7/S7/D7 单种子匹配诊断：验证 MAE 为 .6744/.6809/.6889；软分配尚未优于硬分配，并发现明显模态分离。三组初始状态一致、全部验证预测独立重载差异为 0，本轮未读取或评估测试集。详见 [对照结果与训练诊断](PROTOTYPE_CONTROLS.md)。

2026-12-06 开始改进阶段：新增可切换的固定 k=7 持久可学习原型与软分配，见 [第一阶段设计、损失定义与验证](SOFT_PROTOTYPES.md)。该阶段不含自适应 k；后续门控实现见上方记录。

2026-12-04 已完成 [C_paper 正式三种子对照](TRIPLET_MULTISEED_RESULTS.md)：仅改变三元组选择规则，三份完整 checkpoint 重载预测一致。平均 MAE/Acc-5/7 未改善，二分类指标有所提高；sum/eq20 正式变体仍未运行。

已完成 [C 固定模型验证集偏置诊断](C_VALIDATION_GEOMETRY.md)：三个 checkpoint 在 gamma=.05 开/关时保持完整状态不变，平均 MAE 几乎不变；记录逐种子分类纠错、新增错误和方向分析，该诊断本身不训练。

2026-12-04 已完成 A/B/C 各三个种子的正式结果验收、九份完整 checkpoint 的全量独立重载，以及 A 组空中心/重复加载边界修复。详见 [正式结果与验证](MOSI_ABC_RESULTS.md)。此前工程配置与短程验证见 [工程验证与实验命令](ENGINEERING_VALIDATION.md)。

已完成[论文一致性核查](PAPER_CONSISTENCY.md)，随后按用户要求实现可切换的论文三元组定义，见[三元组对照实验](TRIPLET_EXPERIMENT.md)。仅验证集选模仍是本项目采用的协议；本次仅对照一个公式差异，不称为严格论文复现。

进一步完成[固定输入损失分项诊断](TRIPLET_DIAGNOSTICS.md)：只读取两个模型与训练集，比较有效约束、实际损失及梯度贡献，不更新参数或调参。

已完成环境、MOSI/BERT 数据准备、官方逻辑基线和几何评估修复实验。当前 `src/` 默认仅按验证 MAE 选模，早停后恢复完整状态并评估一次测试集，见 [验证集选模实验](VALIDATION_EXPERIMENT.md)。此前结果见 [几何分支修复实验](GEOMETRY_EXPERIMENT.md)和[官方运行验证](OFFICIAL_SMOKE.md)。保留的算法差异见 [复现说明](REPRODUCTION.md)。环境与数据使用方法分别见 [环境说明](ENVIRONMENT.md)、[数据准备](DATA.md)。

## 项目文件

- `official/`：官方提交 `f83742052509769d488b5a204003a53cf1e60967` 的原始源码快照。
- `src/`：适配本地路径、补齐日志方法、修复评估传参和 checkpoint，并默认仅按验证集选模的运行副本。
- `SOURCE_MANIFEST.json`：源码文件校验值和来源信息。
- `REPRODUCTION.md`：论文与代码对照、运行问题、数据要求、训练配置及验收步骤。
- `environment.repro.yml`：待安装验证的精简环境配置。
- `requirements-lock.txt`：本机验证后的 Windows/Python 3.8 完整依赖版本。
- `scripts/setup_environment.ps1`、`scripts/check_environment.py`：环境重建与 CUDA 检查脚本。
- `audit_official.py`、`audit_results.json`：离线参数及调用签名核查脚本与结果。
- 根目录 PDF：论文主文与补充材料。

## 分支约定

- `main`：初始复现基线及后续审核通过的改动。
- `codex/reproduce`：复现工程修复、环境配置和训练工作分支。
- `improvement`：可学习聚类等模型改进及其受控对照。

保留 `official/` 原始快照作为对照，复现改动在 `src/` 中进行。数据、权重、训练日志和临时文件不提交到 Git。

## 来源

官方仓库：[hurriedpi/MMRest](https://github.com/hurriedpi/MMRest)。官方源码的 MIT 许可保留在 [official/LICENSE](official/LICENSE)。论文及补充材料的权利归其各自权利人所有。
