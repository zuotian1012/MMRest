# 可选 EMA 候选：小幅验证集收益

这是在固定MOSI验证集上观察到小幅收益的候选版本。EMA是[已有指数权重平均方法](https://docs.pytorch.org/docs/stable/generated/torch.optim.swa_utils.AveragedModel.html)的适配；**未声称测试集提升、统计显著性或新算法创新**。默认EMA关闭，BERT默认学习率仍为5e-5；低学习率不升为默认。

发布后范围修订：EMA现在在参数解析时明确拒绝非MOSI数据集，使代码边界与本页已验证范围一致。其他数据加载路径未经过同等train/dev隔离验收，不能仅凭`skip_test`选项将其视为受支持组合。此补丁只收紧启动条件，不改变MOSI训练、推理、默认学习率或本页分数；原完整轨迹复现证据对应首次发布提交`79df55e`，新补丁的12项拒绝/正确性检查见[范围验收](reports/ema_candidate/scope_guard_acceptance.json)。第二轮研究仍明确从`79df55e`开始，未重置其时间或参考。

## 结果与边界

共同八个训练种子6666、7777、8888、9999、20261～20264，均从原预训练起点开始，batch64、200轮上限、10轮无改善早停、按验证MAE选择同一检查点。训练1284例、验证229例；全程只访问train/dev。不同种子不是新的独立数据集，验证集已被反复用于研究。

|方案|MAE均值±样本SD|Acc5 %|Acc7 %|Corr|平均训练秒|峰值allocated MiB|
|---|---|---:|---:|---:|---:|---:|
|连续几何Soft7参考|.680123 ± .011912|53.985|44.978|.816668|219.86|3315.44|
|同参考+EMA(.98)|.677186 ± .012376|55.295|45.688|.814804|246.95|3736.55|
|BERT学习率减半，仅作取舍摘要|.678972 ± .003562|55.295|46.179|.814075|350.44|3315.92|

EMA配对ΔMAE为−.002937±.005149，6/8种子改善，6666及20262退步；Acc7平均增加.710个百分点，但Corr平均下降.001865。训练时间约+12.3%，峰值分配显存约+421MiB，没有增加可学习参数或推理分支。低学习率只有3/8种子MAE改善，时间约+59.4%，不是稳定优于参考的方法。

原六种子的细粒度分析还发现中性0档及弱正面1档MAE退步；平均收益不代表所有情感强度都更好。EMA的逐样本跨种子预测方差下降不等于MAE分数方差下降，更不是独立泛化证据。原两对确认、四对补充、最后八种子并集分别保留，完整逐种子数值与配对差见[比较表](EMA_COMPARISON.md)和[JSON](reports/ema_candidate/eight_seed_comparison.json)。

## 配置与可执行命令

环境沿用[requirements-lock.txt](requirements-lock.txt)：已验证Windows、Python3.8.20、PyTorch2.4.1+cu124、CUDA12.4、RTX3060Ti8GB。没有新依赖。此处版本号按两次完整重放的[实际环境记录](reports/ema_candidate/verified_environment.json)更正，环境及数值结果没有变化。数据与预训练模型不随仓库发布：按[DATA.md](DATA.md)准备train/dev，BERT放在 `pretrained/bert-base-uncased/`。输入指纹见[清单](reports/ema_candidate/input_fingerprints.json)，不要为了复现而读取test。

在项目根目录、已激活对应Python环境中：

```powershell
python scripts/test_ema_candidate.py
python scripts/run_ema_candidate.py --variant soft7 --seed 1111 --run-dir runs/published-soft7-1111 --data-path official/MMRest/datasets
python scripts/run_ema_candidate.py --variant ema --seed 1111 --run-dir runs/published-ema-1111 --data-path official/MMRest/datasets
```

顺序执行，一次一个GPU训练进程。运行目录必须全新；命令拒绝覆盖已有结果。种子可替换为表中的八个种子，其他配置保持冻结；`--print-only`只打印实际命令，不训练。完整配置分别为[参考](experiments/mosi_soft7_published.json)、[EMA](experiments/mosi_ema_published.json)。每次运行自动保存实际配置、源码哈希、环境、完整命令、轨迹、验证预测和best权重，并独立重载复核。不是从上一轮已训练权重继续优化。

MAE使用连续预测；Acc5/7按NumPy clip至[-2,2]/[-3,3]再round；Corr为Pearson。最优轮次以未裁剪验证MAE选择，warmup轮不参与选模。训练秒包含初始化、逐轮验证和保存，并非隔离的纯GPU性能基准。

## 已验证与明确不支持

已验证路径是MOSI、无门控Soft7、soft assignment、raw路由、Figure2连续soft_pairs、推理版best，EMA衰减.98。源码平均类的浮点更新、整数状态复制、临时交换/异常恢复、RNG不变与state往返已检查；发布源码另做完整参考/EMA1111配对重跑和独立加载验收，见[验收摘要](reports/ema_candidate/publication_acceptance.json)。

EMA默认0表示关闭。EMA+门控、硬分配、L2路由、硬几何、测试加载、完整训练检查点、resume或保存last会明确拒绝。本次没有实现EMA精确续训，也没有把推理权重称为完整训练状态。其他已发布历史路径保留，但不因代码仍存在就宣称本轮重新验收过全部组合。

## 来源与失败证据

版本链见[来源说明](EMA_PROVENANCE.md)：干净已发布4808be7 → 研究前未提交连续几何/存储改动 → 本轮真实Soft7 → 可选EMA。不能把早期硬选最近双中心的固定七原型分数当作同一基线。

第一轮完成44次研究训练、1次完整重复复现，另保留1次0轮失败；[完整尝试索引与负面结论](EMA_ATTEMPTS.md)没有删除不利种子。仓库只发布轻量摘要、指纹和必要源码；全部失败实现、大权重、原日志、重复源码、数据、BERT和环境在原本地研究现场保留，不上传。
