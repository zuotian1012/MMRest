# 第三轮复现入口

结论、逐种子结果和证据边界见 `ROUND3_REPORT.md`。这里说明如何从原预训练模型重新执行；`best.pt` 是推理状态，不是完整续训状态。

## 环境与输入

本轮使用 Python 3.8.20、PyTorch 2.4.1+cu124、RTX 3060 Ti 8GB。沿用仓库现有环境及依赖锁定文件，不需要为了本轮复现升级依赖。以下命令中的 `python` 必须指向对应环境。

在仓库根目录执行。准备已有的 `pretrained/bert-base-uncased`，其中权重、配置及 tokenizer 文件须与 `reports/round3/data_fingerprints.json` 一致。可复用原有目录联接，不必复制或重新下载。

`--data-path` 指向包含 `MOSI/train.pkl` 和 `MOSI/dev.pkl` 的数据根目录。官方划分为 1284/229 条。入口只核对并使用 train/dev，不读取封存 test；不需要提供 test 文件。数据和 BERT/tokenizer 哈希不匹配会停止。

同一时刻只运行一个 GPU 训练。每次输出目录必须是新的，旧的输出、launcher 或 console 文件存在时入口会拒绝覆盖。输出所在磁盘应至少保留 2 GiB 可用空间。默认只保存必要的 best，不保存每轮大权重。

## 单次 G1 正式复现

```powershell
python scripts/run_round3_reproduction.py --variant g1 --seed 40401 --protocol confirm --split official --data-path "C:/path/to/datasets" --run-dir "C:/path/to/new-runs/Q40401-G1"
```

`confirm` 固定为 200 epochs / patience200；`screen` 固定为 60/60。两者不能混为公平比较。物理 batch64、FP32、完整 seed 协议、原学习率调度保持配置值。预热轮不参与选模，以连续未裁剪的验证 MAE 选同一个 best；Acc5/Acc7/Corr 从该 best 计算。

入口会保存完整命令、实际配置、源码与输入指纹、epoch/step 数、耗时、峰值 allocated 显存、轨迹、best、验证预测，并在训练成功后用独立进程重载检查。重载成功后的 `round3-metrics.json` 汇总同一 best 的 MAE、Acc5、Acc7、Corr 和样本数。`--print-only` 只打印命令，不核验输入，也不训练；不能将它算作复现成功。

## 三个正式种子的完整配对组

将路径改为本机实际位置，以下 PowerShell 循环按 seed 依次运行三种方法，不并行训练：

```powershell
$dataRoot = 'C:/path/to/datasets'
$round3Output = 'C:/path/to/new-runs'
foreach ($seed in 40401, 40402, 40403) {
    foreach ($variant in 'fusion', 'ema', 'g1') {
        python scripts/run_round3_reproduction.py --variant $variant --seed $seed --protocol confirm --split official --data-path $dataRoot --run-dir "$round3Output/Q$seed-$variant"
        if ($LASTEXITCODE -ne 0) { throw "Inspect failed attempt before continuing: $seed $variant" }
    }
}
```

|variant|含义|
|---|---|
|`fusion`|参考 A：关闭原型辅助损失、几何修正和 EMA；仍保留共有原型构造与预热初始化|
|`ema`|参考 B：连续 `soft_pairs` Soft7＋EMA，decay=.98|
|`g1`|B 上增加训练期表示梯度点积符号门控；eta=.01、gamma=.05、K=7|
|`fusion_ema`|机制对照：基础融合＋EMA，必须显式启用窄范围支持；不是算法创新|
|`soft7`|机制对照：连续 Soft7，无 EMA|
|`fixed_aux`|机制对照：B 的 eta 固定为 .0054，无梯度门控；不是新保留候选|

原有默认值和发布路径约束保留。新组合只开放已核对的 MOSI train/dev 范围，不接受随意更换原型、几何、EMA 或续训组合。未保留的语义插值、一致性、模态辅助头和 Mixup 实现没有迁入此分支，其完整运行现场留在本地研究目录。

## 固定权重与补充机制对照

复用上面同 seed、同协议已完成的 A/B/G1 作为参考，固定权重对照逐 seed 执行：

```powershell
foreach ($seed in 40401, 40402, 40403) {
    python scripts/run_round3_reproduction.py --variant fixed_aux --seed $seed --protocol confirm --split official --data-path $dataRoot --run-dir "$round3Output/L$seed-fixed_aux"
    if ($LASTEXITCODE -ne 0) { throw "Inspect fixed-weight control: $seed" }
}
```

补充 EMA 矩阵只用预登记的首个正式 seed40401。完成下面两项，并与同一协议的 `fusion`、`ema` 配成四组合；不能把 60 轮筛选结果填入这个 200 轮矩阵：

```powershell
foreach ($variant in 'fusion_ema', 'soft7') {
    python scripts/run_round3_reproduction.py --variant $variant --seed 40401 --protocol confirm --split official --data-path $dataRoot --run-dir "$round3Output/K40401-$variant"
    if ($LASTEXITCODE -ne 0) { throw "Inspect supplementary mechanism control: $variant" }
}
```

这些控制只作机制描述，不是新的候选身份，也不能根据其结果更换 G1 的正式种子或保留规则。

## 内部视频划分

本检查仅使用原官方 train。视频分组、样本索引及训练文件哈希已经固定，不据结果重划分。它是历史训练数据上的内部稳健性检查，不是全新独立数据，也没有可靠说话人不交叉保证。

先生成一个不存在的新目录：

```powershell
python scripts/materialize_round3_internal_split.py --source-train "C:/path/to/datasets/MOSI/train.pkl" --plan reports/round3/internal_split_preregistered.json --output-mosi "C:/path/to/round3-internal/MOSI"
```

得到 1007 条内部训练和 277 条内部验证，42/10 个视频组不交叉。若只核对已有衍生文件，在同一命令后加 `--verify-existing`，工具会逐字节比较，不覆盖文件。原始 train/dev 不会被改写。

然后对 50501、50502、50503 分别按 `fusion`、`ema`、`g1` 顺序运行。例如：

```powershell
python scripts/run_round3_reproduction.py --variant g1 --seed 50501 --protocol confirm --split internal --data-path "C:/path/to/round3-internal" --run-dir "C:/path/to/new-runs/I50501-G1"
```

所有方法都从原预训练 BERT 开始，不加载已经见过内部验证样本的 MMRest checkpoint。内部结果只作描述性稳健性证据，不重新筛选或调整 G1。

## 验收范围

```powershell
python scripts/test_ema_candidate.py
python scripts/test_round2_candidates.py
python scripts/test_round3_auxiliary.py
python scripts/test_round3_release.py
```

这些是 CPU 状态/梯度与配置边界检查。独立检查点重载由复现入口自动执行，完整从头复现需要真正跑完对应的训练预算；三者不能互相替代。本轮实际做了哪些重载、部分轨迹检查和完整重放，以报告及 `reports/round3` 中的验收记录为准。

跨机器耗时不应直接当作方法差异。表中的时间是 main.py 记录范围，包含建立、训练、验证及选中状态恢复，单独重载不计入；显存口径是峰值 CUDA allocated，不是 nvidia-smi 占用或 reserved。
