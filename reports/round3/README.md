# 第三轮轻量证据索引

研究结论见仓库根目录的 [ROUND3_REPORT.md](../../ROUND3_REPORT.md)，完整逐种子表见 [ROUND3_RESULT_TABLES.md](../../ROUND3_RESULT_TABLES.md)，可执行复现入口见 [ROUND3_REPRODUCE.md](../../ROUND3_REPRODUCE.md)。

本目录保留结构化证据，完整权重、验证预测张量、逐轮轨迹、控制台日志和未保留实现留在本地研究现场。公开负面结果不等于把完整搜索实现或提交历史推送到成果分支。

|证据|用途与边界|
|---|---|
|`training_attempts.json`、`metrics.csv`|真实训练的终态账本、配置、源码/数据指纹、同一 MAE 所选 best 的指标与资源。筛选、确认、消融、内部检查及完整重放分别记账；独立重载不算训练。|
|`confirmation_frozen.json`、`confirmation_frozen_results.json`|唯一正式候选 G1、两个参考、三个新 seed 的冻结方案及完整配对结果；只有这一组决定预登记的实用保留门槛。|
|`confirmation_all_audit.json`|冻结配置、源码、数据、共有初始化、预算和重载检查；审计本身不是从头重训。|
|`confirmation_subgroups.json`、`confirmation_error_transitions.json`|同一个 MAE-selected best 的区间与误差转移描述，属于事后分析，不是新的选模规则或独立显著性证据。|
|`internal_split_preregistered.json`、`internal_protocol_preregistered.json`、`internal_frozen_results.json`|原官方 train 内的视频分组划分，1007/277 条，三 seed 重新从原 BERT 训练。不是从未接触的独立数据，不保证说话人不交叉。|
|`internal_all_audit.json`、`internal_subgroups.json`|内部完整配对的来源/预算审计和分组结果。强负情感 −3 档仅 1 条，不能据此评价该区间的稳定性。|
|`fixed_aux_ablation_frozen.json`、`fixed_aux_ablation_frozen_results.json`、`fixed_aux_mechanism_comparison.json`|eta=.0054 固定权重机制对照，事先登记，新增三次训练，复用同一正式组的六条兼容参考；不是第二个可在结果出现后替换 G1 的候选。|
|`internal2_budget_decision.json`|可选第二份内部划分的整组时间/空间决策。若实际执行，另附 `internal2_*` 方案、结果和审计；单 seed 只作补充描述。|
|`matrix_analysis.json`、`matrix_checks_final.json`|seed31301 的四组合机制矩阵，仅一个训练 seed；不能据此宣称 EMA 或原型普遍有效/无效。|
|`matrix2_frozen.json`、`matrix2_budget_decision.json`|第二内部划分放不下时才考虑的两次机制补充，固定使用首个正式 seed40401。若执行，`matrix2_results.json` 给出四个 200 轮组合及来源检查；不能与首矩阵的 60 轮成绩混池。|
|`fusion_ema_optimizer_audit.json`|两条融合＋EMA 训练的最终审计批次：参与模块参数的优化器归属、梯度及 EMA 更新次数；同时记录与匹配无 EMA 参考首次学习率、训练损失分歧轮次。不声称所有参数在所有批次都有非零梯度。|
|`G1_two_seed_screen_results.json`、`S1_two_seed_screen_results.json`|两个筛选 seed 的候选比较，60 轮预算，与正式 200 轮组分开。其余负面方向见根目录 `ROUND3_ATTEMPTS.md`。|
|`gate_diagnostics_final.json`、`G1_screen_batch_size_diagnostics.json`|训练日志中的表示梯度、门控比例和尾批描述，不证明参数空间下降保证、浮点不稳定或因果机制。|
|`training_budget_final.json`|固定 60/100/150/200 轮前缀的事后收敛描述，不是经过新数据验证的早停协议；未保留 checkpoint 的次指标不会被编造。|
|`D02_plan.json`、`D02_summary.json`|选中 checkpoint 的只做前向诊断。输入置零属于分布外干预，不能当成重新训练单模态模型的消融。|
|`identity-D01-agreement-identity.json`|四轮诊断恒等前缀重放，不是完整训练重放。|
|`release_static_checks.json`、`release_boundary_checks.json`、`reproduction_metric_checks.json`|CPU 状态/梯度、参数边界及保存预测计分检查，不能替代独立 checkpoint 重载。|
|`release_independent_reloads.json`|干净成果源码下六个原研究 checkpoint 的独立加载检查，属于推理验证。|
|`release_full_replay_comparison.json`、`release_source_final_check.json`|按预登记首个 seed40401，从原 BERT 完整重放 G1 200 轮，并比较轨迹、初始化、选中状态及预测。不是全部 seed 的从头重跑，也不证明 inference best 可精确续训。|
|`data_fingerprints.json`、`data_boundary_audit.json`|允许使用的 train/dev 与 BERT/tokenizer 指纹；入口和重载的数据访问边界。没有操作系统级全文件访问追踪声明。|
|`normalization_boundary_audit.json`|当前 loader 与训练集原型初始化的拟合边界，覆盖正式和内部 18 次初始化记录；不声称重新审计历史原始特征提取。|
|`original_workspace_preservation_check.json`、`original_workspace_final_preservation_check.json`|收尾复核中，启动时的已跟踪补丁原始字节及统一换行后的哈希均一致，原 97 个未跟踪条目仍存在；后者是存在性检查，不是没有启动哈希情况下的字节一致声明。|
|`local_artifacts_final.json`|逐次核对本地完整产物、训练源码快照哈希、实际轮数与步数。最早两条 launcher 没有后来增加的实际预算字段，公开汇总从原轨迹及统计补齐，原记录不改写。此清单检查不再次加载权重，独立重载证据另列。|
|`evidence_package.json`|整理前后文件哈希及路径替换说明，便于追溯公开证据到本地原始记录。|

## 指纹与历史快照

研究时的源码指纹包含本地完整搜索实现。干净成果源码只保留 G1 与必要支持，因此两套原始文件 SHA256 不应被说成相同。发布验收用真实完整重放验证清理没有改变保留路径的记录轨迹；`release_source_final_check.json` 另记录运行字节 SHA256 和应用 Git 文本过滤后的源码 blob ID，以对应最终提交及 Windows 换行差异。

部分 JSON 是带有创建时间的历史快照，例如正式保留决定创建时仍等待发布验收。它们的原始时间与阶段说明保留，最终完成范围以根报告和独立验收文件为准。方案中的源码提交、冻结哈希和种子顺序没有根据后续结果重写。

公开整理会将本机绝对路径替换为 `<OUTPUT_ROOT>`、`<RESEARCH_WORKSPACE>` 等占位符，并重新格式化 JSON。方案中记录的原冻结哈希对应整理前的本地字节，不能直接拿路径替换后的 JSON 去验证；两者在 `evidence_package.json` 中分别列出。数字、种子、指标及源码/输入指纹保持原值。

正式和内部数据的结果分别解释，不跨划分直接相减。新增 seed 衡量训练随机性；它既不是新增独立数据，也不能消除同一 229 条官方 dev 多轮使用带来的选择偏差。
