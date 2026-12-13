# Hybrid Query 消融

此目录仅提供消融入口，不复制训练代码。复用 `sim_main.py`、`train.py`、
原始九折跨网络划分、验证 BCE checkpoint 选择、ratio 阈值和全部评价指标。
`sim_main.py` 与 `real_main.py` 仍默认使用完整 Hybrid Query。

| 实验 | Query | 内部配置 |
| --- | --- | --- |
| full | h_i, h_j, r_ij, r_ji, d_ij, d_ji, g | hybrid |
| without_raw_lag | h_i, h_j, d_ij, d_ji, g | interaction |
| without_temporal_interaction | h_i, h_j, r_ij, r_ji, g | lag |

消融时实际删除对应输入并调整 Query MLP 输入宽度，不使用置零特征替代。
without_temporal_interaction 不创建 Learnable Temporal Interaction 模块。
TCN、Spatial Attention、Memory、Decoder 和损失公式保持不变。
因此各组参数量会有差异，训练摘要记录实际参数量。

从项目根目录运行三组、每组三种子九折实验：

```bash
python MemoryEC/ablation/query_main.py --seeds 42 43 44
```

只运行指定组或指定折：

```bash
python MemoryEC/ablation/query_main.py --variants without_raw_lag --seeds 42 --fold 1
python MemoryEC/ablation/query_main.py --variants without_temporal_interaction --seeds 42 43 44
```

所有共享训练参数均与 `sim_main.py` 一致，可以使用 `--help` 查看。
结果保存在 `MemoryEC/outputs/ablation/query/<variant>/<experiment>/`，
每组包含原有的 scene/family/network CSV、summary JSON、逐折 checkpoint 和训练记录。
入口拒绝覆盖已经存在的实验目录；需要重跑时先自行归档或移动对应目录。

比较时固定各组的数据划分、种子、训练参数、损失、checkpoint 选择和 ratio。
优先检查 F1、Precision、Recall、AUPRC、AUROC，按相同 fold/seed 配对比较。
只有旧实验的模型结构和这些设置全部一致时，才可以复用旧 Full、lag 或 interaction 结果；
不要仅凭配置名称相同就复用，也不要根据测试集或 MTLnet 参考连接挑选 checkpoint。

# Adaptive Relational Memory 消融

入口为 `MemoryEC/ablation/memory_main.py`。四组均使用完整 Hybrid Query、
相同四分类关系 Decoder、相同数据划分、ratio、验证 BCE 选模型及早停规则。
主实验默认仍为 Adaptive，不增加主入口的模式选项。

| 组别 | 检索及 Slot 归属 | 训练损失 |
| --- | --- | --- |
| no_memory | 无 Memory、无 Gate，四候选 Query 直接送入关系 Decoder | L_rel + L_edge |
| shared_memory | 所有候选共享普通 Key-Value Memory，无关系归属参数 | L_rel + L_edge + lambda_memory * L_mem |
| fixed_memory | Slot 按索引模 3 分给 Null/Directed/Reciprocal，不允许跨类检索 | L_rel + L_edge + lambda_memory * L_mem |
| adaptive_memory | 原始 S×3 可学习软归属，允许各关系共享 Slot | L_rel + L_edge + lambda_memory * L_mem |

No Memory 没有匹配证据，Decoder 的证据输入固定为 0，Memory Loss 记录为 0；
保持 Decoder 的输入宽度和关系特定评分头，避免同时改为逐边 Decoder。
Shared 使用相同余弦缩放和温度，证据为 logsumexp(scores) - log(S)，
不通过标签选择检索范围。由于 00 和 11 使用相同对称 Query，Shared 的这两个
Memory evidence 必然相同，它们由不同 Decoder head 区分。
因此 Shared 的 Memory Loss 能监督方向匹配，但无法单独区分 00/11，解释结果时需注意。

Fixed 总 Slot 数与其他有记忆组相同，至少为 3；三类容量差不超过 1。
例如 S=16 时 Null/Directed/Reciprocal 为 6/5/5。
固定的是归属，不是 Keys/Values：Keys/Values、Query 和 Decoder 仍正常学习。
使用硬 mask 和按有效 Slot 数归一化的匹配证据，不增加分配比例超参数。
Fixed 和 Adaptive 同时改变了归属是否可学习、是否允许共享，
该对比验证整体软分配方案，不应单独归因于其中一个因素。

运行四组、每组相同十个种子和九折：

```bash
python MemoryEC/ablation/memory_main.py --seeds 0 1 7 42 100 123 456 999 1234 2024
```

只运行指定对照：

```bash
python MemoryEC/ablation/memory_main.py --variants no_memory shared_memory --seeds 42 --fold 1
python MemoryEC/ablation/memory_main.py --variants fixed_memory adaptive_memory --seeds 42
```

输出为 `MemoryEC/outputs/ablation/memory/<variant>/seed_<seed>/<experiment>/`，拒绝覆盖已有目录。
每个 seed 独立调用共享流程，不计算跨 seed 的均值或标准差。
逐折结果保存在 `repeat_01/fold_XX/MemoryEC/results.json`，seed 记录在文件中。
保持原有被试预测聚合及同一网络内场景指标聚合，网络 CSV、summary JSON 也按 seed 独立保存。

应比较相同 seed/fold 下的 Full 与各对照，记录实际参数量。
No Memory 同时移除 Memory 辅助监督，这是无记忆设置的自然结果，不能声称四组损失完全相同。
不要根据测试集调固定分配比例；旧 `st_global_memory` 还改变了 Query 聚合与 Decoder，
不能直接当作这里的 Shared Memory 对照。

# Decoder Head 消融

入口为 `MemoryEC/ablation/decoder_main.py`。比较当前的关系特定评分头与单一共享评分头：

| 组别 | Decoder 结构 | 说明 |
| --- | --- | --- |
| `relation_heads` | 共享 Decoder Backbone + Null/Directed/Reciprocal 评分头 | Full Decoder 对照；Forward/Reverse 共用 Directed Head |
| `shared_decoder` | 相同 Backbone + 一个评分头用于 00/10/01/11 | 所有候选关系共享评分参数 |

两组均保留 Hybrid Query、Adaptive Relational Memory、Memory 检索、Gated Fusion、
四分类关系损失、Edge BCE、Memory Loss、训练划分、验证集 checkpoint 选择及早停设置。
正向与反向候选仍使用相同特征计算和相同评分参数，因此交换 ROI 顺序时两者应交换，
00/11 的对称 Query 也保持交换不变。区别仅在 decoder scoring head 的参数是否按关系类型区分。

运行两组相同种子与九折实验：

```bash
python MemoryEC/ablation/decoder_main.py --seeds 42 1234 2024
```

只运行 Shared Decoder 或指定折：

```bash
python MemoryEC/ablation/decoder_main.py --variants shared_decoder --seeds 42 --fold 1
```

结果保存在 `MemoryEC/outputs/ablation/decoder/<variant>/seed_<seed>/<experiment>/`，
已存在的输出目录不会被覆盖。`relation_heads` 是当前主模型 Decoder 作为公平对照，
原有 `sim_main.py` 和 `real_main.py` 不改变 Decoder 默认配置。
