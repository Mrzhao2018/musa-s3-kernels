![MUSA S3 Kernels · TileLang-MUSA on MTT S5000](assets/cover.svg)

[English](docs/EN.md) · [优化复盘](docs/design.md) · [评测数据](benchmarks/s5000.csv) · [参考实现](checks/reference.py)

摩尔线程 MUSA 算子挑战赛 S3 的个人实现。两道题在 **MTT S5000** 上各通过 12 组测试。相对各自第一份通过评测的实现，TopK 加速 **6.70×**，Fused MoE 加速 **2.24×**。

| 算子与源码 | 初版耗时 | 最佳耗时 | 性能分 | 对照版本 |
|:--|--:|--:|--:|:--|
| [Indexer TopK Transform · V77](kernels/indexer_topk_v77.py) | 1.1402 ms | **0.1703 ms** | 91.24 | [V54](baselines/indexer_topk_v54.py) |
| [Fused MoE · V114](kernels/fused_moe_v114.py) | 2.1176 ms | **0.9466 ms** | 85.86 | [V102](baselines/fused_moe_v102.py) · [V111](baselines/fused_moe_v111.py) |

耗时为评测系统报告的加权几何平均值。按两题未舍入分数和 40% / 60% 权重估算，综合 **88.02 分**。最终排名及复测成绩以赛事官方为准。V114 根据提交顺序和文件大小匹配，未逐字比对线上源码。

## 两个关键选择

### TopK · 只细分影响结果的桶

对有效区间做分桶计数，直接输出高于阈值的候选，只在边界桶内继续筛选。写回时完成页表映射或偏移转换。单行长序列和多行输入走不同的并行路径。[查看入口](kernels/indexer_topk_v77.py)

### MoE · 按专家负载选择访存方式

同一专家的 token 聚到一起，减少重复读权重。大批量 BF16 路径用每位专家的平均路由数估计负载。低于 8 时保留普通加载，达到 8 时用两路 TME 预取 Gate 和 Up 权重。

| S5000 实测耗时 | V102 普通加载 | V111 单路预取 | V114 双路预取 |
|:--|--:|--:|--:|
| #10 · 平均 1.5 条路由 / 专家 | 1,362 μs | 1,374 μs | 1,363 μs |
| #12 · 平均 10 条路由 / 专家 | 1,594 μs | 1,250 μs | **1,179 μs** |

#12 耗时下降 **26.0%**。#10 沿用普通加载，耗时基本持平。一次将异步路径用于两种负载的实验曾在 #10 超时。[查看实验边界和失败记录](docs/design.md)

## 本地验证

在仓库根目录运行。第一条命令仅依赖 Python 标准库，后两条用于独立的 PyTorch 参考检查。

~~~bash
python benchmarks/report.py
python -m pip install torch
python -m checks.smoke
~~~

CPU 模式检查 18 组 TopK 输入及 6 组小型 MoE 输入，不加载 TileLang。已有匹配的 MUSA 驱动、PyTorch、torch_musa 和 TileLang-MUSA 的机器可单独运行以下命令。请保留设备环境配套的 PyTorch。

~~~bash
python -m checks.smoke --device musa
~~~

设备脚本调用两个文件的 run_kernel，检查输出与参考结果。它没有覆盖大规模 MoE 路径，也未在本仓库打包后用 S5000 重新运行。表中数据来自原始 OJ 评测。独立运行需要适配比赛输入约束，详见[接口与测试说明](docs/design.md)。

## 仓库导航

- [kernels](kernels/) 存放两份独立实现，各文件均可单独阅读。
- [baselines](baselines/) 保留三个通过评测的中间版本，方便比较源码。
- [benchmarks](benchmarks/) 记录关键版本、计分组耗时和汇总脚本。
- [checks](checks/) 提供 PyTorch 参考实现和小规模正确性检查。
