# MUSA S3 Kernels

[中文首页](../README.md) · [Measurements](../benchmarks/s5000.csv) · [Reference implementations](../checks/reference.py)

Two TileLang-MUSA kernels for the Moore Threads S3 operator challenge on the MTT S5000. Both passed all 12 evaluation cases. The ratios below compare weighted geometric mean latency with the first accepted submission for each task.

| Kernel | Initial | Best | Speedup | Score |
|---|---:|---:|---:|---:|
| [Indexer TopK Transform](../kernels/indexer_topk_v77.py) | 1.1402 ms | 0.1703 ms | 6.70× | 91.24 |
| [Fused MoE](../kernels/fused_moe_v114.py) | 2.1176 ms | 0.9466 ms | 2.24× | 85.86 |

**TopK** partitions scores into buckets, refines candidates near the selection threshold and maps selected indices into paged or offset-based storage. A separate path handles single long rows.

**Fused MoE** groups routes by expert. For large grouped BF16 workloads, the implementation switches to two independent TME transfers for Gate and Up weights when the mean number of routes per expert reaches eight. Case 12 dropped from 1,594 to 1,179 μs versus V102. Case 10 retained ordinary loads after an earlier asynchronous variant timed out.

## Run locally

From the repository root, run the first command with standard Python. The second requires PyTorch and runs reference checks on CPU.

~~~bash
python benchmarks/report.py
python -m checks.smoke
~~~

With a matching MUSA stack, torch_musa and TileLang-MUSA, use the following command for a small device check.

~~~bash
python -m checks.smoke --device musa
~~~

The device runner has not been rerun on S5000 since packaging and does not exercise the large MoE paths. The table uses historical judge data, with 20 warmups and the median of 50 timed runs per case. The estimated 40/60 composite is 88.02. The final MoE result is attributed to V114 by submission order and file size. The online source was not independently compared byte for byte.
