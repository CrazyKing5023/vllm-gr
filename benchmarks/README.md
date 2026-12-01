# Benchmarks

Use a [source checkout that matches the installed runtime](../docs/cli/bench.md).
Follow the [GR dispatch setup](../docs/cli/README.md#enable-gr-dispatch) to run
`vllm bench --gr --list` and invoke the registered scenarios.

| Directory | Workloads | Guides |
| --- | --- | --- |
| `beam_search/` | `beam-performance`, `beam-performance-ab`, `beam-recall` | [Benchmark guides](../docs/benchmarking/README.md#choose-a-benchmark), [Recall gate](../docs/contributing/ci/benchmark_acceptance.md#gpu-five-task-recall) |
| `open_one_rec/` | `open-one-rec` throughput, `ab-offline` cold/warm latency, OneRec accuracy, dataset and catalog tools | [OneRec benchmarks](../docs/benchmarking/README.md), [Offline A/B](../tools/AB_Tests/README.md), [Accuracy](../docs/benchmarking/accuracy.md), [Catalog tools](open_one_rec/tools/README.md) |
| `qwen/` | `qwen-v1` offline Beam performance and profiling | [Qwen benchmark](qwen/README.md) |

[`metrics.py`](metrics.py) contains shared latency statistics for the OneRec
benchmarks, Beam latency gate, and Qwen benchmark.

## Single-card MLU Beam latency

In the [supported MLU environment](../plugins/mlu/README.md), use
`python -m benchmarks.beam_search.measure_latency` with the `prepare`, `offline`,
and `online` modes. Pass `--backend mlu --batch-sizes 1` and keep the model,
constraint triples, prompt, width, token counts, and output directory identical
across modes. This selects BF16 eager V1 with Prefix Cache disabled, not the
CUDA graph workload. For the HTTP case, start a loopback GR server with the
prepared `gr-config.yaml` settings and the same eager, cache, and capacity
options. With synthetic triples, treat the result as a performance baseline,
not RecIF recall or accuracy.
