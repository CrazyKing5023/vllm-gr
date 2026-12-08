# Cambricon MLU installation

The built-in MLU backend targets the Cambricon MLU580 and the pinned vendor
runtime in [RFC #603](https://github.com/vllm-project/vllm-gr/issues/603).
Native generation uses the vendor Worker, ModelRunner V2, Attention and
BatchQueue. The OneRec smoke uses BF16, one prompt, fixed Beam width four
and three generated SID tokens between the configured markers.

## Runtime

Start with Cambricon PyTorch Container `v26.10.0` on the target MLU host. Use
the Python 3.11, Torch `2.14.0` and `torch-mlu` `1.35.1+torch2.14.0` image
variant with its NeuWare userspace. Follow the vendor order for CNNL Extra,
the companion wheels and the paired `vllm`
`0.33.0+mlu0.18.0.pt214` and `vllm-mlu` `0.18.0+vllm0.33.0.pt214` wheels in
the same environment. Install `torch_mlu_ops` `1.15.1+torch2.14.0` for this
candidate. The P0 probe records the imported builds, native ABI and device
primitive results. [Runtime setup and provenance](../../../tools/mlu/README.md).

On a host without Docker, use a Forge image imported from the same archive,
or an isolated Python 3.11 environment using the matching vendor wheels and
NeuWare libraries. The wheel environment can establish its own runtime ABI
and operator evidence. Record its provenance separately from the container
image digest.

## Install vLLM-GR

Install into the prepared vendor Python 3.11 environment. The MLU target
packages the backend in `vllm-gr` and keeps the vendor PyTorch and vLLM
distributions supplied by the environment.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip install -e . --no-build-isolation
```

For an installed-wheel check, build the single `vllm-gr` wheel with the same target
and install it into the prepared environment.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip wheel --no-deps --no-build-isolation . --wheel-dir dist
python -m pip install dist/vllm_gr-*mlu-py3-none-any.whl
```

Follow the [CLI patch instructions](../../cli/README.md#enable-gr-dispatch) to
enable `--gr` on Cambricon vLLM. Validate the selected native runtime with
`vllm check-env --gr`.

## OneRec installed-wheel smoke

Use the verified local [OneRec-1.7B snapshot](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b).
Set `ONEREC_MODEL` to its local path and `MLU_IMAGE_DIGEST` to the prepared
image digest. The command uses the installed wheel from outside the checkout
and writes its evidence under `MLU_REPORT_DIR`.

```bash
export MLU_IMAGE_DIGEST
bash tools/mlu/run_release_smoke.sh onerec "$ONEREC_MODEL" 4 "$MLU_REPORT_DIR"
```

This command checks native and GR Worker startup, offline ranking and scores,
standard `vllm serve --gr` with sequential and concurrent requests, and
request cancellation and failure recovery. The public fixture has four SIDs.
Set `MLU_SMOKE_GRAPH_MODE=decode` or `combined` on the same command to
qualify Decode or Prefill-plus-Decode graph execution. The eager and graph
smokes select paged Decode for this OneRec profile. Find the individual
reports and effective settings in the run's `summary.json`.

For serving with your own OneRec Video table, follow the
[catalog and request walkthrough](../../user_guide/onerec_quickstart.md)
and use the runtime settings below. Quality evaluation with labeled Video
data and wider release profiles have separate gates.

Run the Video-100 accuracy gate with an authorized local `benchmark_data`
directory containing the Video test parquet and `sid2pid.json`.

```bash
VLLM_GR_TEST_MODEL="$ONEREC_MODEL" \
  VLLM_GR_BENCHMARK_DATASET=/path/to/benchmark_data \
  python -m pytest --run-slow -m 'l4 and mlu_test' tests/e2e/test_onerec_video_benchmark.py
```

The gate evaluates 100 prompts with BF16 native Decode at `W=K=128`, both
offline and over `/v1/completions`. It reports pass@1, pass@32, Recall@32 and
elapsed time. Without an explicit dataset directory, it checks the local
Hugging Face cache for the required files.

## Constraint operator

The operator accepts `constraint_table_v1` and `constraint_table_v2`. Select
one Trie per prompt with `trie_ids=[index]` in `GRLLM.beam_search()` or
`"vllm_xargs": {"trie_ids": [index]}` in an HTTP completion. If omitted, the
request uses Trie 0. The engine validates the index against the loaded table.
It keeps the uploaded table, prefix lookup, legal Top-K and FP32 scoring on
the device. The full model vocabulary participates in normalization. Stable
sorting preserves canonical token order on ties, and an explicit validity
mask represents available catalog entries independently of the score.

Use three effective generation steps with a Catalog. The deployment admits
maximum Beam widths from 1 through 1024. Requests can set
`dynamic_beam_widths` and `per_parent_beam_widths` to vary the retained width
and candidate width by stage, within the configured capacities. Set
`gr.constraint_table.max_top_k` to cover the request's effective candidate
width. Set `max-logprobs` to at least the configured candidate width,
including when it exceeds the default of 128. An underfilled catalog can
return fewer valid results. Set
`gr.constraint_mode: none` to search the full vocabulary. For a fixed Beam
width, `gr.max_decode_steps` sets the capacity for unconstrained generation,
including requests longer than three steps. Dynamic retained and per-parent
width schedules support up to three steps. Configure
the native batch token budget for the physical Decode rows and available KV
memory. Validate correctness and memory for each model and width before
deployment.

Native scoring supports BF16 and FP16 with ModelRunner V2 eager execution and
a matching KV dtype or `kv-cache-dtype: auto`. FP16, widths outside 1/4/32/128,
and deployments configured for more than three generation steps use native
full-sequence replay. Replay reuses one scratch KV cache and scores each
request in caller order. These profiles use the full logits head. Set both
width lists when changing the packaged width or switching to a one-entry
fixed-width schedule. For example, a fixed-width, catalog-free FP16
deployment can use:

```yaml
dtype: float16
kv-cache-dtype: auto
enforce-eager: true
attention-config:
  backend: CUSTOM
gr:
  constraint_mode: none
  beam_width: [8]
  candidate_width: [8]
  max_decode_steps: 7
  head_slice: 0
  beam_graph_enabled: false
  prefill_graph_enabled: false
```

Set `VLLM_USE_V2_MODEL_RUNNER=1` before starting vLLM with this configuration.

## Atomic Beam batches

Set `gr.beam_batch_sizes: [1, 2, 4]` and add entries up to `8` for larger
batches. BF16 Qwen3 deployments at W4, W32 or W128 with up to three
generation steps select paged Decode automatically for configured
multi-prompt batches. W1 multi-prompt batches use native replay. The native
Prefill runs for the full batch and records cache progress. Eligible OneRec requests use
[incremental parent KV Decode](#incremental-parent-kv-decode).
For the existing paged scorer, root scores use single-request cold geometry.
Each Decode stage seeds one native prefix per prompt and packs compatible
suffixes across prompts in bounded groups. Short batches can mix lengths in
one forward. Longer groups use each prompt-plus-suffix extent to retain
native BF16 geometry, and the runner uses independent native scoring above
the qualified packed limit.

Set `max-num-seqs` to at least the largest configured batch size.
The `max-num-batched-tokens` budget must cover
both the sum of the batched prompt tokens and the largest `B * W` Decode stage.

Pass a configured number of prompts to `GRLLM.beam_search()`, or send one
`/v1/completions` call with a prompt array of that length. The prompts can
have different token lengths and select different Tries from the same table.
The response preserves prompt order and each prompt's Beam ranking. If a
member fails, the caller receives one batch failure identifying that member.
Dedicated HTTP calls continue to use their own Beam sessions.
Ordinary vLLM requests can share the engine. The scheduler drains an
ordinary running group before admitting a GR session, then returns to the
ordinary queue after the GR session retires.

For a Catalog update on a single-worker engine, pause and drain the service,
reload the compatible table with its new version, and resume. A failed
load keeps the previously active table.

## Tensor parallel and INT4 AWQ

Use a single-request eager Qwen3 profile with `gr.beam_batch_sizes: [1]`
for BF16 tensor parallelism at TP=2 or for a single-card INT4 AWQ checkpoint.
Use the vendor `awq_mlu` quantization backend and BF16 activations for AWQ.
The validated profiles use W4. The same engine requires TP=1 for Catalog
reload, and the TP=2 profile uses BF16 weights.

## Wide eager Beam scoring

By default, widths 32 and 128 score each active continuation with the native
BF16 single-request cold Prefill kernels and a reusable KV workspace. A hit in
the engine's prefix cache still follows the native request lifecycle. The
score for that hit is recomputed in the same cold geometry as a miss. The
stable score and ordering therefore follow the ordinary cold vLLM reference
for the model. Catalog scoring still normalizes over the entire vocabulary
and accumulates in FP32.

The default recomputes the prompt per active continuation. Opt in to paged
Decode to share the prefix across suffixes in each eager Decode stage.

Set `gr.mlu_streaming_head: true` to bound the logits workspace for W32 or
W128 Catalog Beam Decode on unquantized Qwen3 at TP=1. Eligible Decode waves
compact the legal candidates before merging the wave results. Small waves
use one vocabulary projection. Larger waves split the vocabulary to bound
temporary storage and accumulate full-vocabulary normalization in FP32.
Eligible incremental parent KV Decode scores the existing physical hidden
rows in vocabulary tiles and keeps compact candidates for Beam selection.
This path requires temperatures of 0 or 1. Unsupported input shapes,
processors, or temperatures use the native projection. Prefill uses the
native head. The option defaults to `false`.

## gRPC serving

Install the existing `grpc` extra in the prepared MLU environment. The extra
requires Protobuf `>=7.35.1,<8` and upgrades the older version in the vendor
image.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip install -e ".[grpc]" --no-build-isolation
```

Use the configured BF16 eager Beam profile with the same model and table
used for HTTP. With the CLI dispatch patch installed, start the gRPC server
on loopback.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve "$QWEN3_MODEL" --gr --grpc --host 127.0.0.1 --port 50051 \
  --config "$MLU_W4_CONFIG"
```

The MLU580 smoke tested Qwen3-0.6B with `B=1`, `W=K=4` and three generated
tokens using both single- and multi-Trie tables. Send one tokenized prompt
per `GenerateBatch` call for this profile. The optional `trie_id` selects
a Trie from the loaded table and defaults to 0. See the
[gRPC request format](../../serving/grpc.md#protocol-and-input-handling).

The OneRec V2 gRPC path also accepts atomic `GenerateBatch` calls for the
configured batch sizes. OneRec-1.7B was checked at W4, W32 and W128 with
two and four prompts per call. The reply contains standard Beam columns.

## Paged Beam Decode

The MLU platform selects shared paged KV for BF16 Qwen3 Beam Decode
with a maximum width of 4, 32, or 128 and up to three configured steps when
`gr.beam_batch_sizes` includes a size greater than one. For a B1-only
deployment in this profile, set `gr.mlu_paged_decode: true` to select the
paged scorer. The setting defaults to `false` for B1-only deployments.
Use `VLLM_USE_V2_MODEL_RUNNER=1` and native `enforce-eager: true`.

W4 reads the prompt and retained private suffix in one attention call.
For W32 and W128, each stage builds the cold reference prefix once, with
the prompt length plus the current suffix length as the dense forward shape.
Groups of suffixes share its full pages. The partial prompt page and suffix
use private pages. Each group uses the same dense forward shape as the cold
reference, and paged causal attention visits only its real suffix queries.
Wide paged Decode recomputes both private suffix tokens at the
second stage. On prefix-cache hits, root scores still use a cold replay.
Stages with one live continuation also use the single-request replay.
Stages with at most 64 tokens of prompt plus suffix use paged attention.
Above 64 tokens, the runner keeps one packed prefix per layer
and materializes each batch's contiguous K/V inputs into reusable staging
for the native packed attention kernel. With 16 query heads, 8 KV heads,
and a head size of 128, stages from 161 through 511 tokens limit each
Attention call to eight continuations. The staging buffer retains the
2,048-token capacity for shorter profiles and grows to hold those eight
continuations where needed. From 192 tokens onward, these
calls use the native Prefill query length with zeros in the prompt query
rows and real queries in the suffix rows. The runner only uses the suffix
outputs. This preserves the BF16 scores and ranks from native Prefill on
the qualified MLU580 runtime. At 512 tokens and above, this scorer uses the
native single-request geometry. Models with other head layouts use native
replay above 160 tokens. The incremental profile below can carry Prefill
and parent KV into both Decode stages without replaying prompt rows.

The Worker sizes the workspace from `max-model-len` and reserves it before
automatic native KV sizing. An explicit `kv-cache-memory-bytes` still sets the
native KV allocation. Allow device memory for the paged workspace in addition
to that allocation. For OneRec, the W4 workspace uses about 56 MiB at
`max-model-len=256`. Wide profiles also reserve the native cold replay
workspace, private suffix pages for one short group, and a packed prefix
and staging buffer for longer sequences. A maximum length of 192 tokens
or more also reserves one shared query and output tile for long Attention.

### Incremental parent KV Decode

The MLU580 worker selects incremental parent KV Decode automatically for
the profile below.

- Unquantized OneRec-1.7B, ModelRunner V2 Eager, TP1 and PP1, with BF16 weights
  and KV storage.
- Three Catalog Beam stages. W4, W32, and W128 use a fixed Beam and candidate
  width and require paged single-query Attention. W64, W256, and W512 use
  grouped prompt Attention and can use different logical Beam and candidate
  widths by stage. A W512 deployment can use `beam_width: [256, 512, 512]`
  and `candidate_width: [256, 256, 256]` with a Catalog that has enough
  branches. This keeps the per-parent candidate width within the CUDA
  Catalog limit of 256.
- Prompts in one batch can have different lengths. The longest prompt,
  including the SID start token, must fit with two Decode tokens in
  `max-model-len`.
- Batches of one, four, or eight requests. Configure the supported request
  counts with `gr.beam_batch_sizes`.
- Chunked Prefill and LoRA are disabled. For W64, W256, and W512, set
  `gr.beam_graph_enabled: false` and `gr.prefill_graph_enabled: false`, and
  keep `gr.mlu_paged_decode` at its default. Other widths can use GR Graph
  within the limits below. Prefix Cache requires grouped prompt Attention
  and its native FlashAttention operator.
- The optional tiled LM head is supported on eligible W32/W128 deployments.
  The worker preserves the incremental Decode route when it uses the native
  projection for an unsupported head, input shape, or temperature.

The scorer selected by the existing Beam configuration handles requests
outside this profile and requests that exceed the incremental workspace
budget.

Each Decode stage runs the model only for the new token in each Beam.
Grouped Attention reads native prompt pages, including pages reused by
Prefix Cache, and gives each Beam private suffix storage. With Prefix Cache
enabled, the worker takes the native final Prefill row in request order and
refreshes the read-only page IDs from each Decode lease. Other supported
incremental layouts copy Prefill pages into a workspace and share complete
pages among the Beams of one request. The second stage inherits the selected
parent's KV. Complete rankings and cumulative log probabilities can differ
from native BF16 full-sequence replay.

The additional workspace depends on the deployed width, batch capacity, and
maximum prompt length. For example, W128 with B8 and `max-model-len=1026`
reserves about 4.47 GiB, including room for requests whose suffixes cross a
page boundary. The grouped-only W64, W256, and W512 worker reserves private
suffix and parent-gather buffers and reads the prompt directly from native KV.
Automatic native KV sizing reserves this memory. With explicit
`kv-cache-memory-bytes`, allow this workspace in addition to the native KV
allocation and the existing Beam workspaces.

### Stock Qwen3-0.6B incremental Decode

Stock Qwen3-0.6B automatically uses parent KV Decode for BF16 ModelRunner
V2 Eager on MLU580, TP1 and PP1, three Catalog stages, and request batch
sizes of 1, 4, or 8. W128 uses fixed Beam and candidate widths of 128.
W64, W256, and W512 use the grouped layout with configured stage-specific
Beam and candidate widths. For W512, the Catalog can retain 256, 512, and
512 beams with candidate width 256 at every stage. Use KV with 16-token
pages, the native grouped prompt Attention operator, and
unquantized weights. Disable Prefix Cache, Chunked Prefill, GR Graph,
tiled LM-head scoring, split Prompt Attention, and LoRA.

Prefill projects the final native query row for each request in caller order.
The LM head projects the full vocabulary. Each stage scores legal tokens
over the same contiguous Catalog normalization window as the CUDA backend.
This window spans the lowest through highest token ID in the loaded artifact.
The batched Prefill and grouped incremental Attention can change BF16 log
probabilities and ranking relative to native full-sequence replay. The worker
uses native Decode if a batch is ineligible for incremental Decode or its
workspace is unavailable. A deployment eligible for the Catalog window
keeps that same score domain on both Decode paths.

## Narrow Eager Catalog Beam

With Prefix Cache disabled, the incremental W4 profile reuses the final
native Prefill output. At B4 or B8, W4 uses grouped Attention when every
Prompt has at least 64 tokens.

Set `gr.mlu_grouped_w32_decode: true` to reuse native Prefill output at W32
and use grouped Attention at B4 or B8. The setting requires the incremental
Eager profile with Prefix Cache disabled. Grouped Attention requires the
vendor TMO Flash Attention operator. This profile can change Beam ordering
and cumulative log probabilities compared with the default W32 profile.
Validate ranking on the target workload before enabling it.

## Split long Prompt Attention

Set `gr.mlu_split_long_prefix: true` to use two page-aligned segments in one
TMO Attention call for eligible incremental BF16 Eager Decode. All Prompt
lengths must be between 2048 and 8192 tokens, with at most 256 Beam rows in the
batch. The profile requires 16-token pages, 128-dimensional heads, MLU Triton,
and Prefix Cache and GR graphs disabled. The extra workspace holds two Query
and partial Attention states. Both segments read the same native KV allocation
and their results are combined using FP32 log-sum-exp. Other shapes use the
normal Attention route. Measure latency and ranking on the target workload
before enabling the option.

## GR Graph execution

The MLU graph profiles use the native eager ModelRunner V2 with a GR-owned
model-forward graph. Set `gr.beam_graph_enabled: true` to opt in to Decode
graphs, and set `gr.prefill_graph_enabled: true` to add Prefill graphs. Use
BF16 and a Qwen3 architecture. With paged Decode, W32 and W128 support
`max-model-len` up to 1024. W4 supports up to 256 with paged Decode or
the single-request private-KV path.
Tuned graph profiles use BF16 and at most three generation steps.
Set both graph flags to `false` for native replay outside these profiles.
Graph capture excludes LM-head projection, candidate selection and private KV
reorder.

When incremental parent KV Decode is eligible, the graph keys each Decode
stage by its attention geometry and bound KV storage. Each replay stages
that dispatch's token IDs, positions, page tables, lengths, and active mask
before launch. Prompt-page preparation and private KV reordering into child
slots run before replay. Take a worker status snapshot with
`engine.collective_rpc("gr_graph_status")` before and after repeated
requests. Verify that both depths increase in each worker's
`parent_kv.replays_by_depth` counters.

The single-request W4 path caches both suffix steps for up to four exact
prompt lengths. The packed path caches scorer shapes and reuses fixed device
buffers for replay. Wide Decode can also replay eligible native scoring
for long requests that exceed the packed KV range. Prefill caches compatible
variants of cold and cached query metadata. A new layout can use eager
execution while the runner qualifies it for capture and may continue to use
eager when its metadata is unsuitable. For performance comparisons, use
identical prompts and keep graph capture warmup out of the timed samples.

Run the standalone checks from the GR checkout in an MLU Python environment
with Torch, torch_mlu, NumPy and the GR Python dependencies available.

```bash
python -m pytest -m mlu_test tests/constraints/test_mlu_backend.py
```

The test covers all three table stages, int64 lookup, invalid prefixes,
sparse results, score ties and non-finite logits. Record the actual runtime
versions with each result. Follow the RFC's native startup, Attention/KV,
dispatch and retirement gates before exposing `GRLLM.beam_search()` or HTTP
on MLU.
