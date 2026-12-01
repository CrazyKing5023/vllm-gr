# Experimental vLLM-GR MLU provider (RFC #603)

This subproject builds the independent `vllm-gr-mlu` distribution. It provides
an API-v2 provider and an experimental single-device GR Beam V1 path for
OneRec (Qwen3). This path pins the Cambricon runtime to
`vllm==0.29.0+mlu0.17.0.pt213` with `vllm-mlu==0.17.0+vllm0.29.0.pt213`.
The built-in CUDA and Ascend runtime pins are unchanged.

## Build and test the components

From the repository root, with the core's build dependencies installed:

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m build --wheel --outdir /tmp/gr-mlu-wheels .
python -m build --wheel --outdir /tmp/gr-mlu-wheels plugins/mlu
```

Install the resulting core and plugin wheels together in the selected vendor
base image. The plugin has no runtime dependencies in its wheel metadata, so
installing it cannot resolve an ordinary CUDA `vllm-gr` wheel. Install the MLU
target of core explicitly; changing `VLLM_GR_TARGET_DEVICE` when installing an
already built wheel does not change its dependencies. The base image owns
vLLM, Torch, `torch_mlu`, the driver and the SDK.

The provider is discoverable as `vllm_gr.platform_backends:mlu` without
importing Torch, vLLM or device libraries.

## Independent regression gates

Run the host gate in a prepared Python environment with Torch, NumPy, the
shared runtime dependencies, `build`, and the core's build and pytest
requirements. Use the exact review commit and a new output directory:

```bash
python plugins/mlu/tools/validate.py host --ref HEAD --output /tmp/gr-mlu-host
```

The gate clones the specified revision to a separate checkout, runs the host
contracts, builds both wheels without fetching dependencies, and checks the
installed packages from outside the source tree. `receipt.json` records the
commit, dependency versions, commands, and SHA-256 of the wheels. JUnit XML
and per-step logs are retained alongside it.

Run the device gate in the vendor image with an MLU device attached:

```bash
python plugins/mlu/tools/validate.py device --ref HEAD --output /tmp/gr-mlu-device
```

This gate verifies `cnmon`, then runs constraint, Beam selection, suffix KV
and FlashAttention parity on the installed wheels. It also checks two pinned
Host staging slots and records the presence of MLU kernels without Host
transfers in a scoped operator trace. Both FP16 and BF16 are checked by default;
pass `--dtype fp16` or `--dtype bf16` for one declared precision. An unavailable
MLU, missing vendor FlashAttention or skipped selected test fails the gate.
Neither gate is end-to-end Beam V1 acceptance.

## Native runtime smoke (P0)

In the pinned vendor image with an MLU attached, use an offline OneRec model
and tokenizer snapshot and a fixed prompt file. Give the probe the actual
installed vLLM and vendor distribution versions:

```bash
python plugins/mlu/tools/probe_native.py \
    --model "$MODEL_SNAPSHOT" --model-revision "$MODEL_REVISION" \
    --tokenizer-revision "$TOKENIZER_REVISION" --prompt-file "$PROMPT_FILE" \
    --runtime-revision "$IMAGE_DIGEST" --base-vllm-commit "$VLLM_COMMIT" \
    --vllm-version "$VLLM_VERSION" --vendor-version "$MLU_PLUGIN_VERSION" \
    --output /tmp/gr-mlu-native
```

The probe checks native `mlu` placement and async scheduling on the V1 Worker,
records Runner method signatures, and requires one eager Prefill followed by
Decode to return three tokens. It enables `mlu,mlu_hijack` by default, not the
GR general plugin. Override `--plugins` if the vendor image uses other names.
Use `--base-vllm-source-archive` to record a source bundle's SHA-256 alongside
or instead of `--base-vllm-commit`. `native.json` and `cnmon.log` are inputs for
P0 review, not a completed P0 report: Native Runner KV layout and SDK/compiler
compatibility still need separate evidence. Standalone stream and operator
traces do not verify the native Executor's receipt lifecycle.

The constraint component accepts contiguous full-vocabulary FP16 or BF16
logits and `constraint_table_v1`, scores in FP32 over the complete vocabulary,
and returns int32 IDs and a distinct validity mask. The profiled fixed-input
operator chain does not copy its intermediates to the Host; the full-model
runtime has not been profiled. The configured limits of 128 rows and 128
candidates per row remain implementation limits, not a deployment guarantee.
Stable sort makes local exact ties deterministic, but cross-backend parity at
the local Top-K cutoff is not required. The legacy Top-K adapter is only a
compatibility component; it does not enable the legacy Beam API.

## End-to-end GR Beam V1

With both GR wheels installed in the matched Cambricon environment, run:

```bash
MLU_VISIBLE_DEVICES=0 python plugins/mlu/tools/gr_beam_v1_smoke.py \
    --model "$MODEL_SNAPSHOT" --output /tmp/gr-mlu-beam-v1
```

The smoke compiles a synthetic single-Trie catalog with the real OneRec
snapshot's tokenizer. It checks `N=1/2/3` through `GRLLM.beam_search` and a
loopback `/v1/completions` server, compares token IDs across both paths, and
checks that the engine accepts new work after immediate cancellation. The
output contains the artifact, the GR serving configuration, server logs, and
`beam-v1.json`. Use `--mode offline --width 128` to check a larger fixed width.
This does not evaluate catalog recall or performance.

Use eager V1 and async scheduling, `tensor_parallel_size=1`, one logical
request, fixed width at most 128, and `ignore_eos=true`. Set
`gr.constraint_mode: table` and `gr.constraint_table.backend: mlu`. Beam Decode
graphs, dynamic widths, multi-Trie tables, quantization, and multiple devices
are outside this scope. For MLU, leave Attention on the native default rather
than `CUSTOM`. The native model owns Prefill and the paged prompt KV; GR
Decode uses a private suffix cache and merges shared-prefix and private-suffix
attention with FP32 log-sum-exp. Full-vocabulary logits, candidates, and
intermediate Beam state stay on MLU until the terminal result. The host
scheduler retains dispatch, completion, and retirement ownership.

The end-to-end baseline was one MLU580-X6 (driver 6.5.42), the MLU500 2.10.0
userspace SDK, Python 3.11, Torch 2.13, `torch_mlu` 1.35.1, `torch_mlu_ops`
1.14.1, vendor FlashAttention 0.20.1 and MLU Triton 2.1.3. Do not replace the
Cambricon frontend with a community vLLM wheel.

The standalone device tests ran on one MLU580-X6 with driver 6.5.42, Python
3.11.15, Torch `2.7.0a0+git8802e90.aml`, `torch_mlu` `1.27.135+torch2.7.1`
and vendor `flash-attn` `2.7.4+mlu0.12.0.pt2.7`. `torch_mlu` warns about the
Torch Git revision and the MLU-OPS version. This is evidence for the scoped
operator tests, not a supported native vLLM runtime matrix.
