# Reproducing WhiteMamba

This guide describes the source, inputs, and measurement definitions used by the results in the [README](../README.md).

## Choose an entry point

| Goal | Starting point |
| --- | --- |
| Import public Mamba-2 weights | [`tools/fhe_convert_pretrained.py`](../tools/fhe_convert_pretrained.py) |
| Explore packed inference | [`tools/fhe_weightless_demo.py`](../tools/fhe_weightless_demo.py) |
| Evaluate calibrated model quality | [Evaluation settings](evaluation.md) and [`tools/evaluation/`](../tools/evaluation/) |
| Build the encrypted model | [`backend/whitemamba/`](../backend/whitemamba/) |
| Analyze GPU timing | [`tools/fhe_gpu/`](../tools/fhe_gpu/) |

## Artifacts

Public Mamba-2 checkpoints are downloaded from [state-spaces on Hugging Face](https://huggingface.co/state-spaces). Large GPU runs additionally require a matched public weight binary, per-site normalization fits, and compatible FIDESlib/OpenFHE libraries. These binary inputs, built libraries, and raw profiler captures are not bundled in the Git checkout.

| Component | Location or requirement |
| --- | --- |
| Python reference and packed operators | [`mamba_ssm/fhe/`](../mamba_ssm/fhe/) |
| N-layer C++ circuit | [`backend/whitemamba/src/whitemamba_nlayer.cpp`](../backend/whitemamba/src/whitemamba_nlayer.cpp) |
| FIDESlib integration sources | [`backend/fideslib/`](../backend/fideslib/) |
| Public weight binary and normalization fits | Supply inputs calibrated for the selected model and circuit |
| GPU dependencies | Linux, CUDA, NCCL, OpenFHE, and a compatible FIDESlib installation |

The FIDESlib directory contains integration source files and requires the complete compatible library source tree. See the [backend guide](../backend/README.md).

## Python examples

Run commands from the repository root after following the README installation instructions.

```bash
python -m tools.fhe_convert_pretrained \
  state-spaces/mamba2-130m checkpoints/fhe_mamba2_130m \
  --layer Mamba2 --fhe-mode 1
```

The generated `fhe_pretrained_import_report.json` records loaded tensors and shape mismatches. This generic Python importer does not install the calibrated C++ normalization fits.

Inspect a packed configuration before executing it:

```bash
python -m tools.fhe_run_packed_logits checkpoints/fhe_mamba2_130m \
  --input-ids 1,2 --max-output-features 8 --allow-large-model \
  --cost-only --report-json outputs/packed_cost.json
```

Run a small packed example:

```bash
python -m tools.fhe_weightless_demo \
  --input-ids 1 --d-model 1 --d-state 1 --d-conv 1 --vocab-size 4 \
  --simulate --report-json outputs/packed_demo.json
```

With compatible OpenFHE Python bindings installed, omit `--simulate` to use CKKS. The small example checks the interface. It does not reproduce pretrained-model quality or B200 latency.

## Quality evaluation

The reported degree-32 evaluation preserves pretrained weights and uses Chebyshev-node interpolation with per-site RMSNorm settings. [Evaluation settings and scores](evaluation.md) describe the task suite and Pile protocol.

The drivers in [`tools/evaluation/`](../tools/evaluation/) use calibration helpers including `persite_rsqrt_C`, `wm_persite_eval`, and `_piqa_fix`. Those helpers and the matching fit files must be supplied separately. The LAMBADA driver used for the reported results is also not bundled. Changing the degree of a generic demo does not reconstruct the calibrated circuit.

Some shared Python evaluation helpers also expose training functions. The reported degree-32 results use the original pretrained weights without training.

## GPU backend

The encrypted C++ implementation is in [`backend/whitemamba/`](../backend/whitemamba/). The [backend guide](../backend/README.md) describes the build dependencies and CMake command. The systems configuration uses B200 GPUs, peer access, and sufficient host memory for the public material.

The component programs under [`tools/fhe_gpu/`](../tools/fhe_gpu/) check SSM, block, layer, and stack operations. Their small configurations are separate from the calibrated n-layer workload.

## Profiling

Record the source and binary hashes, weight and fit hashes, CKKS parameters, GPU count, executed depth, input length, and measured continuation count with each run.

1. Separate setup, encrypted prefill, and continuation. The README context-length table measures continuation after prefill.
2. Report GPU activity time separately from wall time. Host construction, transfers, synchronization, and profiler overhead affect wall time.
3. Merge overlapping intervals per GPU and report the maximum across devices for a distributed run.
4. Capture CUDA-graph nodes and avoid counting both graph containers and their nodes as additional work.
5. Record the executed layer count. Any depth multiplier produces an estimate and must be labelled separately from a direct measurement.
6. Preserve token outcomes and reference definitions separately from timing counters.

The available parsers are [`nsys_decode_gpu_time.py`](../tools/fhe_gpu/nsys_decode_gpu_time.py), [`nsys_decode_module_time.py`](../tools/fhe_gpu/nsys_decode_module_time.py), and [`nsys_decode_module_time_graph.py`](../tools/fhe_gpu/nsys_decode_module_time_graph.py). Check their command-line options and graph-handling scope against the capture. Set the depth multiplier explicitly when analyzing a directly executed workload.

## Parameters and timing boundary

The reported experimental parameter point uses ring dimension `N = 2^16`, 16,384 active slots, depth 40, 59-bit scaling moduli, a 60-bit first modulus, bootstrap level budget `{3,3}`, and two hybrid key-switch digits. Automatic security validation is disabled for this parameter point. The performance tables do not establish a bit-security level for a different parameter setting.

The client embeds and encrypts inputs, decrypts the returned hidden vector, and applies the public final normalization and vocabulary head. GPU timing excludes that final processing, token selection, and network latency. Public model weights are not confidential in this service model.
