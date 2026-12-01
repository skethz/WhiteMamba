# WhiteMamba: Context-Length-Independent Private Decoding with Selective State-Space Models under Fully Homomorphic Encryption

Research implementation of **WhiteMamba**, with pretrained Mamba-2 conversion, plaintext circuit evaluation, packed CKKS validation, and multi-GPU FHE profiling. WhiteMamba keeps a fixed-size encrypted selective state and convolution history, so server-side work and persistent state per continuation do not grow with context length.

[![Pretrained Models](https://img.shields.io/badge/Pretrained_Models-Mamba--2-215CAF)](#pretrained-models)
[![Results](https://img.shields.io/badge/Results-Benchmarks-215CAF)](#results)
[![License](https://img.shields.io/badge/License-Apache_2.0-215CAF)](LICENSE)

> **Overview:** WhiteMamba realizes pretrained Mamba-2 language models under CKKS fully homomorphic encryption. It converts public weights without retraining, using calibrated degree-32 Chebyshev approximations, contractive selective decay, and per-site inverse-square-root circuits. The GPU implementation combines compact ciphertext packing, shared rotation hoisting, transform fusion, and multi-GPU sharding. The evaluation covers pretrained-model quality at **130M–2.7B**, short real-ciphertext correctness checks, and a dimensionally matched **56-layer, dummy-weight 8B systems workload**. These evaluations distinguish model quality, ciphertext agreement, and execution cost.

## 📑 Contents

1. [Installation](#installation)
2. [Pretrained Models](#pretrained-models)
3. [Inference](#inference)
4. [Conversion and Evaluation](#conversion-and-evaluation)
5. [Results](#results)
6. [Efficiency Profiling](#efficiency-profiling)
7. [Model Overview](#model-overview)
8. [Citation](#citation)

## <a name="installation"></a> ⚙️ Installation

The Python implementation uses Linux, an NVIDIA GPU, a CUDA toolkit, and CUDA-enabled PyTorch. Install a compatible PyTorch build using the [official instructions](https://pytorch.org/get-started/locally/) before installing this repository. The separate C++ GPU backend uses FIDESlib and OpenFHE.

```bash
git clone https://github.com/skethz/WhiteMamba.git
cd WhiteMamba
conda create -n whitemamba python=3.11 -y
conda activate whitemamba

# Install CUDA-enabled PyTorch for your system first.
python -m pip install packaging ninja wheel setuptools
python -m pip install --no-build-isolation -e ".[causal-conv1d,dev]"
```

The Python package and import name remain `mamba_ssm`. Installing this checkout provides the WhiteMamba additions. `--no-build-isolation` lets the CUDA extension build use the PyTorch already installed in the environment.

For quality-evaluation tools:

```bash
python -m pip install lm-eval==0.4.2 datasets sentencepiece
```

Real Python CKKS execution also requires compatible [OpenFHE Python bindings](https://github.com/openfheorg/openfhe-python). Multi-GPU B200 execution requires the matching FIDESlib/OpenFHE build, NCCL, and calibrated input artifacts. See the [reproduction guide](docs/reproduction.md#gpu-backend) for the source layout and build requirements.

## <a name="pretrained-models"></a> 🧩 Pretrained Models

WhiteMamba uses the public [Mamba-2 checkpoints](https://huggingface.co/state-spaces) without retraining for the degree-32 results.

| Scale | Upstream checkpoint | Role |
| --- | --- | --- |
| 130M | [state-spaces/mamba2-130m](https://huggingface.co/state-spaces/mamba2-130m) | Quality evaluation and 24-layer ciphertext verification |
| 370M | [state-spaces/mamba2-370m](https://huggingface.co/state-spaces/mamba2-370m) | Quality evaluation |
| 780M | [state-spaces/mamba2-780m](https://huggingface.co/state-spaces/mamba2-780m) | Quality evaluation |
| 1.3B | [state-spaces/mamba2-1.3b](https://huggingface.co/state-spaces/mamba2-1.3b) | Quality evaluation |
| 2.7B | [state-spaces/mamba2-2.7b](https://huggingface.co/state-spaces/mamba2-2.7b) | Quality evaluation |

The 8B configuration is a **dummy-weight systems workload**, not a released pretrained checkpoint. Checkpoint loaders download the selected upstream model. Large-scale GPU reruns additionally require matching weight binaries, calibration inputs, compiled FHE libraries, and profiler artifacts that are not bundled in the Git checkout. The [artifact guide](docs/reproduction.md#artifacts) identifies these dependencies.

## <a name="inference"></a> 🔧 Inference

### Python interface example

Convert a pretrained checkpoint into the Python FHEMamba interface and inspect its import report:

```bash
python -m tools.fhe_convert_pretrained \
  state-spaces/mamba2-130m checkpoints/fhe_mamba2_130m \
  --layer Mamba2 --fhe-mode 1
```

Inspect the packed execution cost before running a large configuration:

```bash
python -m tools.fhe_run_packed_logits checkpoints/fhe_mamba2_130m \
  --input-ids 1,2 --max-output-features 8 --allow-large-model --cost-only
```

This importer copies compatible tensors and records the conversion in `fhe_pretrained_import_report.json`. The generic Python interface is separate from the calibrated degree-32 C++ benchmark configuration described below.

### Small packed CKKS example

The included WeightlessMamba example exercises packed inference without downloading a language-model checkpoint:

```bash
python -m tools.fhe_weightless_demo \
  --input-ids 1 --d-model 1 --d-state 1 --d-conv 1 --vocab-size 4 \
  --simulate --report-json outputs/packed_demo.json
```

`--simulate` selects plaintext simulation of the packed operations. With OpenFHE Python bindings installed, omit that flag to execute real CKKS. This small example validates the interface rather than reproducing pretrained-model quality or the B200 timings.

## <a name="conversion-and-evaluation"></a> 🔬 Conversion and Evaluation

WhiteMamba conversion preserves pretrained weights. It calibrates polynomial coefficients and normalization sites instead of training a new model.

| Component | Configuration |
| --- | --- |
| SiLU / softplus / exponential | Degree-32 Chebyshev-node interpolation |
| Selective decay | Calibrated contractive range |
| RMSNorm | Per-site inverse-square-root seeds and guarded Newton refinement |
| Task suite | LAMBADA, HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, OpenBookQA |
| Tokenizer | GPT-NeoX-20B |
| Long-window evaluation | 1,500 Pile validation chunks of length 2,048 |

The [evaluation guide](docs/evaluation.md) contains per-task scores and calibration settings. The [reproduction guide](docs/reproduction.md#quality-evaluation) describes the evaluation scripts and required input artifacts.

## <a name="results"></a> 📊 Results

Results are organized by model quality, ciphertext verification, and execution cost.

### Pretrained-model quality

These are **plaintext circuit evaluations** of the degree-32 configuration. Lower perplexity is better. Accuracy differences are percentage points relative to the published Mamba-2 checkpoint.

| Scale | Seven-task average | Accuracy change | LAMBADA PPL | Pile-2048 PPL | Pile PPL change vs. exact nonlinearities |
| --- | ---: | ---: | ---: | ---: | ---: |
| 130M | 42.1% | −0.5 | 19.12 | 10.48 | +0.01% |
| 370M | 48.6% | −0.4 | 8.09 | 8.23 | +0.05% |
| 780M | 53.3% | −0.2 | 5.85 | 7.26 | +0.03% |
| 1.3B | 56.3% | −0.1 | 4.94 | 6.66 | +0.01% |
| 2.7B | 60.0% | −0.2 | 4.03 | 6.07 | +0.03% |

### Real-ciphertext verification

| Workload | Depth | GPUs | Checked tokens | Decrypted top-1 agreement |
| --- | ---: | ---: | --- | ---: |
| 130M, pretrained weights | 24 | 1 B200 | Four sequential tokens | 4/4 |
| Dummy 8B shape | 2 | 1 / 2 / 4 B200 | Two prefill + one continuation, per run | 3/3 |
| Dummy 8B shape | 2 | 4 B200 | 32 prefill + one continuation | 33/33 |
| Dummy 8B shape | 2 | 4 B200 | 128 prefill + one continuation | 129/129 |

For these checks, the final hidden vector is decrypted and passed through the public final normalization and vocabulary head. The dummy-weight rows validate ciphertext execution and state persistence, not 8B language-model quality.

### Stateful decode scaling

Two- and 56-layer GPU times were measured independently for the dummy-weight 8B workload.

| Metric | 1 B200 | 2 B200 | 4 B200 |
| --- | ---: | ---: | ---: |
| Two-layer GPU time (s/token) | 2.5445 | 1.7150 | 1.3023 |
| 56-layer GPU time (s/token) | 71.246 | 48.019 | 36.465 |
| 56-layer wall time (s/token) | 2692.8 | 427.6 | 429.7 |
| Peak GPU memory (GiB) | 167.2 | 105.9 | 69.1 |

GPU time uses the maximum device time after merging overlapping kernel, memset, and device/peer-copy intervals. It excludes host-to-device transfers and CPU work. Wall time includes host plaintext construction and transfers. Final normalization, the vocabulary head, decryption, and token selection are outside the device timing.

### Context-length scaling

This sweep measures **one continuation after encrypted prefill**, not prefill latency. Both GPU-time columns are reported as direct measurements.

| Encrypted prefill length | Two-layer decode GPU time (s/token) | 56-layer decode GPU time (s/token) | Change from T = 2 |
| --- | ---: | ---: | ---: |
| 2 | 1.295840 | 36.284 | Baseline |
| 32 | 1.308046 | 36.625 | +0.9419% |
| 128 | 1.306022 | 36.569 | +0.7857% |

The four-B200 sweep increases prefill context by 64× while decode GPU time changes by less than 1%. Context-independent cost refers to server-side work and persistent encrypted state per continuation at fixed model dimensions. Prefill still processes the input sequence.

## <a name="efficiency-profiling"></a> ⏱️ Efficiency Profiling

The GPU path uses FIDESlib with OpenFHE-compatible CKKS construction and NVIDIA Nsight Systems for profiling. The systems experiments use one, two, or four 192-GB B200 GPUs with peer access and over 1.1 TiB of host memory.

| Resource | Purpose |
| --- | --- |
| [C++ model source](backend/whitemamba/) | N-layer encrypted execution and component checks |
| [FIDESlib integration](backend/fideslib/) | GPU runtime source overrides |
| [Timing parsers](tools/fhe_gpu/) | Per-device interval accounting and operator attribution |
| [Profiling guide](docs/reproduction.md#profiling) | Capture scope, timing definitions, and interpretation |

The launchers retain the original machines' paths and runtime settings. Use the [profiling guide](docs/reproduction.md#profiling) to identify the matching binary, weights, calibration, and capture scope before adapting a run. Historical postprocessors can print depth-scaled estimates alongside captured timings, so their output labels must be retained when interpreting a trace.

The experimental CKKS configuration uses ring dimension **N = 2¹⁶**, 16,384 active slots, depth 40, 59-bit scaling moduli, and a 60-bit first modulus. It reports functional FHE execution with the automatic parameter-security check disabled, rather than a certified bit-security level.

## <a name="model-overview"></a> Model Overview

<p align="center">
  <img src="assets/whitemamba_overall.png" width="1000" alt="WhiteMamba private decoding with client encryption and decryption, encrypted selective-state processing, and fixed-size recurrent memory">
</p>

The client holds the secret key. The service model uses public weights and encrypts input embeddings, intermediate activations, the selective state, and the returned representation. Each block performs input normalization and projection, causal convolution, selective-state update and readout, gating, gated normalization, output projection, and a residual addition.

| Path | Contents |
| --- | --- |
| [`mamba_ssm/fhe/`](mamba_ssm/fhe/) | FHE configuration, polynomial operations, plaintext references, and packed CKKS interfaces |
| [`tools/`](tools/) | Checkpoint conversion, validation, and evaluation utilities |
| [`tools/fhe_gpu/`](tools/fhe_gpu/) | C++ GPU examples and systems profiling tools |
| [`tests/fhe/`](tests/fhe/) | Python FHE implementation tests |
| [`docs/evaluation.md`](docs/evaluation.md) | Final evaluation tables and settings |
| [`backend/`](backend/) | Encrypted model and GPU runtime sources |

## <a name="citation"></a> Citation

If you use this code, please cite the repository:

```bibtex
@misc{whitemamba2026,
  title={WhiteMamba: Context-Length-Independent Private Decoding with Selective State-Space Models under Fully Homomorphic Encryption},
  author={Hong, Seungki},
  year={2026},
  howpublished={Research code},
  url={https://github.com/skethz/WhiteMamba}
}
```
