# Degree-32 evaluation

These results evaluate the calibrated plaintext circuit with the original pretrained Mamba-2 weights. They use degree-32 Chebyshev-node interpolation and per-site inverse-square-root normalization. Ciphertext agreement and GPU timing are reported separately in the [README](../README.md#results).

## Task accuracy

Scores are percentages on the full test sets with the GPT-NeoX-20B tokenizer. The seven-task average uses LAMBADA accuracy, HellaSwag normalized accuracy, PIQA accuracy, ARC-Easy accuracy, ARC-Challenge normalized accuracy, WinoGrande accuracy, and OpenBookQA normalized accuracy.

| Scale | LAMBADA | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | WinoGrande | OpenBookQA | Average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 130M | 42.0 | 35.3 | 64.9 | 47.1 | 23.5 | 51.3 | 30.6 | 42.1 |
| 370M | 56.0 | 46.1 | 70.1 | 54.3 | 26.4 | 55.7 | 31.8 | 48.6 |
| 780M | 61.9 | 54.5 | 71.5 | 60.3 | 29.0 | 59.2 | 36.4 | 53.3 |
| 1.3B | 66.1 | 59.7 | 73.3 | 64.2 | 33.2 | 60.9 | 37.0 | 56.3 |
| 2.7B | 70.3 | 66.4 | 75.8 | 69.5 | 36.2 | 63.6 | 38.4 | 60.0 |

## Perplexity

The Pile protocol uses 1,500 non-overlapping validation chunks of 2,048 tokens. The Pile relative change and top-1 agreement compare the degree-32 circuit with its exact-nonlinearity reference. These are plaintext comparisons.

| Scale | LAMBADA PPL | Pile-2048 PPL | Pile PPL change | Pile top-1 agreement |
| --- | ---: | ---: | ---: | ---: |
| 130M | 19.12 | 10.48 | +0.01% | 99.93% |
| 370M | 8.09 | 8.23 | +0.05% | 99.75% |
| 780M | 5.85 | 7.26 | +0.03% | 99.82% |
| 1.3B | 4.94 | 6.66 | +0.01% | 99.54% |
| 2.7B | 4.03 | 6.07 | +0.03% | 99.28% |

## Evaluation settings

- `WM_FHEFIT=1` selects the Chebyshev-node nonlinearity fit.
- Pile evaluation uses `WM_S111FIX=1`, `WM_FRAGILE=ALL`, and `WM_S111K=5` with the corresponding per-site fits.
- `WM_MODEL` selects one of `state-spaces/mamba2-130m`, `mamba2-370m`, `mamba2-780m`, `mamba2-1.3b`, or `mamba2-2.7b` under the same `state-spaces/` organization.
- The complete-suite setting is `--limit 100000` for the supplied suite driver.

Source drivers are in [`tools/evaluation/`](../tools/evaluation/). The [reproduction guide](reproduction.md#quality-evaluation) lists the required calibration helpers and inputs that must be supplied separately.
