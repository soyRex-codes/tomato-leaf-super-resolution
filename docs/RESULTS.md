# Recorded results

These measurements come from the completed November 2026 experiment. CI tests software behavior and publication rules; it does not reproduce these training or test scores.

## Classification

Eight verified categories, 7,982 training / 1,143 validation / 2,286 test photographs. Split groups keep linked physical leaves and exact duplicates together.

| Run | Selected epoch | Train accuracy % | Validation accuracy % |
| --- | --- | --- | --- |
| C01 | 29 | 99.96 | 98.95 |
| C02 | 26 | 99.76 | 99.74 |
| C03 | 28 | 99.90 | 99.56 |
| C04 | 28 | 99.87 | 99.48 |
| C05 | 22 | 99.92 | 99.48 |
| C06 | 20 | 99.66 | 99.65 |
| B01 | 22 | 99.99 | 99.83 |
| B02 | 19 | 99.99 | 99.91 |

The frozen B02 RegNetY-400MF has 2,277 correct predictions out of 2,286 (99.6063%), macro F1 0.995005 and nine errors. It was selected using validation, not test accuracy. The two reference systems use external ImageNet pretraining; this is not an isolated architecture comparison.

![Every B02 training loss update and deterministic train/validation accuracy](../assets/classifier-training.png)

## Reconstruction

| Scale | Method | Set5 PSNR dB | Set5 SSIM | Set14 PSNR dB | Set14 SSIM |
| --- | --- | --- | --- | --- | --- |
| 2x | bilinear | 32.256 | 0.9120 | 29.253 | 0.8408 |
| 2x | bicubic | 34.226 | 0.9361 | 30.705 | 0.8785 |
| 2x | S-A2 | 36.742 | 0.9545 | 32.495 | 0.9071 |
| 2x | S-B2 | 37.108 | 0.9567 | 32.742 | 0.9096 |
| 3x | bilinear | 29.545 | 0.8517 | 27.046 | 0.7552 |
| 3x | bicubic | 30.774 | 0.8757 | 27.872 | 0.7842 |
| 3x | S-A3 | 32.808 | 0.9099 | 29.358 | 0.8221 |
| 3x | S-B3 | 33.065 | 0.9146 | 29.519 | 0.8262 |

PSNR and SSIM use Y from scikit-image RGB-to-YCbCr divided by 255, clipping to [0,1], factor-pixel border removal and float64 CPU scoring. PSNR uses peak 1 and averages per-image dB. SSIM uses an 11x11 Gaussian window, sigma 1.5, population covariance and data range 1. Interpolation uses the declared scikit-image operators. All means cover the full named benchmark.

![A3: unsmoothed full training evidence, including the validation dip near update 20,000](../assets/sr-a3-training.png)

![B3: full training loss and held-out DIV2K validation PSNR](../assets/sr-b3-training.png)

## Paired recognition

The same 2,286 test photographs are evaluated under every condition with the same frozen classifier. A predicts Y directly; B predicts a correction added to bicubic.

| Enlargement | 2x accuracy % | 3x accuracy % |
| --- | --- | --- |
| bilinear | 98.9064 | 94.4882 |
| bicubic | 99.4313 | 94.1820 |
| A | 99.2563 | 97.9878 |
| B | 99.3001 | 97.5066 |

| Scale / model | Corrected bicubic errors | Introduced errors | Accuracy change (pp) | Descriptive 95% interval (pp) |
| --- | --- | --- | --- | --- |
| 2x A | 1 | 5 | -0.175 | [-0.394, +0.044] |
| 2x B | 0 | 3 | -0.131 | [-0.306, +0.000] |
| 3x A | 91 | 4 | +3.806 | [+2.800, +4.858] |
| 3x B | 83 | 7 | +3.325 | [+2.403, +4.414] |

Intervals use 2,000 paired resamples of 572 locked leaf groups, seed 42. They preserve within-group dependence, are descriptive and are not adjusted for multiple comparisons. They do not measure uncertainty across training seeds.

## Interpretation and limits

- Both learned variants improve recognition versus bicubic at 3x; neither improves bicubic at 2x.
- B leads image-fidelity metrics at 3x, while A leads recognition. Pixel fidelity and classification are different objectives.
- The clean classifier test and SR benchmarks were scored before the paired extension. Its protocol was committed before paired inference with frozen selections; the reused test was not newly untouched.
- Only seed 42 was trained. Clean backgrounds, selected category scope and synthetic bicubic degradation limit generalization. No field-validation, confidence-calibration or unknown-class claim is established.
- All 12 configurations completed the recorded budget: 30 epochs for each classifier and 100,000 updates for each SR model. The original project recorded 83 passing tests and 14 fresh-process CPU/MPS recovery cases.

## Provenance

The [summary CSVs and source hashes](../results/summary/) identify the public measurements and imported scientific source. They omit per-image predictions, raw data, full checkpoints and private machine paths. Full retraining follows [REPRODUCING.md](REPRODUCING.md); results can vary on an untested backend.
