# Reference protocol for a fresh paired reproduction

Question: does learned enlargement improve recognition by the same frozen eight-class tomato leaf classifier?

Use the validation-selected B02 classifier and both SR variants at 2x and 3x. Keep the classifier and all reconstruction weights frozen. A canonical 252x252 RGB image is antialiased-bicubic downsampled to 126x126 or 84x84. Reconstruct Y with bilinear, bicubic, A or B; reconstruct Cb and Cr with common bicubic interpolation. All conditions share the same RGB conversion, rounding, 224x224 resize and ImageNet normalization.

Run validation before test. Require reproduction of clean classifier outputs against the independently generated final evaluation. Compare accuracy, macro F1, category recall, corrected and introduced errors. Bootstrap whole locked split groups with 2,000 paired resamples and seed 42. Report negative outcomes as well as improvements.

The original clean test and SR benchmarks had already been scored before the paired extension. This is not a newly untouched test partition. Do not use these scores to change checkpoints, preprocessing, categories or thresholds.

The plan command hashes this text as a protocol reference for a new reproduction. It does not recreate the binary hash or timestamp of the original proposal; recorded original scores and provenance remain separate under `results/summary/`.
