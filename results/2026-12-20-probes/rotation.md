# Rotation outlier measurement, 2026-12-20

Question: would folding a blockwise Walsh-Hadamard rotation (block 1024)
into Qwen3-1.7B weights plausibly improve SDT ternary PTQ enough to
justify a GPU probe? Measured on CPU with a 26-sequence calibration
corpus matching the recovery corpus composition.

Pre-registered decision threshold: median rotated/raw ternary MSE ratio
at most 0.85 means go; 0.95 or above means drop rotation.

## Result

Median ternary MSE ratio (rotated over raw): **0.944**. Between the
thresholds, close to the drop boundary. Standalone rotation probe
dropped.

Per projection (median): q 0.945, k 0.936, v 0.922, o 0.952,
gate 0.972, up 0.964, down 0.933.

Activation side is a different story: outliers are severe (median
excess kurtosis 94.9, down_proj 806.8; median max/mean-abs 69.7) and
rotation nearly eliminates them (kurtosis about 0, max/mean-abs 7.4).

Interpretation: rotation makes weights only about 5.6% more
ternary-friendly, but cleans activations dramatically. For weight-only
SDT the direct gain is small; the gain would matter if activation
quantization enters the design. Data kept for that case.
