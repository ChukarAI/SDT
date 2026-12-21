# SDT operating point move and LoRA session (2026-12-21)

Model: Qwen/Qwen3-1.7B, dual-ternary SDT, KLD judged only against the
same-session PTQ anchor, win gate 0.002.

## Headline

The operating point was wrong. Full body coverage with a compressed
vocab tensor dominates the previous point at fixed total size:

| Point | KLD | Total bpw |
|---|---|---|
| 75% T2 + fp16 vocab (previous) | 0.69633 | 5.3779 |
| 100% T2 + vocab 4-bit | 0.43345 | 3.5627 |
| 100% T2 + dual-ternary vocab | 0.50332 | 3.3891 |
| 100% T2 + vocab 6-bit | 0.40526 | 3.9245 |
| 100% T2 + vocab 8-bit | 0.39239 | 4.2862 |

87.5% coverage was worse than full coverage at every vocab width
tested. Vocab 4-bit group 256 gave 0.41999.

## LoRA on frozen SDT

| Arm | KLD | Delta vs its anchor |
|---|---|---|
| r64 lr 2e-5 at 75% point | 0.67015 | -0.026 |
| r64 lr 1e-5 at 100% + vocab4 | 0.41478 | -0.019 |
| r64 lr 1e-5 at 100% + dual-ternary vocab | 0.47276 | -0.031 |
| r64 lr 1e-5 at 100% + vocab6 | 0.39522 | -0.010 |
| 4-bit adapter of best LoRA | 0.40891 | beats fp16 adapter |
| Merged requantize | 0.44591 | worse than anchor, closed |

Training diverges past an early optimum at every learning rate tried;
early stop is essential. High LR (3e-4) diverges outright.

Best current point: full coverage + vocab6 + LoRA r64, KLD 0.39522.
Smaller alternative: vocab4 + 4-bit LoRA adapter, KLD 0.40891.

Files: sweep.json (24 sweep points and Pareto), run5_final.json,
run6_final.json.
