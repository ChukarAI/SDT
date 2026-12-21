# SDT on-policy scale training session (2026-12-21)

Model: Qwen/Qwen3-1.7B, full T2 coverage, KLD judged against the
same-point anchor, win gate 0.002. Anchor 100% T2 + vocab4 reproduced
exactly at 0.43345.

| Arm | KLD | Note |
|---|---|---|
| AYOT calibration, vocab4 g128 | 0.618 | much worse, closed with this data |
| On-policy scales+norms, vocab4 | 0.40586 | win -0.028 |
| LoRA r128, vocab4 | 0.424 | small win |
| LoRA r64 + vocab LoRA | 0.428 | embedding side only in eval |
| LoRA r64 on-policy data, vocab4 | 0.411 | win -0.022 |
| LoRA r128, vocab6 | 0.387 | vs vocab6 anchor 0.405 |
| On-policy scales+norms, vocab6 | 0.3738 | best point of the session |
| Combo scales + LoRA r128, vocab6 | 0.384 | LoRA hurt the scale optimum |
| Vocab5 g128 sweep | 0.40257 | total 3.7436 bpw |

Best current point: full T2 coverage + vocab6 + on-policy scale and
norm training, KLD 0.3738. Scale and norm training beat LoRA, and
combining them gave no extra gain. AYOT with existing traces was much
worse and is set aside.
